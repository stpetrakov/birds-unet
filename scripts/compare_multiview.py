"""One full val pass for every singleton, every pair and the full equal-weight recipe."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import MODES, device_for, forward, make_loader, prepare_model
from metrics import batch_ious
from model import build_model
from scripts.package_multiview import load_recipe


class MemberMaps(nn.Module):
    """Use the production member forward and retain maps for this batch only."""

    def __init__(self, ensemble):
        super().__init__()
        self.ensemble = ensemble

    def forward(self, image):
        return torch.stack(tuple(self.ensemble.member_logits(image)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=MODES, default="eager")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pair-calibration", action="store_true",
                        help="For two members compare weights 1:1 and 2:1 at thresholds .4/.5/.6")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = device_for(args.device)
    config, state, provenance = load_recipe(args.recipe, args.runs_dir)
    specs = config["members"]
    if not 2 <= len(specs) <= 4 or config["threshold"] != 0.5:
        raise ValueError("Expected a recipe with 2 to 4 members and threshold 0.5")
    if args.pair_calibration and len(specs) != 2:
        parser.error("--pair-calibration requires exactly two members")
    if len({s.get("weight", 1.0) for s in specs}) != 1:
        raise ValueError("Set all weights to the same value in the recipe")
    source = build_model(config, pretrained=False)
    source.load_state_dict(state, strict=True)
    del state
    model = prepare_model(MemberMaps(source), args.mode, device)
    del source
    val = args.data_root / "val"
    loader = make_loader(val / "images", val / "gt", config["size"], args)
    indices = range(len(specs))
    groups = [part for size in sorted({1, 2, len(specs)}) for part in combinations(indices, size)]
    scores = {group: [] for group in groups}
    pair_weights = ((1, 1), (2, 1))
    thresholds = (0.4, 0.5, 0.6)
    calibration_scores = {(a, b, t): [] for a, b in pair_weights for t in thresholds}
    count = 0
    for batch_index, batch in enumerate(loader, 1):
        images = batch["image"].to(device).contiguous()
        maps = forward(model, images, args.mode)
        for group in groups:
            weight = 1.0 / len(group)
            # Same arithmetic and member ordering as the packaged production model.
            mixed = maps[group[0]] * weight
            for index in group[1:]:
                mixed = mixed + maps[index] * weight
            scores[group].extend(batch_ious(mixed.cpu(), batch["original_mask"], 0.5))
        if args.pair_calibration:
            for a, b in pair_weights:
                mixed = (maps[0] * (a / (a + b)) + maps[1] * (b / (a + b))).cpu()
                for threshold in thresholds:
                    if a == b and threshold == 0.5:
                        calibration_scores[a, b, threshold] = scores[(0, 1)]
                        continue
                    calibration_scores[a, b, threshold].extend(batch_ious(mixed, batch["original_mask"], threshold))
        count += len(images)
        if batch_index % 25 == 0:
            print(f"{count}/{len(loader.dataset)}", file=sys.stderr, flush=True)

    members = [dict(record, index=i+1, input_size=spec["size"], flip=spec.get("flip", False),
                    global_scales=spec.get("global_scales", [spec["size"]]),
                    zoom_scale=spec.get("zoom_scale"), local_weight=spec.get("local_weight", .5))
               for i, (record, spec) in enumerate(zip(provenance["members"], specs))]
    results = [{"members": [i+1 for i in group], "mean_iou": sum(scores[group]) / count}
               for group in groups]
    result = {"name": config["name"], "recipe_sha256": provenance["recipe_sha256"], "members": members,
              "canvas_size": config["size"], "split": "val", "images": count,
              "threshold": 0.5, "gt": "first channel == 255", "device": str(device),
              "mode": args.mode, "batch_size": args.batch_size, "equal_weight_results": results}
    if args.pair_calibration:
        result["pair_calibration"] = [
            {"relative_weights": [a, b], "first_weight": a / (a + b), "threshold": t,
             "mean_iou": sum(values) / count}
            for (a, b, t), values in calibration_scores.items()
        ]
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
