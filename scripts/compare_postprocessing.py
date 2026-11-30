"""Compare four output-mask rules on the same logits of every val image."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import add_common_args, forward, load_checkpoint, make_loader, prepare_model
from metrics import image_iou, restore_mask


def scores_for_image(logit, target):
    scores = {
        f"bilinear_then_threshold_{threshold}": image_iou(
            restore_mask(logit, target.shape, threshold), target
        )
        for threshold in (0.5, 0.4, 0.6)
    }
    binary = Image.fromarray((logit >= 0).astype(np.uint8))
    nearest = np.asarray(binary.resize(target.shape[::-1], Image.Resampling.NEAREST))
    scores["threshold_0.5_then_nearest"] = image_iou(nearest, target)
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    source, config, device = load_checkpoint(args)
    model = prepare_model(source, args.mode, device)
    val = args.data_root / "val"
    loader = make_loader(val / "images", val / "gt", config["size"], args)
    totals, count = {}, 0
    for batch in loader:
        images = batch["image"].to(device).contiguous()
        logits = forward(model, images, args.mode).cpu().numpy()
        for logit, gt in zip(logits, batch["original_mask"]):
            for rule, iou in scores_for_image(logit[0], gt).items():
                totals[rule] = totals.get(rule, 0.0) + iou
            count += 1
    result = {"split": "val", "images": count, "mode": args.mode, "device": str(device),
              "mean_iou": {rule: total / count for rule, total in totals.items()}}
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
