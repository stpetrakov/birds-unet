"""Evaluate mean per-image IoU of a checkpoint at each mask's original size."""
import argparse
import json
from pathlib import Path

import torch

from inference import add_common_args, forward, load_checkpoint, make_loader, prepare_model
from metrics import batch_ious


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    source, config, device = load_checkpoint(args)
    model = prepare_model(source, args.mode, device)
    split = args.data_root / args.split
    loader = make_loader(split / "images", split / "gt", config["size"], args)
    scores = []
    for batch in loader:
        logits = forward(model, batch["image"].to(device).contiguous(), args.mode)
        scores.extend(batch_ious(logits.cpu(), batch["original_mask"],
                                 threshold=config.get("threshold", 0.5)))
    print(json.dumps({"split": args.split, "images": len(scores),
                      "mean_iou": sum(scores) / len(scores), "mode": args.mode,
                      "device": str(device)}, indent=2))


if __name__ == "__main__":
    main()
