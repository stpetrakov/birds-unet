"""Generate original-size binary PNG masks for an image directory."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from inference import add_common_args, forward, load_checkpoint, make_loader, prepare_model
from metrics import restore_mask


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    input_dir, output_dir = args.images_dir.resolve(), args.output_dir.resolve()
    if input_dir.is_relative_to(output_dir) or output_dir.is_relative_to(input_dir):
        raise ValueError("Choose disjoint input and output directories")

    source, config, device = load_checkpoint(args)
    model = prepare_model(source, args.mode, device)
    loader = make_loader(input_dir, None, config["size"], args)
    count = 0
    for batch in loader:
        logits = forward(model, batch["image"].to(device).contiguous(), args.mode).cpu()
        for logit, size, relative in zip(logits, batch["orig_size"], batch["path"]):
            mask = restore_mask(logit[0], size, threshold=config.get("threshold", 0.5))
            target = (output_dir / relative).with_suffix(".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(target)
            count += 1
    print(f"Saved {count} masks to {output_dir}")


if __name__ == "__main__":
    main()
