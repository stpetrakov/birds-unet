"""Compare eager and optimized inference on the same checkpoint and val images."""
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset

from inference import (MODES, add_common_args, device_description, forward, load_checkpoint,
                       make_loader, prepare_model, sync)
from metrics import batch_ious, image_iou, restore_mask


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, mode=False)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--optimized", choices=MODES[1:], default="fused")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Warmup forwards per backend and distinct batch shape")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Measured forwards per backend on every val batch")
    parser.add_argument("--sample-size", type=int,
                        help="Use a fixed random sample of val for timing; default is full val")
    parser.add_argument("--sample-seed", type=int, default=41)
    parser.add_argument("--eager-png-dir", type=Path,
                        help="Save the first measured eager prediction for each image, outside the timer")
    parser.add_argument("--json", type=Path, help="Write a machine-readable copy")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must both be positive")

    if args.eager_png_dir:
        out = args.eager_png_dir.resolve()
        inputs = args.data_root.resolve()
        if out.is_relative_to(inputs) or inputs.is_relative_to(out):
            parser.error("Choose disjoint dataset and prediction directories")
    source, config, device = load_checkpoint(args)
    modes = ("eager", args.optimized)
    models = {mode: prepare_model(source, mode, device) for mode in modes}
    del source
    val_root = args.data_root / "val"
    loader = make_loader(val_root / "images", val_root / "gt", config["size"], args)
    if args.sample_size is not None:
        if not 1 <= args.sample_size <= len(loader.dataset):
            parser.error("sample-size must be between 1 and the number of validation images")
        indices = sorted(random.Random(args.sample_seed).sample(range(len(loader.dataset)), args.sample_size))
        loader = DataLoader(Subset(loader.dataset, indices), batch_size=args.batch_size,
                            num_workers=args.workers, collate_fn=loader.collate_fn)
    totals_ms = {mode: [0.0] * args.repeats for mode in modes}
    ious = {mode: [] for mode in modes}
    warmed_shapes = set()
    total_images = 0
    for index, batch in enumerate(loader):
        images = batch["image"].to(device).contiguous()
        shape = tuple(images.shape)
        if shape not in warmed_shapes:
            for _ in range(args.warmup):
                for mode in modes:
                    forward(models[mode], images, mode)
                    sync(device)
            warmed_shapes.add(shape)

        # Both paths start with exactly the same FP32 device tensor. Input layout
        # and dtype conversions are part of the timed optimized model forward.
        outputs = {}
        for repeat in range(args.repeats):
            order = modes if (index + repeat) % 2 == 0 else modes[::-1]
            for mode in order:
                sync(device)
                start = perf_counter_ns()
                output = forward(models[mode], images, mode)
                sync(device)
                totals_ms[mode][repeat] += (perf_counter_ns() - start) / 1e6
                if repeat == 0:
                    outputs[mode] = output
        for mode in modes:
            logits = outputs[mode].cpu()
            threshold = config.get("threshold", 0.5)
            if args.eager_png_dir and mode == "eager":
                for logit, size, relative, gt in zip(
                    logits, batch["orig_size"], batch["path"], batch["original_mask"]
                ):
                    mask = restore_mask(logit[0], size, threshold)
                    ious[mode].append(image_iou(mask, gt))
                    destination = (out / relative).with_suffix(".png")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask.astype(np.uint8) * 255).save(destination)
            else:
                ious[mode].extend(batch_ious(logits, batch["original_mask"], threshold))
        total_images += len(images)

    measurements = {}
    for mode in modes:
        ms_per_image = [value / total_images for value in totals_ms[mode]]
        measurements[mode] = {
            "mean_ms_per_image": mean(ms_per_image),
            "median_ms_per_image": median(ms_per_image),
            "replicate_ms_per_image": ms_per_image,
            "mean_iou": mean(ious[mode]),
        }
    normal, fast = (measurements[name] for name in modes)
    speedup = normal["mean_ms_per_image"] / fast["mean_ms_per_image"]
    drop = normal["mean_iou"] - fast["mean_iou"]
    result = {
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "torch": str(torch.__version__), "platform": platform.platform(),
        "device": str(device), "hardware": device_description(device),
        "cpu_threads": torch.get_num_threads(), "workers": args.workers,
        "batch_size": args.batch_size, "input_size": config["size"],
        "threshold": config.get("threshold", 0.5), "split": "val",
        "images": total_images, "warmup_per_shape": args.warmup,
        "repeats": args.repeats,
        "timed_scope": "model forward including layout/dtype conversions, synchronized; excludes image read, host/device transfer, mask resize, scoring and PNG writing",
        "baseline": modes[0], "optimized": modes[1], "measurements": measurements,
        "speedup_factor": speedup,
        "throughput_increase_percent": (speedup - 1) * 100,
        "latency_reduction_percent": (1 - 1 / speedup) * 100,
        "iou_drop": drop,
    }
    if args.eager_png_dir:
        result["eager_png_images"] = len(ious["eager"])
    if args.sample_size is not None:
        result["sample"] = {"size": args.sample_size, "seed": args.sample_seed,
                            "method": "uniform without replacement, sorted by original image index"}
    message = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
