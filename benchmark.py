"""Compare eager and optimized inference on the same checkpoint and val images."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import torch

from inference import (MODES, add_common_args, device_description, forward, load_checkpoint,
                       make_loader, prepare_model, sync)
from metrics import batch_ious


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
    parser.add_argument("--json", type=Path, help="Write a machine-readable copy")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must both be positive")

    source, config, device = load_checkpoint(args)
    modes = ("eager", args.optimized)
    models = {mode: prepare_model(source, mode, device) for mode in modes}
    val_root = args.data_root / "val"
    loader = make_loader(val_root / "images", val_root / "gt", config["size"], args)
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
            ious[mode].extend(batch_ious(outputs[mode].cpu(), batch["original_mask"],
                                         threshold=config.get("threshold", 0.5)))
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
    message = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
