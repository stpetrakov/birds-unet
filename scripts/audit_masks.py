"""Audit the real PNG masks from each split without changing them."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def audit_split(split):
    image_modes = Counter()
    for path in sorted((split / "images").rglob("*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            with Image.open(path) as source:
                image_modes[source.mode] += 1
    mask_modes = Counter()
    files_per_value = Counter()
    pixel_counts = Counter()
    fractions = {"eq255": [], "gt127": []}
    rule_ious = []
    for path in sorted((split / "gt").rglob("*")):
        if path.suffix.lower() != ".png":
            continue
        with Image.open(path) as source:
            mask_modes[source.mode] += 1
            if source.mode in {"P", "1"}:
                source = source.convert("RGB" if source.mode == "P" else "L")
            counts = source.getchannel(0).histogram()
        for value, count in enumerate(counts):
            if count:
                files_per_value[value] += 1
                pixel_counts[value] += count
        pixels, strict, majority = sum(counts), counts[255], sum(counts[128:])
        fractions["eq255"].append(strict / pixels)
        fractions["gt127"].append(majority / pixels)
        rule_ious.append(strict / majority if majority else 1)
    if not rule_ious:
        raise ValueError(f"No PNG masks in {split / 'gt'}")
    return {
        "n_masks": len(rule_ious),
        "image_modes": dict(sorted(image_modes.items())),
        "mask_modes": dict(sorted(mask_modes.items())),
        "files_containing_value": dict(sorted(files_per_value.items())),
        "total_pixels_per_value": dict(sorted(pixel_counts.items())),
        "rules": {
            name: {
                "empty_images": values.count(0),
                "mean_per_image_foreground_fraction": float(np.mean(values)),
                "median_per_image_foreground_fraction": float(np.median(values)),
            }
            for name, values in fractions.items()
        },
        "mean_per_image_iou_between_rules": float(np.mean(rule_ious)),
        "median_per_image_iou_between_rules": float(np.median(rule_ious)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/mask-audit.json"))
    args = parser.parse_args()
    result = {s: audit_split(args.data_root / s) for s in ("train", "val")}
    result["sha256_duplicates"] = {}
    for kind, extensions in (("images", {".jpg", ".jpeg", ".png"}), ("gt", {".png"})):
        hashes = {}
        for split in ("train", "val"):
            hashes[split] = Counter(
                hashlib.sha256(path.read_bytes()).digest()
                for path in (args.data_root / split / kind).rglob("*")
                if path.suffix.lower() in extensions
            )
        result["sha256_duplicates"][kind] = {
            "shared_unique_hashes_between_splits": len(hashes["train"].keys() & hashes["val"].keys()),
            "additional_copies_within_train": sum(hashes["train"].values()) - len(hashes["train"]),
            "additional_copies_within_val": sum(hashes["val"].values()) - len(hashes["val"]),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
