"""Independently score saved masks against original PNGs, with no model or PyTorch."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


def png_paths(root):
    if not root.is_dir():
        raise NotADirectoryError(root)
    return {p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".png"}


def pixels(path):
    with Image.open(path) as img:
        if img.format != "PNG":
            raise ValueError(f"Expected PNG content in {path}")
        if img.mode == "1":
            img = img.convert("L")
        elif img.mode == "P":
            img = img.convert("RGB")
        return np.array(img.getchannel(0))


def image_iou(pred, target):
    # Inclusion-exclusion gives an independent union count.
    overlap = np.count_nonzero(pred & target)
    union = np.count_nonzero(pred) + np.count_nonzero(target) - overlap
    return float(overlap / union) if union else 1.0


def score(pred_dir, gt_dir):
    pred_files, gt_files = png_paths(pred_dir), png_paths(gt_dir)
    if pred_files != gt_files:
        missing, extra = sorted(gt_files - pred_files), sorted(pred_files - gt_files)
        raise ValueError(f"Missing {len(missing)} masks {missing[:3]}, extra {len(extra)} masks {extra[:3]}")
    if not gt_files:
        raise ValueError(f"No PNG files in {gt_dir}")
    strict_scores, sensitivity_scores = [], []
    for relative in sorted(gt_files):
        pred = pixels(pred_dir / relative)
        gt = pixels(gt_dir / relative)
        if pred.shape != gt.shape:
            raise ValueError(f"{relative}: prediction {pred.shape} vs GT {gt.shape}")
        if ((pred != 0) & (pred != 255)).any():
            raise ValueError(f"{relative}: prediction must contain only 0 and 255")
        pred = pred == 255
        strict_scores.append(image_iou(pred, gt == 255))
        sensitivity_scores.append(image_iou(pred, gt > 127))
    baseline, alternative = mean(strict_scores), mean(sensitivity_scores)
    return {
        "images": len(gt_files),
        "mean_iou_gt_eq_255": baseline,
        "sensitivity_mean_iou_gt_gt_127": alternative,
        "sensitivity_minus_primary_iou": alternative - baseline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--json", type=Path, help="Optional path for a machine-readable copy")
    args = parser.parse_args()
    report = json.dumps(score(args.pred_dir, args.gt_dir), indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
