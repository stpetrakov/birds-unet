"""Paired comparison of two saved PNG sets with the strict per-image IoU rule."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_png import image_iou, pixels, png_paths


def prediction(path, shape):
    data = pixels(path)
    if data.shape != shape:
        raise ValueError(f"{path}: prediction has shape {data.shape}, GT has {shape}")
    if ((data != 0) & (data != 255)).any():
        raise ValueError(f"{path}: prediction must contain only 0 and 255")
    return data == 255


def summarize(pairs):
    a = fmean(p[0] for p in pairs) if pairs else None
    b = fmean(p[1] for p in pairs) if pairs else None
    return {
        "images": len(pairs), "baseline_mean_iou": a, "candidate_mean_iou": b,
        "candidate_minus_baseline_iou": b - a if pairs else None,
        "improved": sum(y > x for x, y in pairs),
        "worsened": sum(y < x for x, y in pairs),
        "tied": sum(y == x for x, y in pairs),
    }


def compare(baseline_dir, candidate_dir, gt_dir):
    paths = png_paths(gt_dir)
    if not paths:
        raise ValueError(f"No PNG files in {gt_dir}")
    for directory in (baseline_dir, candidate_dir):
        present = png_paths(directory)
        if present != paths:
            missing, extra = sorted(paths - present), sorted(present - paths)
            raise ValueError(f"{directory}: missing {len(missing)} {missing[:3]}, extra {len(extra)} {extra[:3]}")
    groups = {"empty_gt": [], "nonempty_gt_lt_3pct": [], "gt_ge_3pct": []}
    pairs = []
    for relative in sorted(paths):
        gt = pixels(gt_dir / relative) == 255
        foreground = np.count_nonzero(gt)
        if foreground == 0:
            group = "empty_gt"
        elif foreground * 100 < gt.size * 3:
            group = "nonempty_gt_lt_3pct"
        else:
            group = "gt_ge_3pct"
        pair = tuple(image_iou(prediction(directory / relative, gt.shape), gt)
                     for directory in (baseline_dir, candidate_dir))
        pairs.append(pair)
        groups[group].append(pair)
    return {
        "ground_truth": "first channel == 255",
        "overall": summarize(pairs),
        "by_gt_area": {label: summarize(group) for label, group in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(compare(args.baseline_dir, args.candidate_dir, args.gt_dir), indent=2, allow_nan=False)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
