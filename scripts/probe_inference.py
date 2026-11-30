"""Diagnostic full-val comparison of flips and a second pass over an image-only ROI."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import MEAN, STD
from inference import add_common_args, load_checkpoint, make_loader, prepare_model, forward
from metrics import image_iou


def resize_logit(logit, wh):
    return np.asarray(Image.fromarray(logit).resize(wh, Image.Resampling.BILINEAR))


def padded_box(logit, scale, wh):
    """Expand the predicted positive extent; if no bird was found use the full image."""
    mask = logit >= 0
    xx = np.flatnonzero(mask.any(axis=0))
    yy = np.flatnonzero(mask.any(axis=1))
    w, h = wh
    if not len(xx):
        return (0, 0, w, h)
    bounds = []
    for axis, image_length, logit_length in ((xx, w, mask.shape[1]), (yy, h, mask.shape[0])):
        left, right = axis[0] * image_length / logit_length, (axis[-1]+1) * image_length / logit_length
        length = min(image_length, max(2, round(scale * (right - left))))
        start = min(image_length - length, max(0, round((left + right - length) / 2)))
        bounds.append((start, start + length))
    return bounds[0][0], bounds[1][0], bounds[0][1], bounds[1][1]


def crop_input(path, box, size):
    with Image.open(path) as image:
        crop = image.convert("RGB").crop(box).resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(crop).transpose(2, 0, 1).astype(np.float32, order="C")
    rgb /= 255.0
    rgb -= MEAN[:, None, None]
    rgb /= STD[:, None, None]
    return torch.from_numpy(rgb)


def logits_to_array(model, images, mode):
    return forward(model, images, mode)[:, 0].cpu().numpy()


def blend(full, patch, box, weight):
    x0, y0, x1, y1 = box
    result = full.copy()
    result[y0:y1, x0:x1] *= 1 - weight
    result[y0:y1, x0:x1] += weight * resize_logit(patch, (x1 - x0, y1 - y0))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1.7)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--ensemble-with", type=Path)
    args = parser.parse_args()
    source, cfg, device = load_checkpoint(args)
    model = prepare_model(source, args.mode, device)
    val = args.data_root / "val"
    loader = make_loader(val / "images", val / "gt", cfg["size"], args)
    other = None
    if args.ensemble_with:
        other_args = argparse.Namespace(**vars(args))
        other_args.checkpoint = args.ensemble_with
        other_source, other_cfg, _ = load_checkpoint(other_args)
        other = prepare_model(other_source, args.mode, device)
        other_loader = make_loader(val / "images", None, other_cfg["size"], args)
        other_iter = iter(other_loader)
    scores = {}
    count = 0
    t0 = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device)
        base = logits_to_array(model, images, args.mode)
        flipped = logits_to_array(model, images.flip((-1,)), args.mode)[:, :, ::-1]
        tta = (base + flipped) * 0.5
        boxes, crops = [], []
        for logit, hw, relative in zip(tta, batch["orig_size"], batch["path"]):
            box = padded_box(logit, args.scale, hw[::-1])
            boxes.append(box)
            crops.append(crop_input(val / "images" / relative, box, cfg["size"]))
        crop_batch = torch.stack(crops).to(device)
        crop = logits_to_array(model, crop_batch, args.mode)
        crop_flip = logits_to_array(model, crop_batch.flip((-1,)), args.mode)[:, :, ::-1]
        crop_tta = 0.5 * (crop + crop_flip)
        if other is not None:
            extra = next(other_iter)
            assert extra["path"] == batch["path"]
            data = extra["image"].to(device)
            aux = logits_to_array(other, data, args.mode)
            aux_flip = logits_to_array(other, data.flip((-1,)), args.mode)[:, :, ::-1]
            aux_tta = .5 * (aux + aux_flip)

        for i, target in enumerate(batch["original_mask"]):
            wh = target.shape[::-1]
            full = resize_logit(tta[i], wh)
            local = blend(full, crop_tta[i], boxes[i], .5)
            variants = {"base": resize_logit(base[i], wh), "flip_mean": full,
                        "flip_zoom_50": blend(full, crop[i], boxes[i], .5),
                        "flip_zoomflip_50": local,
                        "flip_zoomflip_75": blend(full, crop_tta[i], boxes[i], .75)}
            if other is not None:
                aux_full = resize_logit(aux_tta[i], wh)
                variants["ensemble_flip_mean"] = (full + aux_full) * .5
                variants["ensemble_zoom_flip_mean"] = (local*2 + aux_full) / 3
            for name, result in variants.items():
                scores[name] = scores.get(name, 0.) + image_iou(result >= 0., target)
            count += 1
        if count % (args.batch_size * 15) == 0:
            print(f"{count}/{len(loader.dataset)}", flush=True)

    means = {k: v / count for k, v in scores.items()}
    result = {"checkpoint_run": cfg["name"], "ensemble_with": args.ensemble_with.parent.name if args.ensemble_with else None,
              "scale": args.scale, "device": str(device), "mode": args.mode, "images": count,
              "seconds": time.perf_counter() - t0, "gt": "first channel == 255", "mean_iou": means,
              "delta_vs_base": {k: v - means["base"] for k, v in means.items()}}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
