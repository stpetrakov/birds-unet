"""Ground-truth-guided training crops for the image-only, two-stage predictor."""

import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch

from data import BirdsDataset, mask_first_channel, normalize_rgb


def _crop_interval(lo, hi, limit, augment):
    scale = random.uniform(1.35, 2.15) if augment else 1.75
    jitter = random.uniform(-0.1, 0.1) if augment else 0
    length = max(1, min(limit, round((hi - lo) * scale)))
    center = (lo + hi) / 2 + jitter * (hi - lo)
    start = max(0, min(limit - length, round(center - length / 2)))
    return start, start + length


def training_crop(mask, augment):
    width, height = mask.size
    if not augment or random.random() < 0.8:
        box = mask.point(lambda v: 255 if v == 255 else 0).getbbox()
    else:
        box = None
    if box is None:
        box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if box is None:
        return (0, 0, width, height)
    left, top, right, bottom = box
    left, right = _crop_interval(left, right, width, augment)
    top, bottom = _crop_interval(top, bottom, height, augment)
    return left, top, right, bottom


class RoiTrainDataset(BirdsDataset):
    def __init__(self, images_dir, masks_dir, size, augment=True):
        if masks_dir is None:
            raise ValueError("ROI training crops require training masks")
        super().__init__(images_dir, masks_dir, size, augment)

    def __getitem__(self, index):
        relative = self.paths[index]
        with Image.open(self.images_dir / relative) as f:
            image = f.convert("RGB")
        with Image.open(self.masks_dir / self.mask_paths[index]) as f:
            labels = mask_first_channel(f)
        if image.size != labels.size:
            raise ValueError(f"Image and mask sizes differ for {relative}")
        orig_size = image.size[::-1]
        box = training_crop(labels, self.augment)
        image, labels = image.crop(box), labels.crop(box)
        if self.augment and random.random() < 0.5:
            image, labels = ImageOps.mirror(image), ImageOps.mirror(labels)
        image = image.resize(self.size[::-1], Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.6:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        target = np.asarray(labels.resize(self.size[::-1], Image.Resampling.NEAREST))
        return {
            "image": normalize_rgb(image),
            "mask": torch.from_numpy(target == 255).unsqueeze(0).float(),
            "auxiliary_mask": torch.from_numpy(target > 127).unsqueeze(0).float(),
            "path": relative.as_posix(),
            "orig_size": orig_size,
        }
