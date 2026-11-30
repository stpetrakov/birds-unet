"""Paired bird images and masks, or an image-only dataset for prediction."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset
from mask_io import mask_first_channel


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def _index(root, extensions):
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        relative = path.relative_to(root)
        key = relative.with_suffix("")
        if key in result:
            raise ValueError(f"Conflicting filenames: {result[key]} and {relative}")
        result[key] = relative
    return result


def binary_mask(first_channel):
    """The supplied archive also has intermediate levels. Only 255 denotes bird."""
    return (np.asarray(first_channel) == 255).astype(np.uint8)


def normalize_rgb(image):
    """Convert a resized RGB PIL image to a contiguous ImageNet-normalized CHW tensor."""
    rgb = np.asarray(image).transpose(2, 0, 1).astype(np.float32, order="C")
    rgb /= 255.0
    rgb -= MEAN[:, None, None]
    rgb /= STD[:, None, None]
    return torch.from_numpy(rgb)


def _training_bird_box(mask):
    """Match the inference ROI margin; jitter position and extent only in training."""
    values = np.asarray(mask)
    foreground = values == 255
    if not foreground.any():
        foreground = values >= 153
    if not foreground.any():
        return (0, 0, *mask.size)
    xs = np.flatnonzero(foreground.any(axis=0))
    ys = np.flatnonzero(foreground.any(axis=1))
    scale = random.uniform(1.45, 1.95)

    def interval(indices, limit):
        lo, hi = int(indices[0]), int(indices[-1]) + 1
        length = max(1, min(limit, round(max(0.12 * limit, (hi - lo) * scale))))
        center = (lo + hi) / 2 + random.uniform(-0.08, 0.08) * (hi - lo)
        start = min(limit - length, max(0, round(center - length / 2)))
        return start, start + length

    left, right = interval(xs, mask.width)
    top, bottom = interval(ys, mask.height)
    return left, top, right, bottom


def _augment_pair(image, mask, roi_crop_probability=0):
    if random.random() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    if roi_crop_probability:
        if random.random() < roi_crop_probability:
            box = _training_bird_box(mask)
            image, mask = image.crop(box), mask.crop(box)
    elif random.random() < 0.5:
        w, h = image.size
        scale = random.uniform(0.82, 1.0)
        cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch)
        box = (x, y, x + cw, y + ch)
        image, mask = image.crop(box), mask.crop(box)
    return image, mask


class BirdsDataset(Dataset):
    def __init__(self, images_dir, masks_dir, size, augment=False, *, original_masks=False, aux_levels=(),
                 roi_crop_probability=0):
        self.images_dir = Path(images_dir)
        self.masks_dir = None if masks_dir is None else Path(masks_dir)
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError(f"Invalid input size: {size}")
        if original_masks and (augment or self.masks_dir is None):
            raise ValueError("Original ground truth requires paired, unaugmented data")
        if augment and self.masks_dir is None:
            raise ValueError("Paired augmentation requires a mask directory")
        if not 0 <= roi_crop_probability <= 1 or (roi_crop_probability and not augment):
            raise ValueError("ROI mixing requires training augmentation and a probability in [0,1]")
        self.roi_crop_probability = roi_crop_probability
        self.aux_levels = tuple(aux_levels)
        if self.aux_levels and self.masks_dir is None:
            raise ValueError("Auxiliary targets require a mask directory")
        if any(not isinstance(level, (int, np.integer)) or not 1 <= level <= 255 for level in self.aux_levels):
            raise ValueError("Auxiliary mask levels must be integers between 1 and 255")
        self.augment = augment
        self.original_masks = original_masks
        images = _index(self.images_dir, IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No supported images in {self.images_dir}")
        self.paths = list(images.values())
        self.mask_paths = []
        if self.masks_dir is not None:
            masks = _index(self.masks_dir, {".png"})
            missing = images.keys() - masks.keys()
            extra = masks.keys() - images.keys()
            if missing or extra:
                raise ValueError(
                    f"Pair mismatch: {len(missing)} missing masks {sorted(missing)[:3]}, "
                    f"{len(extra)} masks without images {sorted(extra)[:3]}"
                )
            self.mask_paths = [masks[key] for key in images]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        relative = self.paths[index]
        with Image.open(self.images_dir / relative) as f:
            image = f.convert("RGB")
        width, height = image.size
        sample = {"path": relative.as_posix(), "orig_size": (height, width)}
        mask = None
        if self.masks_dir is not None:
            with Image.open(self.masks_dir / self.mask_paths[index]) as f:
                mask = mask_first_channel(f)
            if mask.size != image.size:
                raise ValueError(f"Image and mask sizes differ for {relative}")
            if self.original_masks:
                sample["original_mask"] = binary_mask(mask)
            if self.augment:
                image, mask = _augment_pair(image, mask, self.roi_crop_probability)
            mask = mask.resize(self.size[::-1], Image.Resampling.NEAREST)
            sample["mask"] = torch.from_numpy(binary_mask(mask)).unsqueeze(0).float()
            if getattr(self, "aux_levels", ()):
                levels = np.asarray(self.aux_levels, dtype=np.uint8)[:, None, None]
                sample["auxiliary_targets"] = torch.from_numpy(np.asarray(mask) >= levels).float()
        image = image.resize(self.size[::-1], Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.6:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        sample["image"] = normalize_rgb(image)
        return sample


def collate_birds(samples):
    """Stack fixed-size tensors and retain original-size masks as a list."""
    batch = {
        "image": torch.stack([row["image"] for row in samples]),
        "path": [row["path"] for row in samples],
        "orig_size": [row["orig_size"] for row in samples],
    }
    if "mask" in samples[0]:
        batch["mask"] = torch.stack([row["mask"] for row in samples])
    if "auxiliary_targets" in samples[0]:
        batch["auxiliary_targets"] = torch.stack([row["auxiliary_targets"] for row in samples])
    if "original_mask" in samples[0]:
        batch["original_mask"] = [row["original_mask"] for row in samples]
    return batch
