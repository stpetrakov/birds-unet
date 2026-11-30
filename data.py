"""Paired bird images and masks, or an image-only dataset for prediction."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset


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


def mask_first_channel(image):
    """Extract the first color channel, ignoring any alpha channel."""
    if image.mode == "P":
        image = image.convert("RGB")
    if image.mode == "1":
        return image.convert("L")
    return image.getchannel(0)


def binary_mask(first_channel):
    """The supplied archive also has intermediate levels. Only 255 denotes bird."""
    return (np.asarray(first_channel) == 255).astype(np.uint8)


def _augment_pair(image, mask):
    if random.random() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    if random.random() < 0.5:
        w, h = image.size
        scale = random.uniform(0.82, 1.0)
        cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch)
        box = (x, y, x + cw, y + ch)
        image, mask = image.crop(box), mask.crop(box)
    return image, mask


class BirdsDataset(Dataset):
    def __init__(self, images_dir, masks_dir, size, augment=False, *, original_masks=False):
        self.images_dir = Path(images_dir)
        self.masks_dir = None if masks_dir is None else Path(masks_dir)
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError(f"Invalid input size: {size}")
        if original_masks and (augment or self.masks_dir is None):
            raise ValueError("Original ground truth requires paired, unaugmented data")
        if augment and self.masks_dir is None:
            raise ValueError("Paired augmentation requires a mask directory")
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
                image, mask = _augment_pair(image, mask)
            mask = mask.resize(self.size[::-1], Image.Resampling.NEAREST)
            sample["mask"] = torch.from_numpy(binary_mask(mask)).unsqueeze(0).float()
        image = image.resize(self.size[::-1], Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.6:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        # One contiguous CHW allocation, then vectorized operations in place.
        rgb = np.asarray(image).transpose(2, 0, 1).astype(np.float32, order="C")
        rgb /= 255.0
        rgb -= MEAN[:, None, None]
        rgb /= STD[:, None, None]
        sample["image"] = torch.from_numpy(rgb)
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
    if "original_mask" in samples[0]:
        batch["original_mask"] = [row["original_mask"] for row in samples]
    return batch
