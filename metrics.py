"""One postprocessing path shared by validation, evaluation and PNG prediction."""

import math

import numpy as np
from PIL import Image
import torch


def _numpy_logits(logits):
    if isinstance(logits, torch.Tensor):
        return logits.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(logits, dtype=np.float32)


def restore_mask(logits_2d, size, threshold=0.5):
    """Resize floating-point logits to (H,W) and apply a probability threshold."""
    if not 0 < threshold < 1:
        raise ValueError("Probability threshold must lie strictly between 0 and 1")
    logits = _numpy_logits(logits_2d)
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.ndim != 2:
        raise ValueError(f"Expected one logit map, got {logits.shape}")
    if tuple(logits.shape) != tuple(size):
        logits = np.asarray(Image.fromarray(logits).resize(tuple(size)[::-1], Image.Resampling.BILINEAR))
    return logits >= math.log(threshold / (1 - threshold))


def image_iou(prediction, target):
    """IoU of two binary arrays; for two empty masks the score is one."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError(f"Mask sizes differ: {prediction.shape} and {target.shape}")
    intersection = np.count_nonzero(prediction & target)
    union = np.count_nonzero(prediction | target)
    return float(intersection / union) if union else 1.0


def batch_ious(logits, original_masks, threshold=0.5):
    logits = _numpy_logits(logits)
    if logits.ndim != 4 or logits.shape[:2] != (len(original_masks), 1):
        raise ValueError(f"Expected [{len(original_masks)},1,H,W] logits, got {logits.shape}")
    return [
        image_iou(restore_mask(logit, target.shape, threshold), target)
        for logit, target in zip(logits, original_masks)
    ]
