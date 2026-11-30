"""Combine complete offline U-Nets at fixed scales using deterministic views."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from model import build_model
from roi import boxes_from_logits, crop_tensor, paste_logits


def _resize(tensor, size):
    if tensor.shape[-2:] == size:
        return tensor
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def _predict_view(model, image, flip):
    logits = model(image)
    if flip:
        mirrored = model(image.flip((-1,))).flip((-1,))
        logits = torch.lerp(logits.float(), mirrored.float(), 0.5)
    return logits


def _global_logits(model, image, size, flip, scales):
    if scales is None or scales == [size[0]]:
        return _predict_view(model, _resize(image, size), flip)
    total = None
    for side in scales:
        view = _resize(image, (side, side))
        logits = _resize(_predict_view(model, view, flip).float(), size)
        total = logits if total is None else total + logits
    return total / len(scales)


class MultiViewUNet(nn.Module):
    """All members share the image-only canvas and return binary logits on that canvas."""

    def __init__(self, config):
        super().__init__()
        self.specs = config["members"]
        if not self.specs:
            raise ValueError("A multiview recipe must have at least one member")
        weights = [float(spec.get("weight", 1.0)) for spec in self.specs]
        if not all(math.isfinite(w) and w > 0 for w in weights):
            raise ValueError("Member weights must be positive finite values")
        self.weights = tuple(w / sum(weights) for w in weights)
        for spec in self.specs:
            if not isinstance(spec["size"], int) or spec["size"] < 1:
                raise ValueError("Member input size must be a positive integer")
            if "global_scales" in spec:
                scales = spec["global_scales"]
                if not isinstance(scales, list) or not scales or not all(type(side) is int and side > 0 for side in scales):
                    raise ValueError("global_scales must be a nonempty list of positive integers")
                if len(set(scales)) != len(scales):
                    raise ValueError("global_scales must not contain duplicates")
            scale = spec.get("zoom_scale")
            if scale is not None and not (math.isfinite(scale) and scale > 0):
                raise ValueError("zoom_scale must be positive")
            if not 0 <= spec.get("local_weight", .5) <= 1:
                raise ValueError("local_weight must be in [0,1]")
        self.members = nn.ModuleList(
            build_model(spec["config"], pretrained=False) for spec in self.specs
        )

    def member_logits(self, image):
        """Yield each member's final full-canvas logit map in recipe order."""
        canvas = image.shape[-2:]
        for model, spec in zip(self.members, self.specs):
            size = (spec["size"], spec["size"])
            flip = spec.get("flip", False)
            logits = _global_logits(model, image, size, flip, spec.get("global_scales"))
            if spec.get("zoom_scale") is not None:
                boxes = boxes_from_logits(logits, spec["zoom_scale"])
                crop = crop_tensor(image, boxes, size)
                local = _predict_view(model, crop, flip)
                logits = paste_logits(logits, local, boxes, canvas, spec.get("local_weight", .5))
            else:
                logits = _resize(logits.float(), canvas)
            yield logits.float()

    def forward(self, image):
        combined = None
        for logits, weight in zip(self.member_logits(image), self.weights):
            weighted = logits * weight
            combined = weighted if combined is None else combined + weighted
        return combined
