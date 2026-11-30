"""Batched ROI geometry. (x0,y0,x1,y1) represents pixel edges in [0,1]."""
import torch
import torch.nn.functional as F


def _axis_bounds(occupied, scale):
    n = occupied.shape[-1]
    left_edges = torch.arange(n, device=occupied.device, dtype=torch.float32) / n
    lower = torch.where(occupied, left_edges, 1.0).amin(dim=1)
    upper = torch.where(occupied, left_edges + 1.0 / n, 0.0).amax(dim=1)
    length = ((upper - lower) * scale).clamp(min=0.12, max=1.0)
    # Translate the box when it hits an image edge, preserving its requested size.
    start = torch.minimum(((lower + upper - length) * 0.5).clamp_min(0.0), 1.0 - length)
    present = upper > lower
    return torch.where(present, start, 0.0), torch.where(present, start + length, 1.0)


def boxes_from_logits(logits, scale=1.7):
    """Expand dense B1HW predictions around positives; an empty mask uses the full extent."""
    positive = logits[:, 0] >= 0
    x0, x1 = _axis_bounds(positive.any(dim=1), scale)
    y0, y1 = _axis_bounds(positive.any(dim=2), scale)
    return torch.stack((x0, y0, x1, y1), dim=1)


def _centers(size, device):
    height, width = (size, size) if isinstance(size, int) else size
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    return x.view(1, 1, width), y.view(1, height, 1)


def _sample(source, x, y, mode):
    xx, yy = torch.broadcast_tensors(2.0 * x - 1.0, 2.0 * y - 1.0)
    grid = torch.stack((xx, yy), dim=-1)
    # Float32 coordinates also avoid low-precision spatial shifts in FP16 inference.
    return F.grid_sample(source.float(), grid, mode=mode, padding_mode="border",
                         align_corners=False)


def crop_tensor(images, boxes, size, mode="bilinear"):
    """Resize each image's ROI to size (H,W); nearest is available for binary GT."""
    x0, y0, x1, y1 = boxes.float().view(-1, 4, 1, 1).unbind(dim=1)
    u, v = _centers(size, images.device)
    x, y = x0 + u * (x1 - x0), y0 + v * (y1 - y0)
    return _sample(images, x, y, mode).to(images.dtype)


def paste_logits(coarse, local, boxes, output_size, weight=0.65):
    """Blend local logits inside the ROI while retaining coarse logits outside it."""
    x0, y0, x1, y1 = boxes.float().view(-1, 4, 1, 1).unbind(dim=1)
    x, y = _centers(output_size, coarse.device)
    u, v = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
    local_full = _sample(local, u, v, "bilinear")
    coarse_full = F.interpolate(coarse.float(), size=local_full.shape[-2:],
                                mode="bilinear", align_corners=False)
    inside = ((x >= x0) & (x < x1) & (y >= y0) & (y < y1)).unsqueeze(1)
    return torch.where(inside, torch.lerp(coarse_full, local_full, weight), coarse_full).to(coarse.dtype)
