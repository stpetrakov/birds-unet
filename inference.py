"""Shared checkpoint loading and inference options."""
from __future__ import annotations

import argparse
import copy
import platform
import subprocess
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet

from data import BirdsDataset, collate_birds
from model import build_model


MODES = ("eager", "fused", "fused-fp16")


def device_for(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    device = torch.device(name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    return device


def device_description(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=False)
        if info.returncode == 0 and info.stdout.strip():
            return info.stdout.strip()
    if platform.system() == "Linux" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def add_common_args(parser: argparse.ArgumentParser, *, mode: bool = True) -> None:
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, help="PyTorch intra-op threads on CPU")
    if mode:
        parser.add_argument("--mode", choices=MODES, default="eager")


def load_checkpoint(args):
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be nonnegative")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
    device = device_for(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), config, device


def _fold_pair(block, conv_name: str, bn_name: str) -> None:
    conv = getattr(block, conv_name, None)
    bn = getattr(block, bn_name, None)
    if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
        setattr(block, conv_name, fuse_conv_bn_eval(conv, bn))
        setattr(block, bn_name, nn.Identity())


def _fold_batchnorm(model: nn.Module) -> None:
    for module in list(model.modules()):
        if isinstance(module, nn.Sequential):
            # Only adjacent sequential layers have guaranteed data flow.
            names = list(module._modules)
            for left, right in zip(names, names[1:]):
                _fold_pair(module, left, right)
        elif isinstance(module, (BasicBlock, Bottleneck, ResNet)):
            for i in (1, 2, 3):
                _fold_pair(module, f"conv{i}", f"bn{i}")


def prepare_model(source: nn.Module, mode: str, device: torch.device) -> nn.Module:
    if mode == "fused-fp16" and device.type not in ("mps", "cuda"):
        raise ValueError("fused-fp16 requires a CUDA or MPS device")
    model = copy.deepcopy(source).eval()
    if mode != "eager":
        _fold_batchnorm(model)
        model.to(memory_format=torch.channels_last)
    return model.to(device=device, dtype=torch.float16 if mode == "fused-fp16" else torch.float32)


def forward(model, images: torch.Tensor, mode: str) -> torch.Tensor:
    """images starts as contiguous FP32 on the target device in all modes."""
    if mode != "eager":
        dtype = torch.float16 if mode == "fused-fp16" else torch.float32
        images = images.to(dtype=dtype, memory_format=torch.channels_last)
    return model(images).float()


def make_loader(images: Path, masks: Path | None, size: int, args) -> DataLoader:
    dataset = BirdsDataset(images, masks, size, original_masks=masks is not None)
    if len(dataset) == 0:
        raise ValueError(f"No images in {images}")
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, collate_fn=collate_birds)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
