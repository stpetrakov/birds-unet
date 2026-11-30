"""Train a local U-Net on train crops and select using image-only localization on full val."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from data import BirdsDataset, collate_birds
from metrics import batch_ious
from roi_data import RoiTrainDataset
from train import (atomic_save, load_checkpoint, seed_all, segmentation_loss, select_device,
                   write_history)
from zoom_model import ZoomUNet


@torch.inference_mode()
def prepare_validation(model, loader, device):
    # Frozen locator, deterministic validation images. Cache its output once per invocation.
    model.eval()
    cached = []
    for batch in loader:
        images = batch["image"].to(device, memory_format=torch.channels_last)
        coarse, boxes, crops = model.locate(images)
        cached.append((coarse.cpu(), boxes.cpu(), crops.cpu(), batch["mask"].byte(),
                       batch["original_mask"]))
    return cached


@torch.inference_mode()
def evaluate_cached(model, cached, cfg, device):
    model.eval()
    loss_sum, ious = 0.0, []
    for coarse, boxes, crops, mask, targets in cached:
        logits = model.refine(coarse.to(device), boxes.to(device),
                              crops.to(device, memory_format=torch.channels_last),
                              mask.shape[-2:])
        loss_sum += float(segmentation_loss(logits, mask.to(device).float(),
                                            cfg["dice_weight"]).cpu()) * len(crops)
        ious.extend(batch_ious(logits, targets, cfg["threshold"]))
    return loss_sum / len(ious), sum(ious) / len(ious)


def train_epoch(local, dataset, opt, cfg, seed, device):
    seed_all(seed)
    generator = torch.Generator().manual_seed(seed)
    n = cfg.get("train_images_per_epoch") or len(dataset)
    order = torch.randperm(len(dataset), generator=generator)[:n].tolist()
    loader = DataLoader(Subset(dataset, order), batch_size=cfg["batch_size"],
                        num_workers=cfg["workers"], generator=generator)
    local.train()
    total, seen = torch.zeros((), device=device), 0
    for batch in loader:
        image = batch["image"].to(device, memory_format=torch.channels_last)
        strict, majority = local.decode_outputs(image, auxiliary=True)
        primary_loss = segmentation_loss(strict, batch["mask"].to(device), cfg["dice_weight"])
        aux_loss = segmentation_loss(majority, batch["auxiliary_mask"].to(device),
                                     cfg["dice_weight"])
        loss = torch.lerp(primary_loss, aux_loss, cfg["auxiliary_weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.detach() * len(image)
        seen += len(image)
    return float(total.cpu()) / seen, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--init-from", type=Path, help="Override the initial full-frame U-Net")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.runs_dir / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / "last.pt"
    if not args.resume and (last_path.exists() or (out / "best.pt").exists()):
        raise FileExistsError(f"Run already exists in {out}; pass --resume to continue")
    last = load_checkpoint(last_path) if args.resume else None
    if last and last["config"] != cfg:
        raise ValueError("Restore the run with its original configuration")
    seed_all(cfg["seed"])
    device = select_device(args.device)
    torch.set_num_threads(cfg["threads"])
    model = ZoomUNet(cfg)
    if last:
        model.load_state_dict(last["model"])
        parent_hash = last["init_from_sha256"]
    else:
        source = args.init_from or args.runs_dir / cfg["init_from_run"] / "best.pt"
        with source.open("rb") as f:
            parent_hash = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            parent = load_checkpoint(f)["model"]
        model.coarse.load_state_dict(parent)
        # All new layers belong to the auxiliary and full-resolution boundary heads.
        missing, extra = model.local.load_state_dict(parent, strict=False)
        if extra or any(not key.startswith(("auxiliary_head.", "boundary_features.", "boundary_head."))
                        for key in missing):
            raise ValueError("Incompatible local U-Net initialization")
        model.local.auxiliary_head.load_state_dict(model.local.head.state_dict())
    model.coarse.requires_grad_(False)
    model.to(device, memory_format=torch.channels_last)
    head = [p for name, p in model.local.named_parameters() if not name.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": head, "lr": cfg["decoder_lr"]},
                            {"params": model.local.encoder.parameters(), "lr": cfg["encoder_lr"]}],
                           weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    history, best = [], -1.0
    if last:
        opt.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        history, best = last["history"], last["best_iou"]
        if history[-1]["val_iou"] > max((r["val_iou"] for r in history[:-1]), default=-1):
            atomic_save({k: last[k] for k in ("epoch", "model", "config", "val_iou")}, out / "best.pt")
        write_history(history, out / "history.csv")
        del last
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {"torch": str(torch.__version__), "device": str(device), "platform": platform.platform(),
           "python": platform.python_version(), "init_from_sha256": parent_hash}
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    root = args.data_root
    train = RoiTrainDataset(root / "train/images", root / "train/gt", cfg["local_size"])
    val = BirdsDataset(root / "val/images", root / "val/gt", cfg["size"], original_masks=True)
    val_loader = DataLoader(val, batch_size=cfg["val_batch_size"], num_workers=cfg["workers"],
                            collate_fn=collate_birds)
    print(f"device={device} train={len(train)} val={len(val)}: preparing frozen locator outputs", flush=True)
    cached = prepare_validation(model, val_loader, device)
    print("Starting local U-Net training", flush=True)
    for epoch in range(len(history) + 1, cfg["epochs"]+1):
        started = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        loss, seen = train_epoch(model.local, train, opt, cfg, cfg["seed"]+epoch, device)
        val_loss, score = evaluate_cached(model, cached, cfg, device)
        if not all(map(math.isfinite, (loss, val_loss, score))):
            raise FloatingPointError(f"Nonfinite loss or IoU in epoch {epoch}")
        scheduler.step()
        seconds = time.monotonic() - started
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=val_loss, val_iou=score,
                            decoder_lr=lr, train_images=seen, val_images=len(val), seconds=round(seconds, 3)))
        weights = dict(epoch=epoch, model=model.state_dict(), config=cfg, val_iou=score)
        improved = score > best
        best = max(score, best)
        atomic_save(dict(**weights, optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                         history=history, best_iou=best, init_from_sha256=parent_hash), last_path)
        if improved:
            atomic_save(weights, out / "best.pt")
        write_history(history, out / "history.csv")
        print(f"epoch {epoch}/{cfg['epochs']} train_loss={loss:.5f} val_iou={score:.6f} {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
