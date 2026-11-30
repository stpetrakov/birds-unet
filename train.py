"""Train on train, select by unweighted image-wise IoU on the full val split."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset

from data import BirdsDataset, collate_birds
from metrics import batch_ious
from model import build_model


def select_device(request):
    if request == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(request)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, batch_size, workers, shuffle, device, generator):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        collate_fn=collate_birds, pin_memory=(device.type == "cuda"),
        generator=generator,
    )


def segmentation_loss(logits, target, dice_weight):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if not dice_weight:
        return bce
    prob = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    overlap = (prob * target).sum(1)
    dice = (2 * overlap + 1) / (prob.sum(1) + target.sum(1) + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - dice.mean())


def mix_boundary_loss(loss, logits, target, weight, kernel):
    """Mix the base loss with per-image BCE on the strict mask's contour band."""
    if kernel < 3 or kernel % 2 == 0 or not 0 <= weight <= 1:
        raise ValueError("Expected an odd boundary_kernel >= 3 and boundary_weight in [0,1]")
    target = target.float()
    radius = kernel // 2
    dilated = F.max_pool2d(target, kernel, stride=1, padding=radius)
    eroded = -F.max_pool2d(-target, kernel, stride=1, padding=radius)
    band = dilated - eroded
    counts = band.flatten(1).sum(1)
    per_pixel = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    per_image = (per_pixel * band).flatten(1).sum(1) / counts.clamp_min(1)
    valid = (counts > 0).sum()
    boundary = per_image.sum() / valid.clamp_min(1)
    return torch.where(valid > 0, (1 - weight) * loss + weight * boundary, loss)


def train_epoch(model, loader, optimizer, config, device):
    model.train()
    if config["freeze_encoder"]:
        model.encoder.eval()
    total_loss = torch.zeros((), device=device)
    seen = 0
    max_steps = config.get("max_steps_per_epoch", 0)
    for step, batch in enumerate(loader, 1):
        image = batch["image"].to(device, non_blocking=True, memory_format=torch.channels_last)
        target = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if config.get("aux_levels"):
            logits, aux_logits = model.forward_training(image)
            aux_target = batch["auxiliary_targets"].to(device, non_blocking=True)
            main = segmentation_loss(logits, target, config["dice_weight"])
            # Treat each image/level pair separately when averaging soft Dice.
            aux = segmentation_loss(aux_logits.flatten(0, 1).unsqueeze(1),
                                    aux_target.flatten(0, 1).unsqueeze(1), config["dice_weight"])
            loss = (1 - config["aux_weight"]) * main + config["aux_weight"] * aux
        else:
            logits = model(image)
            loss = segmentation_loss(logits, target, config["dice_weight"])
        if config.get("boundary_weight", 0):
            loss = mix_boundary_loss(loss, logits, target, config["boundary_weight"],
                                     config["boundary_kernel"])
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(image)
        seen += len(image)
        if max_steps and step >= max_steps:
            break
    return float(total_loss.cpu()) / seen, seen


@torch.inference_mode()
def validate(model, loader, config, device):
    model.eval()
    summed_loss = torch.zeros((), device=device)
    ious = []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True, memory_format=torch.channels_last)
        target = batch["mask"].to(device, non_blocking=True)
        logits = model(image)
        summed_loss += segmentation_loss(logits, target, config["dice_weight"]) * len(image)
        ious.extend(batch_ious(logits.cpu(), batch["original_mask"], config["threshold"]))
    return float(summed_loss.cpu()) / len(ious), sum(ious) / len(ious)


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def write_history(rows, path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def run(args):
    cfg = yaml.safe_load(args.config.read_text())
    seed_all(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 4))
    device = select_device(args.device)
    out = args.runs_dir / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / "last.pt", out / "best.pt"
    epoch_dir = out / "epochs" if getattr(args, "keep_epochs", False) else None
    if epoch_dir:
        epoch_dir.mkdir(exist_ok=True)
    if not args.resume and any(p.exists() for p in (last_path, best_path)):
        raise FileExistsError(f"{out} contains a run. Use --resume or choose a new run name.")
    last = load_checkpoint(last_path) if args.resume else None
    if last is not None and last["config"] != cfg:
        raise ValueError("The resume config differs from the checkpoint config")
    if cfg["epochs"] < 1 or not (0 <= cfg["dice_weight"] <= 1):
        raise ValueError("Expected epochs >= 1 and 0 <= dice_weight <= 1")
    parent_state = None
    init_from = last.get("init_from", "") if last is not None else ""
    init_hash = last.get("init_from_sha256", "") if last is not None else ""
    if last is None:
        source = args.init_from
        if source is not None:
            init_from = str(source)
        elif cfg.get("init_from_run"):
            init_from = str(Path(cfg["init_from_run"]) / "best.pt")
            source = args.runs_dir / init_from
        if source is not None:
            with source.open("rb") as f:
                init_hash = hashlib.file_digest(f, "sha256").hexdigest()
                f.seek(0)
                parent_state = load_checkpoint(f)["model"]
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = {
        "device": str(device), "torch": str(torch.__version__),
        "platform": platform.platform(), "python": platform.python_version(),
        "init_from": init_from, "init_from_sha256": init_hash,
    }
    if device.type == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(device)
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")

    root = args.data_root
    train = BirdsDataset(root / "train/images", root / "train/gt", cfg["size"],
                         augment=cfg["augment"], aux_levels=cfg.get("aux_levels", ()),
                         roi_crop_probability=cfg.get("roi_crop_probability", 0))
    val = BirdsDataset(root / "val/images", root / "val/gt", cfg["size"],
                       original_masks=True)
    limit = cfg.get("train_subset", 0)
    if limit:
        ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg["seed"]))
        train = Subset(train, ids[:limit].tolist())
    gen = torch.Generator()
    train_loader = make_loader(train, cfg["batch_size"], cfg["workers"], True, device, gen)
    val_loader = make_loader(val, cfg["val_batch_size"], cfg["workers"], False, device,
                             torch.Generator().manual_seed(cfg["seed"]))
    model = build_model(cfg, pretrained=cfg["pretrained"] and last is None and parent_state is None)
    if last is not None:
        model.load_state_dict(last["model"])
    elif parent_state is not None:
        if hasattr(model, "load_parent_weights"):
            model.load_parent_weights(parent_state)
        else:
            model.load_state_dict(parent_state)
        del parent_state
    model.encoder.requires_grad_(not cfg["freeze_encoder"])
    model.to(device, memory_format=torch.channels_last)
    decoder = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("encoder.")]
    groups = [{"params": decoder, "lr": cfg["decoder_lr"]}]
    if not cfg["freeze_encoder"]:
        groups.append({"params": model.encoder.parameters(), "lr": cfg["encoder_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    history, best = [], -1
    if last is not None:
        opt.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        history, best = last["history"], last["best_iou"]
        # If interrupted between the atomic last/best/history writes, finish the epoch commit.
        recovered = {key: last[key] for key in ("epoch", "model", "config", "val_iou")}
        if epoch_dir and not (epoch_dir / f"epoch-{last['epoch']:03}.pt").exists():
            atomic_save(recovered, epoch_dir / f"epoch-{last['epoch']:03}.pt")
        if history[-1]["val_iou"] > max((r["val_iou"] for r in history[:-1]), default=-1):
            atomic_save(recovered, best_path)
        write_history(history, out / "history.csv")
    print(f"device={device} train={len(train)} val={len(val)} run={out}", flush=True)
    stop_after = getattr(args, "stop_after_epoch", None)
    final_epoch = cfg["epochs"] if stop_after is None else stop_after
    if not 1 <= final_epoch <= cfg["epochs"]:
        raise ValueError("stop-after-epoch must be between 1 and the configured epoch count")
    for epoch in range(len(history) + 1, final_epoch + 1):
        # Epoch-derived seeds make the loader order and augmentations restartable.
        seed_all(cfg["seed"] + epoch)
        gen.manual_seed(cfg["seed"] + epoch)
        started = time.perf_counter()
        decoder_lr = opt.param_groups[0]["lr"]
        train_loss, seen = train_epoch(model, train_loader, opt, cfg, device)
        val_loss, val_iou = validate(model, val_loader, cfg, device)
        if not all(math.isfinite(v) for v in (train_loss, val_loss, val_iou)):
            raise FloatingPointError(f"Non-finite loss or metric at epoch {epoch}")
        seconds = time.perf_counter() - started
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            val_iou=val_iou, decoder_lr=decoder_lr, train_images=seen,
                            val_images=len(val), seconds=round(seconds, 3)))
        scheduler.step()
        improved = val_iou > best
        best = max(best, val_iou)
        weights = dict(epoch=epoch, config=cfg, model=model.state_dict(), val_iou=val_iou)
        atomic_save(dict(**weights, optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), history=history,
                         best_iou=best, init_from=init_from, init_from_sha256=init_hash), last_path)
        if epoch_dir:
            atomic_save(weights, epoch_dir / f"epoch-{epoch:03}.pt")
        if improved:
            atomic_save(weights, best_path)
        write_history(history, out / "history.csv")
        print(f"epoch {epoch}/{cfg['epochs']}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_iou={val_iou:.6f}  {seconds:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--keep-epochs", action="store_true", help="Save weights for every epoch in RUN/epochs/")
    parser.add_argument("--stop-after-epoch", type=int, help="Stop at this epoch while keeping the configured LR schedule")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", action="store_true", help="Continue this run from last.pt")
    init.add_argument("--init-from", type=Path, help="Initialize weights for a new experiment")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
