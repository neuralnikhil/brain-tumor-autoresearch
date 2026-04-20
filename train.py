"""Self-contained training script for autoresearch experiments.

Reads config.json, imports model/loss from src/ (which LLM may have modified),
trains for N epochs, prints RESULT line for parsing.

Usage:
    python train.py --config config.json
"""
import os
import sys
import json
import time
import importlib
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, OneCycleLR

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import build_dataloaders


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_loss(config):
    """Dynamically import build_model and build_loss from src/.

    This ensures we always get the latest version even if the LLM rewrote the files.
    """
    # Force reimport to pick up LLM modifications
    if 'src.models' in sys.modules:
        del sys.modules['src.models']
    if 'src.losses' in sys.modules:
        del sys.modules['src.losses']

    import src.models
    import src.losses
    importlib.reload(src.models)
    importlib.reload(src.losses)

    model = src.models.build_model(config)
    criterion = src.losses.build_loss(config)
    dice_score_fn = src.losses.dice_score

    return model, criterion, dice_score_fn


def build_optimizer(model, config):
    """Build optimizer from config."""
    opt_cfg = config.get("optimizer", {})
    opt_type = opt_cfg.get("type", "adam")
    lr = config.get("lr", 1e-4)
    wd = config.get("weight_decay", 1e-5)

    if opt_type == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_type == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_type == "sgd":
        momentum = opt_cfg.get("momentum", 0.9)
        return SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    else:
        return Adam(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer, config, steps_per_epoch=None):
    """Build learning rate scheduler from config."""
    sched_cfg = config.get("scheduler", {})
    sched_type = sched_cfg.get("type", "plateau")

    if sched_type == "plateau":
        return ReduceLROnPlateau(
            optimizer, mode='max',
            factor=sched_cfg.get("factor", 0.5),
            patience=sched_cfg.get("patience", 10),
        ), "plateau"
    elif sched_type == "cosine":
        T_max = sched_cfg.get("T_max", config.get("epochs", 40))
        return CosineAnnealingLR(optimizer, T_max=T_max), "epoch"
    elif sched_type == "one_cycle":
        if steps_per_epoch is None:
            steps_per_epoch = 100
        return OneCycleLR(
            optimizer,
            max_lr=config.get("lr", 1e-4) * 10,
            epochs=config.get("epochs", 40),
            steps_per_epoch=steps_per_epoch,
        ), "step"
    elif sched_type == "none":
        return None, "none"
    else:
        return ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10), "plateau"


def train(config):
    """Main training loop — always trains from scratch (no warm-start for code-modified models)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available() and config.get("use_amp", True)
    epochs = config.get("epochs", 40)
    gradient_clip = config.get("gradient_clip", 1.0)

    print(f"Device: {device}")
    print(f"AMP: {use_amp}")
    print(f"Epochs: {epochs}")

    # Build components (dynamic import picks up LLM-modified code)
    model, criterion, dice_score_fn = load_model_and_loss(config)
    train_loader, val_loader, n_train, n_val = build_dataloaders(config)
    optimizer = build_optimizer(model, config)
    scheduler, sched_mode = build_scheduler(optimizer, config, steps_per_epoch=len(train_loader))

    print(f"Train: {n_train} samples ({len(train_loader)} batches)")
    print(f"Val: {n_val} samples ({len(val_loader)} batches)")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Multi-GPU
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus > 1:
        model = nn.DataParallel(model)
        print(f"Using DataParallel across {num_gpus} GPUs")
    model = model.to(device)

    # AMP setup
    scaler = torch.amp.GradScaler(enabled=use_amp)
    amp_dtype = torch.float16 if use_amp else torch.float32

    # Training
    best_dice = 0.0
    best_epoch = 0
    final_train_loss = 0.0

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            if sched_mode == "step" and scheduler is not None:
                scheduler.step()

        avg_train_loss = epoch_loss / len(train_loader)
        final_train_loss = avg_train_loss

        # --- Validate ---
        model.eval()
        val_dice_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                with torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                    outputs = model(images)

                pred = torch.sigmoid(outputs)
                val_dice_sum += dice_score_fn(pred, masks)
                val_batches += 1

        avg_val_dice = val_dice_sum / val_batches

        # Scheduler step
        if sched_mode == "plateau" and scheduler is not None:
            scheduler.step(avg_val_dice)
        elif sched_mode == "epoch" and scheduler is not None:
            scheduler.step()

        # Track best
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            best_epoch = epoch
            # Save checkpoint
            os.makedirs("checkpoints", exist_ok=True)
            raw_model = model.module if isinstance(model, nn.DataParallel) else model
            torch.save({
                "model_state_dict": raw_model.state_dict(),
                "best_dice": best_dice,
                "epoch": epoch,
                "config": config,
            }, os.path.join("checkpoints", "best_model.pth"))

        # Progress
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:3d}/{epochs} | loss={avg_train_loss:.4f} | "
              f"val_dice={avg_val_dice:.4f} | best={best_dice:.4f} | lr={current_lr:.2e}")

    elapsed = int(time.time() - start_time)

    # Print RESULT line (parsed by experiment_runner)
    print(f"\nRESULT val_dice={best_dice:.4f} best_epoch={best_epoch} "
          f"train_loss={final_train_loss:.4f} time_sec={elapsed}")


def main():
    parser = argparse.ArgumentParser(description="Autoresearch 2D Training")
    parser.add_argument("--config", default="config.json", help="Path to config JSON")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}")
        sys.exit(1)

    with open(args.config, "r") as f:
        config = json.load(f)

    print(f"Config: {args.config}")
    print(json.dumps(config, indent=2))
    print("=" * 60)

    set_seed(config.get("seed", 42))

    torch.backends.cudnn.benchmark = True

    train(config)


if __name__ == "__main__":
    main()
