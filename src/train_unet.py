"""Train a compact U-Net on paired SIDD Small sRGB patches."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import PairedPatchDataset
from models.unet import UNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/patches"))
    parser.add_argument("--output", type=Path, default=Path("results/unet"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision (off by default)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.base_channels <= 0:
        parser.error("epochs, batch-size, and base-channels must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and args.amp
    print(f"Device: {device}; AMP: {amp_enabled}" +
          (f"; GPU: {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    train_set = PairedPatchDataset(args.data, "train", augment=True)
    val_set = PairedPatchDataset(args.data, "val", augment=False)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                       pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    if len(train_loader) == 0:
        raise ValueError("Training set is smaller than one batch; lower --batch-size")

    model = UNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch, best_val = 1, float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint.get("model_type") != "unet":
            raise ValueError("Resume checkpoint is not a U-Net checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint and amp_enabled:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val", best_val)
        print(f"Resuming at epoch {start_epoch}")

    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "history.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(("epoch", "train_l1", "val_l1", "lr"))

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_sum, train_n = 0.0, 0
        for step, (noisy, clean) in enumerate(train_loader, start=1):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                noise_pred = model(noisy)
            loss = torch.nn.functional.l1_loss(noise_pred.float(), noisy.float() - clean.float())
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}, batch {step}; "
                    f"AMP={amp_enabled}. Retry without --amp."
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            train_sum += loss.item() * noisy.size(0)
            train_n += noisy.size(0)

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for step, (noisy, clean) in enumerate(val_loader, start=1):
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    noise_pred = model(noisy)
                loss = torch.nn.functional.l1_loss(noise_pred.float(), noisy.float() - clean.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}, batch {step}")
                val_sum += loss.item() * noisy.size(0)
                val_n += noisy.size(0)

        train_loss, val_loss = train_sum / train_n, val_sum / val_n
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        print(f"Epoch {epoch:03d}/{args.epochs} | train noise L1 {train_loss:.6f} | val noise L1 {val_loss:.6f}")
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((epoch, train_loss, val_loss, lr))
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        state = {"model_type": "unet", "epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "best_val": best_val,
                 "base_channels": args.base_channels}
        torch.save(state, args.output / "latest.pt")
        if improved:
            torch.save(state, args.output / "best.pt")


if __name__ == "__main__":
    main()
