"""Train DnCNN on paired SIDD Small sRGB patches."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import PairedPatchDataset
from models.dncnn import DnCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/patches"))
    parser.add_argument("--output", type=Path, default=Path("results/dncnn"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--depth", type=int, default=17)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_set = PairedPatchDataset(args.data, "train", augment=True)
    val_set = PairedPatchDataset(args.data, "val", augment=False)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    if len(train_loader) == 0:
        raise ValueError("Training set is smaller than one batch; lower --batch-size")

    model = DnCNN(depth=args.depth, channels=args.channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    start_epoch, best_val = 1, float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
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
        train_total = 0.0
        train_count = 0
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                noise_pred = model(noisy)
                loss = torch.nn.functional.l1_loss(noise_pred, noisy - clean)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_total += loss.item() * noisy.size(0)
            train_count += noisy.size(0)

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    pred = model(noisy)
                    loss = torch.nn.functional.l1_loss(pred, noisy - clean)
                val_total += loss.item() * noisy.size(0)
                val_count += noisy.size(0)

        train_loss, val_loss = train_total / train_count, val_total / val_count
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        print(f"Epoch {epoch:03d}/{args.epochs} | train noise L1 {train_loss:.6f} | val noise L1 {val_loss:.6f}")
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow((epoch, train_loss, val_loss, lr))
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_val": min(best_val, val_loss), "depth": args.depth, "channels": args.channels}
        torch.save(state, args.output / "latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            state["best_val"] = best_val
            torch.save(state, args.output / "best.pt")


if __name__ == "__main__":
    main()
