"""Evaluate noisy-input and DnCNN PSNR/SSIM on paired validation patches."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from datasets import PairedPatchDataset
from models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/patches"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/dncnn/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/dncnn/evaluation"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = "U-Net" if checkpoint.get("model_type") == "unet" else "DnCNN"
    amp_enabled = device.type == "cuda" and model_name == "DnCNN"
    model = build_model(checkpoint).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = PairedPatchDataset(args.data, "val", augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    rows = []
    with torch.no_grad():
        offset = 0
        for noisy, clean in loader:
            noisy = noisy.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                denoised = model.denoise(noisy)
            noisy_np = noisy.float().cpu().permute(0, 2, 3, 1).numpy()
            denoised_np = denoised.float().cpu().permute(0, 2, 3, 1).numpy()
            clean_np = clean.permute(0, 2, 3, 1).numpy()
            for i in range(len(clean_np)):
                noisy_psnr = peak_signal_noise_ratio(clean_np[i], noisy_np[i], data_range=1.0)
                den_psnr = peak_signal_noise_ratio(clean_np[i], denoised_np[i], data_range=1.0)
                noisy_ssim = structural_similarity(clean_np[i], noisy_np[i], channel_axis=-1, data_range=1.0)
                den_ssim = structural_similarity(clean_np[i], denoised_np[i], channel_axis=-1, data_range=1.0)
                file_name = dataset.noisy_files[offset + i].name
                rows.append((file_name, noisy_psnr, den_psnr, noisy_ssim, den_ssim))
            offset += len(clean_np)

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "per_patch_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("patch", "noisy_psnr_db", "denoised_psnr_db", "noisy_ssim", "denoised_ssim"))
        writer.writerows(rows)

    values = np.asarray([row[1:] for row in rows], dtype=np.float64)
    means = values.mean(axis=0)
    stds = values.std(axis=0)
    print(f"Evaluated {len(rows)} validation patches on {device}")
    print(f"Noisy input: PSNR {means[0]:.3f} +/- {stds[0]:.3f} dB | SSIM {means[2]:.4f} +/- {stds[2]:.4f}")
    print(f"{model_name}:       PSNR {means[1]:.3f} +/- {stds[1]:.3f} dB | SSIM {means[3]:.4f} +/- {stds[3]:.4f}")
    print(f"Per-patch metrics: {csv_path}")


if __name__ == "__main__":
    main()


