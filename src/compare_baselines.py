"""Compare DnCNN with OpenCV colored Non-Local Means on validation patches."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset

from datasets import PairedPatchDataset
from models import build_model


def scores(reference, prediction):
    return (
        peak_signal_noise_ratio(reference, prediction, data_range=1.0),
        structural_similarity(reference, prediction, channel_axis=-1, data_range=1.0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/patches"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/dncnn/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/dncnn/classical_comparison"))
    parser.add_argument("--max-patches", type=int, default=128,
                        help="Deterministic validation subset size; use 0 for all patches")
    parser.add_argument("--visual-count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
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
    count = len(dataset) if args.max_patches == 0 else min(args.max_patches, len(dataset))
    if count <= 0:
        parser.error("--max-patches must be zero or positive")
    indices = np.linspace(0, len(dataset) - 1, count, dtype=int).tolist()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    rows = []
    tiles = []
    with torch.no_grad():
        subset_offset = 0
        for noisy, clean in loader:
            noisy_device = noisy.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                denoised = model.denoise(noisy_device)
            noisy_np = noisy.numpy().transpose(0, 2, 3, 1)
            clean_np = clean.numpy().transpose(0, 2, 3, 1)
            den_np = denoised.float().cpu().numpy().transpose(0, 2, 3, 1)
            for j in range(len(clean_np)):
                original_index = indices[subset_offset + j]
                filename = dataset.noisy_files[original_index].name
                noisy_img = np.clip(noisy_np[j] * 255.0, 0, 255).astype(np.uint8)
                clean_img = np.clip(clean_np[j] * 255.0, 0, 255).astype(np.uint8)
                den_img = np.clip(den_np[j] * 255.0, 0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(noisy_img, cv2.COLOR_RGB2BGR)
                nlm_bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
                nlm_img = cv2.cvtColor(nlm_bgr, cv2.COLOR_BGR2RGB)
                noisy_f, nlm_f, den_f, clean_f = [x.astype(np.float32) / 255.0
                                                  for x in (noisy_img, nlm_img, den_img, clean_img)]
                nps, nss = scores(clean_f, noisy_f)
                lps, lss = scores(clean_f, nlm_f)
                dps, dss = scores(clean_f, den_f)
                rows.append((filename, nps, nss, lps, lss, dps, dss))
                if len(tiles) < args.visual_count:
                    tiles.append((filename, noisy_img, nlm_img, den_img, clean_img))
            subset_offset += len(clean_np)

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("patch", "noisy_psnr_db", "noisy_ssim", "nlm_psnr_db", "nlm_ssim",
                         "model_psnr_db", "model_ssim"))
        writer.writerows(rows)

    arr = np.asarray([row[1:] for row in rows], dtype=np.float64)
    means, stds = arr.mean(axis=0), arr.std(axis=0)
    print(f"Compared {len(rows)} validation patches; OpenCV NLM ran on CPU")
    print(f"Noisy: PSNR {means[0]:.3f} +/- {stds[0]:.3f} dB | SSIM {means[1]:.4f} +/- {stds[1]:.4f}")
    print(f"NLM:   PSNR {means[2]:.3f} +/- {stds[2]:.3f} dB | SSIM {means[3]:.4f} +/- {stds[3]:.4f}")
    print(f"{model_name}: PSNR {means[4]:.3f} +/- {stds[4]:.3f} dB | SSIM {means[5]:.4f} +/- {stds[5]:.4f}")
    print(f"Metrics CSV: {csv_path}")

    if tiles:
        tile_size, label_h, caption_h, pad = 192, 24, 20, 8
        labels = ("Noisy input", "OpenCV NLM", model_name, "Ground truth")
        width = pad + 4 * (tile_size + pad)
        height = pad + label_h + len(tiles) * (caption_h + tile_size + pad)
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        for col_idx, label in enumerate(labels):
            x = pad + col_idx * (tile_size + pad)
            draw.text((x, pad), label, fill="black")
        for row_idx, (filename, *images) in enumerate(tiles):
            y = pad + label_h + row_idx * (caption_h + tile_size + pad)
            draw.text((pad, y), filename, fill="black")
            y += caption_h
            for col_idx, array in enumerate(images):
                x = pad + col_idx * (tile_size + pad)
                thumb = Image.fromarray(array).resize((tile_size, tile_size))
                canvas.paste(thumb, (x, y))
        grid_path = args.output / "comparison_grid.png"
        canvas.save(grid_path)
        print(f"Visual grid: {grid_path}")

if __name__ == "__main__":
    main()



