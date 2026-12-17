"""Compare both denoisers on full-resolution SIDD images from held-out scenes."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from models import build_model


def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def denoise_tiled(model, rgb, device, amp_enabled, tile=128, overlap=32):
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    _, _, height, width = tensor.shape
    pad_h, pad_w = max(0, tile - height), max(0, tile - width)
    if pad_h or pad_w:
        mode = "reflect" if height > 1 and width > 1 else "replicate"
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    padded_h, padded_w = tensor.shape[-2:]
    stride = tile - overlap
    ys, xs = tile_starts(padded_h, tile, stride), tile_starts(padded_w, tile, stride)
    accum = torch.zeros_like(tensor, dtype=torch.float32)
    weights = torch.zeros((1, 1, padded_h, padded_w), device=device, dtype=torch.float32)
    h = torch.hann_window(tile, periodic=False, device=device, dtype=torch.float32).clamp_min(0.05)
    window = (h[:, None] * h[None, :]).view(1, 1, tile, tile)
    with torch.no_grad():
        for top in ys:
            for left in xs:
                patch = tensor[:, :, top:top + tile, left:left + tile]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    output = model.denoise(patch)
                accum[:, :, top:top + tile, left:left + tile] += output.float() * window
                weights[:, :, top:top + tile, left:left + tile] += window
    output = (accum / weights.clamp_min(1e-6))[0, :, :height, :width].clamp(0, 1)
    return output.cpu().permute(1, 2, 0).numpy()


def metrics(reference, prediction):
    return (
        peak_signal_noise_ratio(reference, prediction, data_range=1.0),
        structural_similarity(reference, prediction, channel_axis=-1, data_range=1.0),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data", type=Path, required=True, help="SIDD Small Data folder")
    parser.add_argument("--dncnn-checkpoint", type=Path, default=Path("results/dncnn/best.pt"))
    parser.add_argument("--unet-checkpoint", type=Path, default=Path("results/unet_fp32/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/heldout_full_images"))
    parser.add_argument("--per-scene", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    args = parser.parse_args()

    if not args.raw_data.is_dir():
        parser.error(f"SIDD Data folder not found: {args.raw_data}")
    if args.tile_size < 16 or args.overlap < 0 or args.overlap >= args.tile_size:
        parser.error("tile-size must be >= 16 and overlap must be in [0, tile-size)")
    for path in (args.dncnn_checkpoint, args.unet_checkpoint):
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn_ckpt = torch.load(args.dncnn_checkpoint, map_location=device)
    unet_ckpt = torch.load(args.unet_checkpoint, map_location=device)
    if unet_ckpt.get("model_type") != "unet":
        parser.error("--unet-checkpoint must point to a U-Net checkpoint")
    dncnn = build_model(dn_ckpt).to(device)
    unet = build_model(unet_ckpt).to(device)
    dncnn.load_state_dict(dn_ckpt["model"])
    unet.load_state_dict(unet_ckpt["model"])
    dncnn.eval()
    unet.eval()
    dn_amp = device.type == "cuda"

    instances = sorted(p for p in args.raw_data.iterdir() if p.is_dir())
    rng = random.Random(args.seed)
    selected = []
    for scene in ("004", "008"):
        choices = [p for p in instances if len(p.name.split("_")) > 1 and p.name.split("_")[1] == scene
                   and (p / "NOISY_SRGB_010.PNG").is_file() and (p / "GT_SRGB_010.PNG").is_file()]
        if len(choices) < args.per_scene:
            parser.error(f"Found only {len(choices)} paired images for held-out scene {scene}")
        selected.extend(sorted(rng.sample(choices, args.per_scene)))

    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    for idx, instance in enumerate(selected, start=1):
        print(f"[{idx}/{len(selected)}] Processing scene instance {instance.name}")
        with Image.open(instance / "NOISY_SRGB_010.PNG") as im:
            noisy = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(instance / "GT_SRGB_010.PNG") as im:
            gt = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        if noisy.shape != gt.shape:
            raise ValueError(f"Noisy/GT size mismatch for {instance.name}: {noisy.shape} vs {gt.shape}")

        dn_out = denoise_tiled(dncnn, noisy, device, dn_amp, args.tile_size, args.overlap)
        unet_out = denoise_tiled(unet, noisy, device, False, args.tile_size, args.overlap)
        n_psnr, n_ssim = metrics(gt, noisy)
        d_psnr, d_ssim = metrics(gt, dn_out)
        u_psnr, u_ssim = metrics(gt, unet_out)
        for suffix, array in (("dncnn", dn_out), ("unet", unet_out)):
            Image.fromarray(np.clip(array * 255.0, 0, 255).round().astype(np.uint8)).save(
                image_dir / f"{instance.name}_{suffix}.png")
        rows.append((instance.name, noisy.shape[1], noisy.shape[0], n_psnr, n_ssim,
                     d_psnr, d_ssim, u_psnr, u_ssim))
        panels.append((instance.name, noisy, dn_out, unet_out, gt))

    metrics_path = args.output / "per_image_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("scene_instance", "width", "height", "noisy_psnr_db", "noisy_ssim",
                         "dncnn_psnr_db", "dncnn_ssim", "unet_psnr_db", "unet_ssim"))
        writer.writerows(rows)

    cell_w, cell_h, pad, header_h, caption_h = 256, 192, 8, 24, 20
    grid = Image.new("RGB", (pad + 4 * (cell_w + pad),
                              pad + header_h + len(panels) * (caption_h + cell_h + pad)), "white")
    draw = ImageDraw.Draw(grid)
    for col, name in enumerate(("Noisy input", "DnCNN", "U-Net", "Ground truth")):
        draw.text((pad + col * (cell_w + pad), pad), name, fill="black")
    for row, (name, *arrays) in enumerate(panels):
        top = pad + header_h + row * (caption_h + cell_h + pad)
        draw.text((pad, top), name, fill="black")
        top += caption_h
        for col, array in enumerate(arrays):
            image = Image.fromarray(np.clip(array * 255.0, 0, 255).round().astype(np.uint8))
            thumb = ImageOps.contain(image, (cell_w, cell_h))
            x = pad + col * (cell_w + pad)
            grid.paste(thumb, (x + (cell_w - thumb.width) // 2, top + (cell_h - thumb.height) // 2))
    grid_path = args.output / "side_by_side.png"
    grid.save(grid_path)

    print(f"Evaluated {len(rows)} full-resolution held-out images ({args.per_scene} each from 004 and 008)")
    for name, psnr_col, ssim_col in (("Noisy", 3, 4), ("DnCNN", 5, 6), ("U-Net", 7, 8)):
        values = np.asarray([[row[psnr_col], row[ssim_col]] for row in rows])
        print(f"{name}: mean PSNR {values[:, 0].mean():.3f} dB | mean SSIM {values[:, 1].mean():.4f}")
    print(f"Per-image metrics: {metrics_path}")
    print(f"Side-by-side grid: {grid_path}")
    print(f"Denoised full images: {image_dir}")


if __name__ == "__main__":
    main()

