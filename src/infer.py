"""Denoise a full-resolution RGB image with overlap-tiled DnCNN inference."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models import build_model


def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Input RGB image")
    parser.add_argument("output", type=Path, help="Output denoised image path")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/dncnn/best.pt"))
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input image not found: {args.input}")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.tile_size < 16 or args.overlap < 0 or args.overlap >= args.tile_size:
        parser.error("tile-size must be >= 16 and overlap must be in [0, tile-size)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = "U-Net" if checkpoint.get("model_type") == "unet" else "DnCNN"
    amp_enabled = device.type == "cuda" and model_name == "DnCNN"
    model = build_model(checkpoint).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    image = Image.open(args.input).convert("RGB")
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    _, _, height, width = tensor.shape
    tile, stride = args.tile_size, args.tile_size - args.overlap
    pad_h, pad_w = max(0, tile - height), max(0, tile - width)
    if pad_h or pad_w:
        mode = "reflect" if height > 1 and width > 1 else "replicate"
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    padded_h, padded_w = tensor.shape[-2:]
    ys, xs = tile_starts(padded_h, tile, stride), tile_starts(padded_w, tile, stride)

    accum = torch.zeros_like(tensor, dtype=torch.float32)
    weights = torch.zeros((1, 1, padded_h, padded_w), device=device, dtype=torch.float32)
    one_dim = torch.hann_window(tile, periodic=False, device=device, dtype=torch.float32).clamp_min(0.05)
    window = (one_dim[:, None] * one_dim[None, :]).view(1, 1, tile, tile)
    with torch.no_grad():
        for top in ys:
            for left in xs:
                patch = tensor[:, :, top:top + tile, left:left + tile]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    result = model.denoise(patch)
                accum[:, :, top:top + tile, left:left + tile] += result.float() * window
                weights[:, :, top:top + tile, left:left + tile] += window
    output = (accum / weights.clamp_min(1e-6))[0, :, :height, :width].clamp(0, 1)
    out_array = (output.cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_array).save(args.output)
    print(f"Saved {args.output} using {model_name} on {device} ({len(ys) * len(xs)} tiles of {tile}x{tile})")


if __name__ == "__main__":
    main()


