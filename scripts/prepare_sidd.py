"""Patchify paired SIDD Small sRGB images with a scene-level split."""
import argparse
import csv
import random
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True, help="SIDD Small Data directory")
    parser.add_argument("--output", type=Path, default=Path("data/patches"))
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-patches-per-image", type=int, default=64,
                        help="Randomly sample at most this many paired patches per image")
    args = parser.parse_args()

    if args.patch_size <= 0 or args.stride <= 0 or args.max_patches_per_image <= 0:
        parser.error("patch-size, stride, and max-patches-per-image must be positive")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if not args.data_root.is_dir():
        parser.error(f"Data directory does not exist: {args.data_root}")

    instances = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    print(f"Found {len(instances)} scene-instance folders in {args.data_root}")
    if len(instances) != 160:
        print("Warning: expected 160 scene instances per the SIDD Small readme.")

    # Keep all captures of a scene number in one split to prevent scene leakage.
    group_names = sorted({p.name.split("_")[1] for p in instances if len(p.name.split("_")) > 1})
    split_rng = random.Random(args.seed)
    split_rng.shuffle(group_names)
    n_val = max(1, round(len(group_names) * args.val_fraction))
    val_groups = set(group_names[:n_val])
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []

    for instance in instances:
        noisy = instance / "NOISY_SRGB_010.PNG"
        clean = instance / "GT_SRGB_010.PNG"
        if not noisy.is_file() or not clean.is_file():
            missing.append(instance.name)
            continue
        split = "val" if instance.name.split("_")[1] in val_groups else "train"
        with Image.open(noisy) as noisy_file, Image.open(clean) as clean_file:
            noisy_img, clean_img = noisy_file.convert("RGB"), clean_file.convert("RGB")
            if noisy_img.size != clean_img.size:
                raise ValueError(f"Pair size mismatch in {instance.name}: {noisy_img.size} vs {clean_img.size}")
            width, height = noisy_img.size
            positions = [(top, left)
                         for top in range(0, height - args.patch_size + 1, args.stride)
                         for left in range(0, width - args.patch_size + 1, args.stride)]
            if len(positions) > args.max_patches_per_image:
                sample_rng = random.Random(f"{args.seed}:{instance.name}")
                positions = sorted(sample_rng.sample(positions, args.max_patches_per_image))
            for patch_index, (top, left) in enumerate(positions):
                stem = f"{instance.name}_{patch_index:04d}.png"
                noisy_rel = Path(split) / "noisy" / stem
                clean_rel = Path(split) / "clean" / stem
                noisy_path, clean_path = args.output / noisy_rel, args.output / clean_rel
                noisy_path.parent.mkdir(parents=True, exist_ok=True)
                clean_path.parent.mkdir(parents=True, exist_ok=True)
                box = (left, top, left + args.patch_size, top + args.patch_size)
                noisy_img.crop(box).save(noisy_path)
                clean_img.crop(box).save(clean_path)
                rows.append((split, instance.name, noisy_rel.as_posix(), clean_rel.as_posix()))
            if not positions:
                print(f"Warning: {instance.name} smaller than patch size; no patches generated")

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("split", "scene_instance", "noisy", "clean"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} paired patches to {args.output}")
    print(f"Maximum patches per image: {args.max_patches_per_image}")
    print(f"Validation scene numbers: {', '.join(sorted(val_groups))}")
    if missing:
        print(f"Skipped {len(missing)} incomplete instances: {', '.join(missing)}")


if __name__ == "__main__":
    main()
