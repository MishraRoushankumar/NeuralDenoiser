# NeuralDenoiser

A semester project for supervised real-world image denoising on SIDD Small (sRGB).

## Dataset

Keep the downloaded dataset outside this repository. Point commands at its `Data` directory, for example:

```powershell
python scripts\prepare_sidd.py --data-root "C:\Users\mishr\Downloads\SIDD_Small_sRGB_Only\Data" --output data\patches
```

The preparation script will pair `NOISY_SRGB_010.PNG` with `GT_SRGB_010.PNG`, split by scene, and create patches.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train DnCNN

Activate the existing Conda environment (`conda activate ml`), then install the requirements if needed. Start with a conservative batch size for a 4 GB GPU:

```powershell
python src\train.py --data data\patches --batch-size 4 --epochs 20
```

Outputs are written to `results/dncnn/`: `best.pt`, `latest.pt`, and `history.csv`. Reduce `--batch-size` to 2 if CUDA runs out of memory. The model predicts the noise residual; inference subtracts it from the noisy image.

## Evaluate the best checkpoint

```powershell
python src\evaluate.py --data data\patches --checkpoint results\dncnn\best.pt
```

This reports mean and standard deviation of PSNR/SSIM for noisy input and denoised patches, and writes per-patch scores under `results\dncnn\evaluation\`.

## Compare against OpenCV Non-Local Means

The comparison defaults to a deterministic 128-patch validation sample to limit CPU time. Use `--max-patches 0` to evaluate the full validation set.

```powershell
python src\compare_baselines.py --checkpoint results\dncnn\best.pt
```

The script saves `metrics.csv` and `comparison_grid.png` under `results\dncnn\classical_comparison\`.

## Denoise a full-resolution image

```powershell
python src\infer.py "path\to\noisy.png" "results\denoised.png" --checkpoint results\dncnn\best.pt
```

Inference uses 128x128 overlapping tiles by default to keep GPU memory use low. Adjust `--tile-size` and `--overlap` as needed.

## Train the U-Net model

Use the same SIDD patches and scene split for a fair comparison. Start with batch size 4; lower it to 2 if CUDA runs out of memory.

```powershell
python src\train_unet.py --data data\patches --output results\unet --epochs 20 --batch-size 4
```

Resume an interrupted run with:

```powershell
python src\train_unet.py --data data\patches --output results\unet --epochs 20 --batch-size 4 --resume results\unet\latest.pt
```

The evaluator, baseline comparison, and inference scripts accept either DnCNN or U-Net checkpoints.

### U-Net numerical stability

U-Net training now defaults to FP32 (`--amp` is optional) and uses gradient clipping with finite-loss checks. Start a fresh run in a separate output folder so the failed mixed-precision log/checkpoint is preserved:

```powershell
python src\train_unet.py --data data\patches --output results\unet_fp32 --epochs 20 --batch-size 2
```

If this runs reliably and you want to try mixed precision, add `--amp` on a new run. Do not resume from the earlier NaN-loss checkpoint.

## Full-resolution held-out comparison

Selects four full-resolution images from each held-out scene (004 and 008), using a fixed seed, then runs tiled DnCNN and U-Net inference. This can take several minutes and may heat the GPU.

```powershell
python src\compare_heldout.py --raw-data "C:\Users\mishr\Downloads\SIDD_Small_sRGB_Only\Data" --dncnn-checkpoint results\dncnn\best.pt --unet-checkpoint results\unet_fp32\best.pt
```

Per-image PSNR/SSIM, denoised images, and a side-by-side grid are written under `results\heldout_full_images\`.

