# COSMOEYE

Self-contained landslide detection pipeline for the **Sen12Landslides** benchmark dataset, built from scratch in PyTorch (no external cloud APIs). Takes Sentinel-2 + DEM temporal satellite imagery and produces per-pixel landslide segmentation masks.

---

## Project status

- Dataset: **Sen12Landslides** (13,628 local tiles; Sentinel-2 10-band + DEM, 15 acquisition frames per tile)
- Model: custom U-Net, **8.1M params** (64 base filters) — SE channel attention, residual blocks, spatial-attention skip connections, deep supervision, 3-level encoder (bottleneck at 16x16)
- Input: 3 event-aligned temporal windows x 14 bands = **42 channels**
- Training: event-disjoint split, region-balanced sampling, EMA, Tversky + weighted BCE/Dice loss, 4-view flip TTA, optional NDVI inference gate (off in the released model)
- Released model: average of two U-Nets

---

## Data layout

Raw NetCDF tiles (`datasets/s2/`) are converted to standardized temporal-stack h5 files (`datasets/TrainData/img/` + `mask/`) with `convert_sen12.py`:

- Each tile is `(3, 128, 128, 14)`: three temporal windows
  - `W1 = PRE` (median of pre-event frames, aligned to per-tile event metadata)
  - `W2 = POST` (median of post-event frames)
  - `W3 = LATE` (frame 14, regrowth reference)
  - Fallback windows `(0-7), (8-13), (14,14)` for tiles without annotations
- Per-window 14-band layout: `0-9` = B02..B12, `10` = DEM (clipped 0-8800), `11` = slope (deg), `12` = valid-observation fraction (SCL-derived), `13` = NDVI
- Observations flagged in Sentinel-2 SCL (cloud, cloud shadow, cirrus, no-data) are excluded from every window median. ~19% of frames are entirely no-data, concentrated in frames 10-13 — i.e. the POST window
- Snow (SCL class 11) is used only where a pixel has no snow-free observation in the window. Cloudy or snowy LATE pixels take the latest clear post-event observation
- Flattened to 42 network channels: `[PRE 0-13 | POST 14-27 | LATE 28-41]`
- Sidecar files in `datasets/TrainData/`:
  - `tile_metadata.json` — annotated flag, event date, annotation id, `pre_post` frame indices for all 13,628 tiles (6,739 annotated)
  - `norm_stats.npz` — per-channel z-score statistics (14,)
  - `pos_frac_cache.npy` — per-tile positive-pixel fractions
  - `val_indices.json` — persisted event-disjoint split (same val set every run)

---

## Architecture (`model.py`)

`CustomUNet(in_channels=42, out_channels=1, base_filters=64)`:

- 3 downsampling levels (keeps a 16x16 bottleneck so small landslide blobs survive)
- Every block: `Conv3x3(BN,ReLU) x2` with reflect padding, **SE channel attention**, 1x1 residual shortcut
- **Spatial attention** on skip connections (CBAM-style)
- Dropout at the bottleneck (0.2) and the two coarse decoder levels (0.1)
- **Deep supervision**: auxiliary 1x1 heads on decoder levels 2 and 3 (`model(x, return_aux=True)`)
- **Change stem** (`ChangeStem`, second released network): adds POST-PRE and LATE-PRE differences with the tile's mean change removed, replaces remaining LATE snow by POST, and hides mean elevation and the validity channel, which let the network recognise the region instead of the landslide

`load_released_model()` averages the probabilities of `landslide_unet_weights.pth` and every file listed under `ensemble` in `landslide_best_threshold.json`.

---

## Training (`train.py`)

```
python train.py 16
python train.py 5 --holdout hiroshima itogon chimanimani   # transfer test, never touches val
```

### Splits
- **Validation** (1,362 tiles, `val_indices.json`): event-disjoint, no tile overlaps a training tile; positive tiles capped at 65%. Used for reporting and for deciding whether to replace the released model
- **Dev** (1,665 tiles, carved out of training): chooses the epoch and the threshold. It contains all of `itogon`, a region the model never trains on, which counts for half of the selection score

### Sampling
- `RegionBalancedSampler`: 60% landslide tiles; regions drawn in proportion to the square root of their tile count, tiles dealt from a shuffled deck. The previous sampler gave every *event* equal weight, so Italy's 2,859 landslide tiles (one event) were drawn 29 times per epoch and only 2,770 of 12,266 tiles were seen

### Loss
`WeightedBCEDiceLoss`: BCE (`pos_weight` 2.0) + Dice (1.5) + Tversky (0.3) + deep-supervision aux loss (0.4). NDVI label-trust weights are available with `--trust-weights`

### Augmentation (on the GPU, `augment_batch`)
Flips, rotation, scale 0.8-1.25, per-window and per-band acquisition jitter, seasonal NDVI shift, band dropout, noise, and hiding the LATE window in 40% of samples

### Optimizer / schedule
- AdamW (lr 5e-4, weight decay 1e-2), OneCycleLR (10% warmup), gradient clipping 1.0, AMP fp16 + TF32, EMA 0.998, early stopping

### Evaluation
- 4-view flip TTA, the same as `predict.py`
- **NDVI gate** (optional, off in the released model): suppresses predictions where post-event NDVI >= 0.48, on the idea that landslides are bare ground. It did not raise the overall score in testing

---

## Inference (`predict.py`)

Loads `landslide_unet_weights.pth`, normalizes with cached stats, applies the tuned threshold. Supports the temporal-stack (N,H,W,14) layout and legacy single-frame inputs.

---

## Utilities

- `convert_sen12.py` — raw .nc -> temporal-stack h5 conversion; builds `tile_metadata.json`
- `geo_lookup.py` — UTM tile coordinates -> WGS84 (pure math, no pyproj) with Google Maps links; exports `datasets/TrainData/tile_coordinates.csv`

---

## Environment

- Python 3.13.14, PyTorch 2.13.0+cu132, CUDA 12.x
- `opencv-python 5.x`, `h5py`, `numpy`
- Active venv: `D:\COSMOEYE\cosmoeye_env`

---

## Results so far

Threshold 0.23, NDVI gate off, on 1,362 validation tiles from unseen events:

| Model and input | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Previous release | 37% | 36% | 36.5% | 22.3% |
| Same model, snow-free composites | – | – | 42.5% | 27.0% |
| **Released: two-model average, snow-free composites** | **44.0%** | **44.1%** | **44.0%** | **28.2%** |
| Second network alone, its own dev threshold (0.725) | 57.1% | 25.9% | 35.6% | 21.7% |

Reproduce with `python src/convert_sen12.py` followed by `python eval_final.py`.

Limits of these numbers:

- Most of the gain comes from cleaner input. Averaging adds 1.2 points (95% range 0.5-2.0, resampling tiles)
- They are slightly optimistic: the snow problem was found, and the averaging chosen, by looking at validation results, and the first network's epoch and the threshold were chosen on this split in an earlier release
- Accuracy varies by region. In Hokkaido, averaging lowers IoU at this threshold from 23.0% to 19.7%, and snow-free input lowered the first network's best IoU in Alaska from 30% to 21%

Earlier 1-epoch test (65/35 val split), where the gate lowered every score:

| Metric | NDVI-gated | Raw |
|---|---|---|
| Precision | 22.6% | 28.6% |
| Recall | 30.1% | 42.4% |
| F1 | 25.8% | 34.2% |
| IoU | 14.8% | 20.6% |
| Threshold | 0.45 | 0.69 |

The 20-epoch run is finished. It used a larger 18.3M-parameter version of the model, which peaked at epoch 1 and then overfit, so the released model is smaller and training now stops early.

---

## References

- **Sen12Landslides**: Hoehn, P., Heidler, K., Behling, R., Zhu, X. X. (2025). *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection*. Scientific Data 12, 1772. https://doi.org/10.1038/s41597-025-06167-2
- Dataset hub: https://huggingface.co/datasets/paulhoehn/Sen12Landslides
- Official benchmark (raw labels, S2+DEM, `S12LS-LD` split): U-ConvLSTM F1 0.63 / IoU 0.46; with **refined labels** F1 > 0.83 (Sentinel-2)

### Roadmap

1. Label-refinement loop (train -> predict -> merge confident predictions + NDVI heuristics into masks -> retrain; largest documented lever, ~+25-30 IoU)
2. Full 15-frame temporal modeling (U-ConvLSTM-style) for comparability with the official benchmark
