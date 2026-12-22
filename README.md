# COSMOS-EYE

**Change Observation and Satellite Monitoring Of Slopes — Nepal**

> **Live app:** https://cosmoeye.streamlit.app/ · **Project write-up:** https://rohitchand.me/work/cosmoeye/ · **Portfolio:** https://rohitchand.me — by [Rohit Chand](https://rohitchand.me)

COSMOS-EYE is a self-contained deep-learning pipeline for landslide detection from satellite imagery, built from scratch in PyTorch. It ingests multi-temporal Sentinel-2 and DEM data and produces per-pixel landslide segmentation masks, complete with a bilingual (English/Nepali) interactive dashboard for triage of detected landslide events.

No external cloud APIs are used — the full pipeline (data conversion, training, inference, evaluation, and visualization) runs locally.

---

## Project description

- **Input**: 3 event-aligned temporal windows (PRE / POST / LATE) × 14 bands (10 Sentinel-2 bands, DEM, slope, valid-observation fraction, NDVI) = **42-channel** tiles of shape `(3, 128, 128, 14)`.
- **Model**: custom PyTorch U-Net with SE channel attention, residual blocks, spatial-attention skip connections, deep supervision, and a 16×16 bottleneck.
- **Training**: event-disjoint train/validation split, region-balanced sampling, a separate dev split for choosing the epoch, EMA weight averaging, and a weighted BCE + Dice + Tversky loss. An optional NDVI gate, which drops detections on green ground, was tested but did not raise the overall score, so it is switched off in the released model.
- **Released model**: the average of two U-Nets trained with different sampling and inputs.
- **Accuracy** (released model, 1,362 validation tiles from unseen events): precision 44.0%, recall 44.1%, F1 44.0%, IoU 28.2%. Use it as a screening aid and have a specialist confirm every detection. See [docs/README.md](docs/README.md#results-so-far) for how it was measured and its limits.
- **Output**: per-pixel segmentation masks, tuned decision thresholds, per-tile metrics, and a Streamlit dashboard (`app.py`) showing detection overlays, probability maps, and English/Nepali reports.

For full pipeline details (data layout, architecture, loss, sampling, augmentations), see [docs/README.md](docs/README.md).

---

## Team

| Member | Role |
|---|---|
| Rohit Chand | Leader |
| Alish Roka | Team member |
| Diwash Jung Thapa | Team member |
| Sandeep Thapa | Team member |

---

## How to run the code

### 1. Environment setup

Requires Python 3.13+ and (recommended) an NVIDIA GPU with CUDA 12.x.

```bash
# Create and activate a virtual environment
python -m venv cosmoeye_env
cosmoeye_env\Scripts\activate        # Windows
# source cosmoeye_env/bin/activate   # Linux/macOS

# Install PyTorch from the CUDA index first
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu132

# Install the remaining dependencies
pip install -r requirements.txt
```

### 2. Quickstart (use the pretrained model — no GPU, no data, no training)

The trained weights and tuned threshold are already included in the repository at `models/landslide_unet_weights.pth` + `models/landslide_best_threshold.json` — no download needed.

Then run the demo immediately:

```bash
streamlit run app.py
```

The repo ships **7 sample tiles** in `sample_tiles/` (real Sen12Landslides tiles, ~2.6 MB each), so the dashboard works with no extra downloads. Labels are the dataset's own:

| Tile | Place | Landslide? |
|---|---|---|
| `nepal_s2_218.h5` | Nepal | Yes |
| `thrissur_s2_699.h5` | India | Yes |
| `kyrgyzstan1_s2_3404.h5` | Kyrgyzstan | Yes |
| `newzealand_s2_5209.h5` | New Zealand | Yes |
| `indonesia_s2_265.h5` | Indonesia | Yes |
| `itogon_s2_1129.h5` | Philippines | No |
| `italy_s2_1082.h5` | Italy | No |

They were picked as clear examples that the model gets right, so they show it at its best; see the accuracy above for typical results. All come from the validation split except the Nepal tile, which was used in training. Two ways to use them:

- **App sidebar**: click *"Or upload a custom .h5 file"* and pick a file from `sample_tiles/`, or
- **CLI**: copy them into the data folder first, then run batch/single inference:

```bash
mkdir -p data/TestData/img
copy sample_tiles\*.h5 data\TestData\img     # Windows
# cp sample_tiles/*.h5 data/TestData/img/    # Linux/macOS
python src/predict.py nepal_s2_218.h5
```

> A GitHub release + `tools/download_weights.py` are also provided as a fallback if you want to fetch refreshed weights without cloning them (see [Pretrained model](#pretrained-model)).

### 3. Data preparation (only if retraining)

Download the **Sen12Landslides** dataset (see [Data sources](#data-sources)) and convert raw NetCDF tiles into the standardized h5 temporal stacks:

```bash
python src/convert_sen12.py
```

This creates `data/TrainData/img/` + `data/TrainData/mask/` and the sidecar metadata (`tile_metadata.json`, `norm_stats.npz`, `val_indices.json`).

### 4. Train (only if retraining)

```bash
python train.py 16                                  # 16 epochs, ~35 min on an RTX 4050 laptop
python train.py --epochs 16 --batch 16 --lr 5e-4    # explicit hyperparameters
python train.py 5 --holdout hiroshima itogon        # test transfer to regions left out of training
```

The first run packs the tiles into one ~19 GB cache file in `data/TrainData/`. Each run is saved under `results/training_runs/`. It replaces the released model in `models/` only if it scores a higher validation IoU on the same tiles.

### 5. Run inference / the dashboard

```bash
# Streamlit dashboard (detection overlay, probability map, EN/NE reports)
streamlit run app.py

# CLI inference on a single tile
python src/predict.py <tile_name>

# Batch inference over all tiles
python src/predict.py batch
```

### 6. Evaluate

```bash
python eval_final.py          # reproduce final metrics on the saved checkpoint
python src/confusion_matrix.py
```

---

## Pretrained model

The trained U-Net weights and its tuned threshold are committed directly in the repository (gitignore no longer excludes them), so a fresh clone is immediately runnable:

| Asset | Location |
|---|---|
| `landslide_unet_weights.pth` | First U-Net (31 MB, base_filters 64, ~8.2M params) |
| `ensemble/region_balanced.pth` | Second U-Net, averaged with the first (31 MB) |
| `norm_stats.npz` | Input scaling both networks need |
| `landslide_best_threshold.json` | Detection threshold (0.23), NDVI-gate settings (gate off) and the list of averaged models |
| `models/Old Models/` | Archived checkpoints from earlier runs |

As a fallback, the same files can be fetched from a GitHub Release without cloning the repo:

```bash
python tools/download_weights.py
```

If no release exists yet, publish one from the repository page: **Releases → New release** (tag `v1.0.0`), attach the two files above, and publish.

---

## Data sources

- **Sen12Landslides** — the primary benchmark dataset: Sentinel-2 (10-band) + SRTM DEM over landslide regions, with per-event metadata and pixel-level landslide labels. Each tile carries up to 15 acquisition frames (PRE/POST/LATE event windows).
  - Dataset hub: <https://huggingface.co/datasets/paulhoehn/Sen12Landslides>
  - Paper: Hoehn, P., Heidler, K., Behling, R., Zhu, X. X. (2025). *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection.* Scientific Data 12, 1772. <https://doi.org/10.1038/s41597-025-06167-2>
- **Sentinel-2** — ESA/Copernicus multispectral imagery (used via the Sen12Landslides dataset).
- **SRTM DEM** — digital elevation model (used via the Sen12Landslides dataset).
- **Local reference data** — `data/reference/local_highways.csv`, used by the dashboard for road-blockage proximity alerts (not part of the public dataset).

---

## Attribution

- The **Sen12Landslides dataset** was created by Paul Hoehn, Konrad Heidler, Robert Behling, and Xiao Xiang Zhu (Data Science in Earth Observation, Technical University of Munich / DLR). Please cite their paper when using this project:

  > Hoehn, P., Heidler, K., Behling, R., Zhu, X. X. (2025). *A Spatio-Temporal Dataset for Satellite-Based Landslide Detection.* Scientific Data 12, 1772. https://doi.org/10.1038/s41597-025-06167-2

- **Sentinel-2** data is © ESA/Copernicus, distributed under the Copernicus Programme license terms.
- This project's code and models are developed by the COSMOS-EYE team.

---

## License & disclaimer

This project's code is released under the [MIT License](LICENSE). Datasets and satellite imagery keep their own licences (see Attribution above).

This project is a research/triage aid only. Model outputs are a machine-learning screening tool and **must be verified by a qualified geohazard specialist** before any emergency response or infrastructure decisions.

---

## Run it online (Streamlit Community Cloud)

The `streamlit_cloud/` folder is a ready-made entry point for [Streamlit Community Cloud](https://share.streamlit.io),
which hosts the dashboard for free on CPU:

1. Sign in at share.streamlit.io with GitHub and click **Create app**.
2. Repository: this repo. Branch: the one that contains `streamlit_cloud/`. Main file path: `streamlit_cloud/streamlit_app.py`.
3. Deploy. Streamlit installs the CPU-only packages from `streamlit_cloud/requirements.txt`; the first start takes a few minutes.

Local setup is unchanged: the root `requirements.txt` still targets a CUDA GPU.
