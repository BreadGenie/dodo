# MicroMatte

Compact recurrent portrait matting model with a differentiable Fast Guided Filter (`FGF`), multi-teacher webcam distillation, 4-stage resumable training, evaluation/drift testing, and FP16 bundle export for browser inference (`suite/public/meet/models/`).

## Quickstart (Local)

```bash
cd tools/micromatte
pip install -e ".[dev,train]"

# 1. Run tests
pytest

# 2. Fast zero-download 4-stage smoke test + FP16 export
python -m micromatte.train --smoke-test --checkpoint-dir runs/smoke

# 3. Auto-download & stream compact datasets (no manual zip wrangling!)
python -m micromatte.prepare_data --output-dir data --preset fast

# 4. Evaluate exported bundle + short state-drift check
python -m micromatte.eval \
  --bundle-dir runs/smoke/export \
  --save-grid runs/smoke/grid.png \
  --drift-steps 1000
```

## Automated Dataset Preparation (`prepare_data.py`)

`python -m micromatte.prepare_data` streams verified, public, non-gated HuggingFace datasets directly to compact resized files (`--height 256 --width 448`, aspect-preserving cover crop) and writes `data/dataset_summary.json` with exact `fg_roots`, `bg_roots`, and `webcam_raw_dir` paths:

- **Portraits (continuous alpha mattes)**: `nobg/P3M-10K` (`P3M_500_NP` + `train`), `nobg/HIM-2K` (`natural`), `realdream-ai/ppm-matting` (`PPM-100.zip`), plus `nobg/humans-rgba` in `--preset full`.
- **Backgrounds**: `unography/BG-20k-800px` and `1aurent/ADE20K` (filtered to person-free indoor rooms).
- **Webcam talking-head clips**: `saeed-5959/celebv_hq_head_talking` individual short `.mp4` clips (~0.5 MB each), plus any personal `.mp4`/`.webm` clips you drop into `data/webcam_raw/`. Falls back to smooth pan/zoom composite `.mp4` clips if no videos can be fetched.

```bash
# Inspect verified source registry and installed dependencies
python -m micromatte.prepare_data --check

# Preview exact download plan without fetching data
python -m micromatte.prepare_data --dry-run --preset fast

# Download fast preset (~2,000 portraits + ~2,000 backgrounds + ~40 talking-head clips)
python -m micromatte.prepare_data --output-dir data --preset fast

# Download full preset (~11,800 portraits + ~5,500 backgrounds + ~160 talking-head clips)
python -m micromatte.prepare_data --output-dir data --preset full
```

## Apple Silicon Metal (MPS) Training

`train.py`, `distill.py`, and `eval.py` auto-select `cuda -> mps -> cpu` with `--device auto`.

- **Student training & iteration (`MicroMatte-S`, 65K params)**: Runs directly on Apple Silicon Metal (`--device mps`) with unified memory and zero Colab timeouts. By default `--amp auto` keeps FP32 on MPS for BPTT gradient stability (pass `--amp bf16` on M3/M4 macOS 14+ if desired).
- **Teacher pseudo-labeling (`BiRefNet-matting`)**: Supported on MPS (set `PYTORCH_ENABLE_MPS_FALLBACK=1` if an op falls back to CPU), or run the one-time distillation pass on a Colab A100/L4 and train the student locally on Metal.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m micromatte.train \
  --device mps \
  --fg-roots data/portraits/p3m_10k_np data/portraits/p3m_10k data/portraits/him_2k_natural data/portraits/ppm_100 \
  --bg-roots data/backgrounds/bg20k data/backgrounds/ade20k_indoor \
  --distilled-roots runs/distilled_shards \
  --checkpoint-dir runs/micromatte_s_mps
```

## Google Colab Training

Open [`notebooks/train_micromatte_colab.ipynb`](notebooks/train_micromatte_colab.ipynb) in Google Colab (A100 / L4 / T4) and click **Runtime → Run all**. It automatically:

1. Detects GPU tier, auto-tunes batch size / epochs / AMP, and mounts Google Drive (`/content/drive/MyDrive/micromatte_runs`).
2. Clones the repo (or accepts an uploaded `micromatte.zip` if private) and installs `.[dev,train]`.
3. Runs a quick `--smoke-test` sanity check.
4. Runs `python -m micromatte.prepare_data --output-dir /content/data --preset fast` (with an optional cell to upload personal MacBook webcam `.mp4` clips into `/content/data/webcam_raw/`).
5. Runs offline multi-teacher distillation (`python -m micromatte.distill --teacher ensemble`).
6. Runs resumable 4-stage training (`Stage 1 -> Stage 2 -> Stage 3 -> Stage 4`) saving `latest.pt`, `best.pt`, and `metrics.jsonl` to Drive.
7. Evaluates metrics (`SAD`, `MAD`, `MSE`, `Grad`, `Conn`, `dtSSD`), renders an inline comparison grid, and runs the 60-minute (`108,000`-step) FP16 state-drift test.
8. Zips and downloads `micromatte_bundle.zip` (`micromatte-s.fp16.bin`, `manifest.json`, `golden_vectors.bin`, `golden_manifest.json`).

## Pipeline Stages

| Stage | Objective | Details |
| --- | --- | --- |
| `stage1` | Static portrait pretrain | `T=1`, ConvGRU states zero-initialized per frame |
| `stage2` | Video matting BPTT | `T=8..15` clips, ConvGRU active, temporal `dtSSD` + `fg` losses |
| `stage3` | Mixed KD + GT w/ FGF | 60% distilled webcam shards + 40% GT video, differentiable `FastGuidedFilter` active |
| `stage4` | Rep-fold + FP16 tune | Calls `model.fuse()`, low-LR FP16-simulated fine-tune, exports FP16 bundle |

## Dataset Layout

```text
data/
  dataset_summary.json
  portraits/<source_name>/{fg,alpha}/*.png
  backgrounds/<source_name>/*.jpg
  webcam_raw/*.mp4
```

Distill webcam clips into FP16 `.npz` shards before Stage 3:

```bash
python -m micromatte.distill \
  --input-dir data/webcam_raw \
  --output-dir runs/distilled_shards \
  --teacher ensemble \
  --height 256 --width 448
```

Check available teacher dependencies with `python -m micromatte.distill --check`.

## Deployment

Copy the exported bundle into `suite/public/meet/models/`:

- `micromatte-s.fp16.bin`
- `manifest.json`
- `golden_vectors.bin`
- `golden_manifest.json`
