# Speech-to-Gesture (S2G) · BEAT2

This guide covers preprocessing, training, and evaluation for the FlashMotion Speech-to-Gesture (`S2G`) task on the 25-speaker BEAT2 benchmark (`full55` whole-body representation).

## Released Checkpoints & Experimental Settings

As formulated in the paper, FlashMotion adapts across two distinct inference settings: **1-step real-time synthesis ($\text{NFE}=1$)** and **4-step multi-step refinement ($\text{NFE}=4$)**. Because 1-step direct endpoint prediction ($t=1 \to 0$) and 4-step iterative refinement ($S=4$) operate under different trajectory discretization granularities, `1-step` and `4-step` represent two distinct target settings, each with its own dedicated checkpoint selected on the BEAT2 validation split:

| Setting | Epoch | Relative Path in `FlashMotion-models` | SHA256 |
| :--- | :---: | :--- | :--- |
| `1-step` ($\text{NFE}=1$) | 3200 | `s2g/full55_r2/epoch_03200.pt` | `a6f5dcfab53dace000485ef475b1e714c21c5441209ef3343326d43befda2c2b` |
| `4-step` ($\text{NFE}=4$) | 1500 | `s2g/full55_r2/epoch_01500.pt` | `6834c61dc355ebb740d58edfb7649c9cf26dcb6401c72b4be25423f5b278c002` |

- **Evaluation Protocol:** Follows the official [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk) BEAT2 protocol (`FGD`, Beat Consistency `BC`, and L1 Diversity `DIV`) on the 25-speaker English split (`1,093` training, `106` validation, and `265` test clips at 30 FPS).
- **Shared Deterministic Initial Noise:** During evaluation, every clip uses the deterministic seed `seed + int(sha256(clip_id).hexdigest()[:8], 16)` (`seed=42`), shared across `1-step` and `4-step` settings.

## Representation & Data Preparation

Inputs combine frame-aligned 1024D HuBERT-Large speech features and 300D fastText word embeddings. The `full55` motion representation has 333 channels: 55 local-joint 6D rotations (330D) plus 3 root-motion channels (`[dx, dz, y]` in native SMPL-X Y-up coordinates).

To preprocess the BEAT2 feature cache from raw BEAT2 data, HuBERT-Large, fastText vocabulary, and SMPL-X neutral model:

```bash
conda activate flashmotion-s2g

# 1. Extract per-clip HuBERT + fastText features and rest skeletons
python -B tasks/s2g/prepare.py \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --cache-root /path/to/s2g_cache \
  --hubert /path/to/hubert-large-ls960-ft \
  --vocab /path/to/BEAT2/beat_english_v2.0.0/weights/vocab.pkl \
  --smplx /path/to/emage_evaltools/smplx_models

# 2. Compute train-only normalization statistics (stats_full55.npz)
python -B tasks/s2g/prepare.py \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --cache-root /path/to/s2g_cache \
  --hubert /path/to/hubert-large-ls960-ft \
  --vocab /path/to/BEAT2/beat_english_v2.0.0/weights/vocab.pkl \
  --smplx /path/to/emage_evaltools/smplx_models \
  --statistics-only
```

Alternatively, restore the precomputed cache directly using [`docs/dataset_restore.md`](dataset_restore.md).

## Training

Update paths in [`tasks/s2g/config.json`](../tasks/s2g/config.json) and launch distributed 8-GPU training (batch size 32 per GPU / 256 global, 240-frame windows with stride 120):

```bash
conda activate flashmotion-s2g
torchrun --standalone --nproc_per_node=8 tasks/s2g/train.py \
  --config tasks/s2g/config.json --mode full55 --batch-per-gpu 32
```

## Evaluation

Run [`tasks/s2g/eval.py`](../tasks/s2g/eval.py) to generate all 265 test clips and compute `FGD`, `BC`, and `DIV`:

```bash
# Evaluate 1-step checkpoint (epoch 3200)
python -B tasks/s2g/eval.py \
  --checkpoint /path/to/FlashMotion-models/s2g/full55_r2/epoch_03200.pt \
  --cache-root /path/to/s2g_cache \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --metric-assets /path/to/emage_evaltools \
  --encoder-dir third_party/s2g/emage_evaltools \
  --steps 1 \
  --output /path/to/outputs/s2g_eval_1step

# Evaluate 4-step checkpoint (epoch 1500)
python -B tasks/s2g/eval.py \
  --checkpoint /path/to/FlashMotion-models/s2g/full55_r2/epoch_01500.pt \
  --cache-root /path/to/s2g_cache \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --metric-assets /path/to/emage_evaltools \
  --encoder-dir third_party/s2g/emage_evaltools \
  --steps 4 \
  --output /path/to/outputs/s2g_eval_4step
```
