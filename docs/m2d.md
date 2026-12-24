# Music-to-Dance (M2D) · FineDance

This guide covers training and evaluation for the FlashMotion Music-to-Dance (`M2D`) task on the FineDance benchmark.

## Released Checkpoints & Reported Metrics

| Setting | Epoch | Relative Path in `FlashMotion-models` | SHA256 | $\text{FID}_k \downarrow$ | $\text{FID}_g \downarrow$ | $\text{DIV}_k \uparrow$ | $\text{DIV}_g \uparrow$ | $\text{BAS} \uparrow$ |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `1-step` ($\text{NFE}=1$) | 2250 | `m2d/genre/train-2250.pt` | `b6f3860cc9c3a5ce8d62bbe419fa50f145654a30af5cffdedc94461285f483e7` | 18.32 | 28.48 | 9.48 | 7.54 | 0.237 |
| `4-step` ($\text{NFE}=4$) | 2100 | `m2d/genre/train-2100.pt` | `83ef84e3455fd12b1fccce5fcce21e8443208ad223eacd2f450d08614b45bcf2` | 15.15 | 21.13 | 9.55 | 6.58 | 0.240 |

### Dataset Version & Protocol Notes

1. **Released FineDance Data Package (`train` and `test` Splits Only):**
   While the upstream [FineDance](https://github.com/li-ronghui/FineDance) README text mentions `train`/`val`/`test` splits, the actual released FineDance `cross_genre` dataset loader and the released [FlowerDance](https://github.com/XulongT/FlowerDance) preprocessed data package only contain `train` and `test` splits (`train_tensor_dataset.pkl` / `data/train` and `test_tensor_dataset.pkl` / `data/test`, with no separate `val` split files or loader branch). Following the released [FlowerDance](https://github.com/XulongT/FlowerDance) data package, models are trained on `train` and evaluated on the 84-clip `test` split (`1,020` frames at 30 FPS).
2. **Why `1-step` and `4-step` Use Dedicated Checkpoints:**
   As formulated in the paper, FlashMotion adapts across two distinct inference settings: **1-step real-time generation ($\text{NFE}=1$)** and **4-step multi-step refinement ($\text{NFE}=4$)**. Because 1-step direct endpoint prediction ($t=1 \to 0$) and 4-step iterative refinement ($S=4$) operate at different discretization granularities of the MeanFlow trajectory, `1-step` and `4-step` represent two distinct target deployment settings (`train-2250.pt` for `1-step` and `train-2100.pt` for `4-step`). Both settings share the exact same deterministic initial random noise (`seed=42`) during evaluation.

## Data Layout

Restore the FineDance dataset and cached tensor files (see [`docs/dataset_restore.md`](dataset_restore.md)) into `<data_dir>`:

```text
<data_dir>/
  dataset_backups/
    train_tensor_dataset.pkl
    test_tensor_dataset.pkl
  test/
    motions_sliced/*.pkl
    wavs_sliced/*.wav
    baseline_feats/*.npy
    label/*.json
```

Inputs use 35D music features and 16-way genre conditioning. Motion is represented as 151 channels: 4 foot-contact labels, 3 canonical root channels (`[vx, vy, z]` in Z-up coordinates), and 24-joint 6D SMPL rotations (144D).

## Training

Launch 4-GPU training (batch size 64 per GPU / 256 global, 4000 epochs, Adan optimizer with `lr=2e-4`):

```bash
conda activate flashmotion-m2d
accelerate launch --num_processes 4 tasks/m2d/train.py \
  --data_path /path/to/finedance/data \
  --processed_data_dir /path/to/finedance/data/dataset_backups \
  --project /path/to/outputs/m2d_train \
  --batch_size 64 \
  --epochs 4000 \
  --save_interval 50
```

## Evaluation

Run [`tasks/m2d/eval.py`](../tasks/m2d/eval.py) to evaluate a checkpoint on the 84 FineDance test clips (`FID_k`, `FID_g`, `DIV_k`, `DIV_g`, `BAS`, `PFC`):

```bash
# Evaluate 1-step checkpoint (epoch 2250)
python -B tasks/m2d/eval.py \
  --checkpoint /path/to/FlashMotion-models/m2d/genre/train-2250.pt \
  --data-dir /path/to/finedance/data \
  --steps 1 \
  --seed 42 \
  --output /path/to/outputs/m2d_eval_1step

# Evaluate 4-step checkpoint (epoch 2100)
python -B tasks/m2d/eval.py \
  --checkpoint /path/to/FlashMotion-models/m2d/genre/train-2100.pt \
  --data-dir /path/to/finedance/data \
  --steps 4 \
  --seed 42 \
  --output /path/to/outputs/m2d_eval_4step
```

Evaluation writes `metrics.json` inside `--output`. Pass `--save-motions` if you also wish to retain the generated SMPL `.pkl` files.
