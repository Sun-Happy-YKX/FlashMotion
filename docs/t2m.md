# Text-to-Motion (T2M) · HumanML3D + BABEL

This guide covers training and evaluation for the FlashMotion Text-to-Motion (`T2M`) task on HumanML3D and the BABEL long-sequence benchmark.

## Released Checkpoints & Experimental Settings

As described in the paper, FlashMotion adapts across two distinct inference settings: **1-step real-time generation ($\text{NFE}=1$)** and **4-step multi-step refinement ($\text{NFE}=4$)**. Because single-step direct mapping ($t=1 \to 0$) and 4-step iterative refinement ($S=4$) operate under different trajectory discretization granularities, `1-step` and `4-step` are two distinct target settings, each with its own dedicated checkpoint:

| Setting | Epoch (`Step`) | Relative Path in `FlashMotion-models` | SHA256 |
| :--- | :--- | :--- | :--- |
| `1-step` ($\text{NFE}=1$) | Epoch 7150 (`step-0100100.pt`) | `t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0100100.pt` | `d1f5848ca560c7812566abef413d1f532e3652f44030af4388ef3447a5932846` |
| `4-step` ($\text{NFE}=4$) | Epoch 5850 (`step-0081900.pt`) | `t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0081900.pt` | `43cecbb482982352754364706ee14932812a22da70606fc1ec412c4663e19c9d` |

During evaluation, both `1-step` and `4-step` settings share the exact same deterministic per-episode and per-segment initial random noise (`seed=42`):
- **Multi-segment episode seed:** `stable_seed(seed, episode_name)`
- **Standalone single-segment seed:** `stable_seed(seed, episode_name, segment_index, "single")`

## Data & Evaluator Layout

After completing [environment setup](environment.md), [artifact downloads](published_artifacts.md), and [dataset restoration](dataset_restore.md), assemble the Flood evaluator directory as follows:

```text
<flood_root>/
  metrics/tools/t2m_evaluator.py
  metrics/tools/word_vectorizer.py
  deps/t2m/humanml3d/{text_encoder,movement_encoder,motion_encoder}.pt
  deps/t2m/meta/{mean,std}.npy
  deps/glove/{our_vab_data.npy,our_vab_idx.pkl,our_vab_words.pkl}
  raw_data/HumanML3D/...
  raw_data/BABEL_streamed/...
```

Precomputed UMT5-XXL frame-level text features are placed in `<embedding_root>` (`embeddings.npy` and `text_index.json`).

## Training

FlashMotion T2M trains jointly on `HumanML3D` and `BABEL_streamed` in the 263D HumanML3D representation using the `tr_only` MeanFlow objective (`fm=1.0`, `rec=0.636`, `vel=0.323`, `acc=0.2`, `fk=0.646`) with `OneShotT2MDecoder` (BiMamba + Cross-Modal AdaIN + condition-selective $\Delta/\mathbf{B}/\mathbf{C}$).

```bash
conda activate flashmotion-t2m
accelerate launch --num_processes 8 --mixed_precision bf16 tasks/t2m/train.py \
  --data-root /path/to/FloodDiffusion/raw_data \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --output /path/to/outputs/t2m_flashmotion \
  --batch-size 288 \
  --max-steps 112000 \
  --save-every-epochs 50 \
  --seed 42
```

## Evaluation

Run [`tasks/t2m/eval.py`](../tasks/t2m/eval.py) to evaluate either checkpoint on the 311-episode (`621`-segment) BABEL long-sequence benchmark across `single`, `multi`, and `mixed` protocols (`FID`, `R-Precision`, `Diversity`, `MM-Dist`, `PJ`, `AUJ`):

```bash
# Evaluate 1-step checkpoint (epoch 7150)
python -B tasks/t2m/eval.py \
  --checkpoint /path/to/FlashMotion-models/t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0100100.pt \
  --flood-root /path/to/FloodDiffusion \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --canonical /path/to/canonical_gt.npz \
  --steps 1 \
  --seed 42 \
  --output /path/to/outputs/t2m_eval_1step

# Evaluate 4-step checkpoint (epoch 5850)
python -B tasks/t2m/eval.py \
  --checkpoint /path/to/FlashMotion-models/t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0081900.pt \
  --flood-root /path/to/FloodDiffusion \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --canonical /path/to/canonical_gt.npz \
  --steps 4 \
  --seed 42 \
  --output /path/to/outputs/t2m_eval_4step
```

Evaluation outputs `embeddings.npz` and `metrics.json` inside `--output`.
