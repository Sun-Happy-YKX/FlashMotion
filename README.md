<div align="center">

# ⚡ FlashMotion: Ultra-Fast Long-Term 3D Motion Generation

**Kaixing Yang · Xulong Tang · Ronghui Li · Xiangyue Zhang · Ziqiao Peng · Mingshuang Luo · Chenxi Zhao · Haoyu Wu · Ju Fan · Hongyan Liu · Puwei Wang · Zijiao Zeng · Jun He**

[![arXiv](https://img.shields.io/badge/arXiv-2611.13626-b31b1b.svg)](https://arxiv.org/abs/2611.13626)
[![Project Page](https://img.shields.io/badge/Project_Page-FlashMotion-2ea44f.svg)](https://sun-happy-ykx.github.io/FlashMotion-Project/)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FlashMotion--models-yellow.svg)](https://huggingface.co/yangkaixing/FlashMotion-models)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)

</div>

---

## 📖 Overview

**FlashMotion** is a unified few-step human motion generation framework that couples **$\mathbf{x}_0$-parameterized MeanFlow** with a **Condition-Selective Bidirectional Mamba (BiMamba)** backbone. Across **Text-to-Motion (T2M)**, **Speech-to-Gesture (S2G)**, and **Music-to-Dance (M2D)**, FlashMotion supports both **1-step real-time generation ($\text{NFE}=1$)** and **4-step multi-step refinement ($\text{NFE}=4$)**.

<p align="center">
  <img src="assets/flashmotion-wordmark.png" width="72%" alt="FlashMotion"/>
</p>

### ✨ Key Highlights

- **Unified Multi-Task & Multi-Setting Formulation:** Adapts one consistent architecture—BiMamba with Cross-Modal AdaIN and condition-selective SSM projections ($\Delta, \mathbf{B}, \mathbf{C}$)—across three distinct motion modalities (**T2M**, **S2G**, **M2D**) and two distinct deployment settings (**1-step** and **4-step**).
- **$\mathbf{x}_0$-Parameterized MeanFlow with Kinematic Supervision:** Predicts clean motion $\hat{\mathbf{x}}_0$ directly and enforces the MeanFlow identity along $(\mathbf{x}_t, t, r)$ via exact Jacobian-vector products (JVPs), enabling direct 3D forward-kinematic (FK), velocity, acceleration, and foot-contact supervision during training.
- **Real-Time Few-Step Inference:** Eliminates two-pass Classifier-Free Guidance (CFG) overhead at test time, achieving **1 NFE** for 1-step synthesis and **4 NFEs** for 4-step synthesis via direct endpoint interpolation:
  $$\mathbf{x}_r = \frac{r}{t}\mathbf{x}_t + \left(1 - \frac{r}{t}\right)\hat{\mathbf{x}}_0(\mathbf{x}_t, t, t-r, \mathbf{c}).$$

---

## 📦 Released Checkpoints & Experimental Settings

All six released paper checkpoints are publicly hosted on Hugging Face at [`yangkaixing/FlashMotion-models`](https://huggingface.co/yangkaixing/FlashMotion-models/tree/fcf613fa1742b1655c7299e10de8c8dfc332a8c6):

| Task | Dataset / Benchmark | Setting | Epoch / Step | Path in `FlashMotion-models` | SHA256 Prefix |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **T2M** | HumanML3D + BABEL | `1-step` ($\text{NFE}=1$) | Epoch 7150 (`step 100100`) | `t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0100100.pt` | `d1f5848ca560...` |
| **T2M** | HumanML3D + BABEL | `4-step` ($\text{NFE}=4$) | Epoch 5850 (`step 81900`) | `t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0081900.pt` | `43cecbb48298...` |
| **S2G** | BEAT2 (`full55`) | `1-step` ($\text{NFE}=1$) | Epoch 3200 | `s2g/full55_r2/epoch_03200.pt` | `a6f5dcfab53d...` |
| **S2G** | BEAT2 (`full55`) | `4-step` ($\text{NFE}=4$) | Epoch 1500 | `s2g/full55_r2/epoch_01500.pt` | `6834c61dc355...` |
| **M2D** | FineDance | `1-step` ($\text{NFE}=1$) | Epoch 2250 | `m2d/genre/train-2250.pt` | `b6f3860cc9c3...` |
| **M2D** | FineDance | `4-step` ($\text{NFE}=4$) | Epoch 2100 | `m2d/genre/train-2100.pt` | `83ef84e3455f...` |

### Why 1-Step and 4-Step Use Dedicated Checkpoints Across Tasks

As formulated in the paper, FlashMotion is designed to adapt across **three distinct motion generation tasks** (`T2M`, `S2G`, `M2D`) and **two distinct inference settings**:
1. **1-step real-time synthesis ($\text{NFE}=1$):** Direct single-step mapping from $t=1 \to r=0$ ($h=1$), prioritizing ultra-low latency.
2. **4-step multi-step refinement ($\text{NFE}=4$):** Iterative refinement over four sub-intervals ($t \in \{1.0, 0.75, 0.50, 0.25\} \to r \in \{0.75, 0.50, 0.25, 0.0\}$, $h=0.25$), prioritizing maximum motion fidelity and transition smoothness.

Because single-step endpoint prediction ($h=1.0$) and 4-step trajectory refinement ($h=0.25$) query the MeanFlow velocity field at different interval granularities, **`1-step` and `4-step` are two distinct target settings**. Providing a dedicated checkpoint selected for each target setting and task is therefore an intentional design choice. During evaluation, both `1-step` and `4-step` settings share the exact same deterministic per-sample initial random noise (`seed=42`).

### Benchmark Split Protocols

- **T2M (HumanML3D + BABEL):** Evaluated on the BABEL long-sequence benchmark cohort (`311` episodes, `621` segments) across Single-Action, Multi-Action, and Mixed protocols (`FID`, `R-Precision`, `Diversity`, `MM-Dist`, `PJ`, `AUJ`).
- **S2G (BEAT2):** Follows the official [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk) 25-speaker BEAT2 protocol (`1,093` train / `106` val / `265` test clips at 30 FPS), reporting `FGD`, `BC`, and `DIV` on `test`.
- **M2D (FineDance):** Although the upstream FineDance paper/README text mentions `train`/`val`/`test` splits, the actual released [FineDance](https://github.com/li-ronghui/FineDance) `cross_genre` data loader and the released [FlowerDance](https://github.com/XulongT/FlowerDance) dataset package only provide `train` and `test` splits (`train_tensor_dataset.pkl` / `data/train` and `test_tensor_dataset.pkl` / `data/test`, without a separate `val` split). We use this released `train` / `test` split package directly and evaluate on the 84-clip `test` split (`FID_k`, `FID_g`, `DIV_k`, `DIV_g`, `BAS`).

---

## 🛠️ Installation & Environment Setup

Create the task-specific Conda environment (Linux `x86_64`, Python `3.10`, PyTorch `2.7.1+cu128`, `causal-conv1d`, and `mamba-ssm`). Full instructions are in [`docs/environment.md`](docs/environment.md).

```bash
# Example for T2M (replace t2m with s2g or m2d for the other tasks)
conda env create -f environments/t2m.yaml
conda activate flashmotion-t2m

python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --only-binary=numpy,scipy,scikit-learn,numba,llvmlite -r requirements/t2m.txt

export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@857842b10546d86aaf05c52570a51fba2eec04d2"
MAMBA_FORCE_BUILD=TRUE MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "mamba-ssm @ git+https://github.com/state-spaces/mamba.git@10b5d6358f27966f6a40e4bf0baa17a460688128"

# Apply the higher-order JVP compatibility patch to mamba_ssm's Python interface
python -B tools/patch_mamba_interface.py --task t2m --apply
```

For **M2D**, install `pytorch3d` as well:

```bash
conda activate flashmotion-m2d
FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
```

### Downloading Checkpoints

```bash
python -B tools/fetch_hf.py manifests/main6_checkpoints_download.json \
  --revision fcf613fa1742b1655c7299e10de8c8dfc332a8c6 \
  --stage-root /path/to/FlashMotion-models \
  --receipt /path/to/receipts/models.json
```

See [`docs/published_artifacts.md`](docs/published_artifacts.md) and [`docs/dataset_restore.md`](docs/dataset_restore.md) for dataset and evaluator asset setup.

---

## 🚀 Training & Evaluation

### 1. Text-to-Motion (T2M · HumanML3D + BABEL)

Detailed documentation: [`docs/t2m.md`](docs/t2m.md).

**Training:**
```bash
conda activate flashmotion-t2m
accelerate launch --num_processes 8 --mixed_precision bf16 tasks/t2m/train.py \
  --data-root /path/to/FloodDiffusion/raw_data \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --output /path/to/outputs/t2m_flashmotion
```

**Evaluation (`1-step` and `4-step`):**
```bash
# 1-step setting (Epoch 7150 / step-0100100.pt)
python -B tasks/t2m/eval.py \
  --checkpoint /path/to/FlashMotion-models/t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0100100.pt \
  --flood-root /path/to/FloodDiffusion \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --canonical /path/to/canonical_gt.npz \
  --steps 1 \
  --seed 42 \
  --output /path/to/outputs/t2m_eval_1step

# 4-step setting (Epoch 5850 / step-0081900.pt)
python -B tasks/t2m/eval.py \
  --checkpoint /path/to/FlashMotion-models/t2m/t2m_adain_selection_8000ep_20260923/adain_selection/checkpoints/step-0081900.pt \
  --flood-root /path/to/FloodDiffusion \
  --embedding-root /path/to/data/umt5_xxl_sentence_features \
  --canonical /path/to/canonical_gt.npz \
  --steps 4 \
  --seed 42 \
  --output /path/to/outputs/t2m_eval_4step
```

---

### 2. Speech-to-Gesture (S2G · BEAT2)

Detailed documentation: [`docs/s2g.md`](docs/s2g.md).

**Preprocessing & Training:**
```bash
conda activate flashmotion-s2g

# Preprocess HuBERT + fastText features and train-split statistics
python -B tasks/s2g/prepare.py \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --cache-root /path/to/s2g_cache \
  --hubert /path/to/hubert-large-ls960-ft \
  --vocab /path/to/BEAT2/beat_english_v2.0.0/weights/vocab.pkl \
  --smplx /path/to/emage_evaltools/smplx_models

# Distributed 8-GPU training
torchrun --standalone --nproc_per_node=8 tasks/s2g/train.py \
  --config tasks/s2g/config.json --mode full55 --batch-per-gpu 32
```

**Evaluation (`1-step` and `4-step`):**
```bash
# 1-step setting (Epoch 3200)
python -B tasks/s2g/eval.py \
  --checkpoint /path/to/FlashMotion-models/s2g/full55_r2/epoch_03200.pt \
  --cache-root /path/to/s2g_cache \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --metric-assets /path/to/emage_evaltools \
  --encoder-dir third_party/s2g/emage_evaltools \
  --steps 1 \
  --output /path/to/outputs/s2g_eval_1step

# 4-step setting (Epoch 1500)
python -B tasks/s2g/eval.py \
  --checkpoint /path/to/FlashMotion-models/s2g/full55_r2/epoch_01500.pt \
  --cache-root /path/to/s2g_cache \
  --raw-root /path/to/BEAT2/beat_english_v2.0.0 \
  --metric-assets /path/to/emage_evaltools \
  --encoder-dir third_party/s2g/emage_evaltools \
  --steps 4 \
  --output /path/to/outputs/s2g_eval_4step
```

---

### 3. Music-to-Dance (M2D · FineDance)

Detailed documentation: [`docs/m2d.md`](docs/m2d.md).

**Training:**
```bash
conda activate flashmotion-m2d
accelerate launch --num_processes 4 tasks/m2d/train.py \
  --data_path /path/to/finedance/data \
  --processed_data_dir /path/to/finedance/data/dataset_backups \
  --project /path/to/outputs/m2d_train \
  --batch_size 64 \
  --epochs 4000
```

**Evaluation (`1-step` and `4-step`):**
```bash
# 1-step setting (Epoch 2250)
python -B tasks/m2d/eval.py \
  --checkpoint /path/to/FlashMotion-models/m2d/genre/train-2250.pt \
  --data-dir /path/to/finedance/data \
  --steps 1 \
  --seed 42 \
  --output /path/to/outputs/m2d_eval_1step

# 4-step setting (Epoch 2100)
python -B tasks/m2d/eval.py \
  --checkpoint /path/to/FlashMotion-models/m2d/genre/train-2100.pt \
  --data-dir /path/to/finedance/data \
  --steps 4 \
  --seed 42 \
  --output /path/to/outputs/m2d_eval_4step
```

---

## 🗂️ Repository Structure

```text
FlashMotion/
├── assets/                   # Architecture overview figures
├── docs/                     # Setup, dataset, and task documentation
├── environments/             # Conda environment specifications (t2m, s2g, m2d)
├── manifests/                # Hugging Face SHA256 download manifests
├── requirements/             # Python package requirements (t2m, s2g, m2d)
├── tasks/
│   ├── t2m/                  # Text-to-Motion (HumanML3D + BABEL)
│   │   ├── model/            # BiMamba + CrossModalAdaIN + Condition-Selective SSM
│   │   ├── t2m_long/         # MeanFlow objective, dataset loader, BABEL evaluator
│   │   ├── precompute_t2m_text.py
│   │   ├── train.py
│   │   └── eval.py
│   ├── s2g/                  # Speech-to-Gesture (BEAT2 full55)
│   │   ├── model.py          # GestureM2D backbone
│   │   ├── loss.py           # MeanFlow + SMPL-X FK loss
│   │   ├── data.py           # BEAT2 dataset and representation utilities
│   │   ├── evaluation.py     # Official SemTalk BEAT2 evaluator
│   │   ├── prepare.py        # Feature cache preprocessing
│   │   ├── train.py          # Distributed training loop
│   │   └── eval.py           # Test-split inference and evaluation
│   └── m2d/                  # Music-to-Dance (FineDance)
│       ├── dataset/          # FineDance dataset and Z-up canonical representation
│       ├── model/            # FlowMatching (MeanFlow) and BiMamba decoder
│       ├── EDGE.py           # Training and evaluation driver
│       ├── train.py          # Training entrypoint
│       └── eval.py           # Test-split inference and evaluation
├── third_party/              # Vendored evaluator tools and Mamba JVP patch
└── tools/                    # Artifact download, data restoration, and patch utilities
```

---

## 📝 Citation

If you find FlashMotion useful for your research, please cite our paper:

```bibtex
@misc{yang2026flashmotion,
  title={FlashMotion: Ultra-Fast Long-Term 3D Motion Generation},
  author={Yang, Kaixing and Tang, Xulong and Li, Ronghui and Zhang, Xiangyue and Peng, Ziqiao and Luo, Mingshuang and Zhao, Chenxi and Wu, Haoyu and Fan, Ju and Liu, Hongyan and Wang, Puwei and Zeng, Zijiao and He, Jun},
  year={2026},
  eprint={2611.13626},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.13626}
}
```

## 📜 License & Acknowledgements

The FlashMotion source code is released under the [MIT License](LICENSE). We gratefully acknowledge upstream codebases and evaluators including [FlowerDance](https://github.com/XulongT/FlowerDance), [EDGE](https://github.com/Stanford-TML/EDGE), [FineDance](https://github.com/li-ronghui/FineDance), [LODGE](https://github.com/li-ronghui/LODGE), [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk), [EMAGE](https://github.com/PantoMatrix/PantoMatrix), [FloodDiffusion](https://github.com/AlayaLab/FloodDiffusion), [text-to-motion](https://github.com/EricGuo5513/text-to-motion), and [Mamba](https://github.com/state-spaces/mamba). Third-party modules and datasets remain subject to their respective upstream licenses (see [`third_party/NOTICE.md`](third_party/NOTICE.md)).
