# Third-Party Code and Evaluator Attribution

This file documents the upstream sources and licenses of third-party code and evaluation utilities included in or adapted by this repository.

## 1. Music-to-Dance (M2D) & Shared Backbone Utilities

As described in the paper, FlashMotion builds upon and extends the **FlowerDance** and **EDGE** codebases:

- **EDGE** (`Stanford-TML/EDGE`, MIT License, Copyright (c) 2023 Jonathan Tseng, [`third_party/m2d/LICENSE.EDGE.MIT.txt`](m2d/LICENSE.EDGE.MIT.txt)):
  - Upstream foundation for `tasks/m2d/dataset/masks.py`, `tasks/m2d/dataset/preprocess.py`, `tasks/m2d/dataset/quaternion.py`, `tasks/m2d/dataset/scaler.py`, `tasks/m2d/model/eval_pfc.py`, `tasks/m2d/model/utils.py`, and `tasks/m2d/vis.py`, as well as `tasks/t2m/model/utils.py`.
- **FlowerDance** (`XulongT/FlowerDance`):
  - Developed by paper co-author Xulong Tang (`XulongT/FlowerDance`) on top of `Stanford-TML/EDGE`. Although the upstream `XulongT/FlowerDance` repository does not contain a separate standalone `LICENSE` file, all FlowerDance-derived files in this repository (`tasks/m2d/dataset/dance_dataset.py`, `tasks/m2d/model/cls.py`, `tasks/m2d/model/metric.py`, `tasks/m2d/model/model.py`, `tasks/m2d/EDGE.py`, `tasks/m2d/args.py`, and `tasks/t2m/model/model.py`) are included and released with the direct authorization of the original author Xulong Tang, while preserving the upstream MIT and BSD attributions for the underlying `EDGE`, `lucidrains`, and `fairmotion` components.
- **Adan-pytorch & rotary-embedding-torch** (`lucidrains/Adan-pytorch` and `lucidrains/rotary-embedding-torch`, MIT License, Copyright (c) 2022 Phil Wang, [`third_party/m2d/LICENSE.lucidrains.MIT.txt`](m2d/LICENSE.lucidrains.MIT.txt)):
  - `tasks/m2d/model/adan.py` and `tasks/t2m/model/adan.py` are adapted from `lucidrains/Adan-pytorch` (originally vendored via `Stanford-TML/EDGE`).
  - `tasks/m2d/model/rotary_embedding_torch.py` and `tasks/t2m/model/rotary_embedding_torch.py` are adapted from `lucidrains/rotary-embedding-torch` (originally vendored via `Stanford-TML/EDGE`).
- **fairmotion** (`tasks/m2d/model/features/geometric.py`, `tasks/m2d/model/features/kinetic.py`, `tasks/m2d/model/features/utils.py`):
  - BSD-3-Clause License (Copyright (c) Facebook, Inc. and its affiliates; modified by Ruilong Li). The full BSD license header is retained in each file.

## 2. Text-to-Motion (T2M)

The evaluator utilities in `third_party/t2m/FloodDiffusion/metrics/tools` are adapted from:
- **FloodDiffusion** (`AlayaLab/FloodDiffusion`, Apache-2.0, [`third_party/t2m/FloodDiffusion/LICENSE`](t2m/FloodDiffusion/LICENSE) and [`third_party/t2m/FloodDiffusion/THIRD_PARTY_LICENSES.md`](t2m/FloodDiffusion/THIRD_PARTY_LICENSES.md))
- **text-to-motion** (`EricGuo5513/text-to-motion`, MIT License, Copyright (c) 2022 Chuan Guo, [`third_party/t2m/LICENSE.text-to-motion.MIT.txt`](t2m/LICENSE.text-to-motion.MIT.txt))

## 3. Speech-to-Gesture (S2G)

The evaluator modules in `third_party/s2g/emage_evaltools` are adapted from:
- **emage_evaltools / PantoMatrix** (`H-Liu1997/emage_evaltools`, Apache-2.0, [`third_party/s2g/LICENSE.Apache-2.0.txt`](s2g/LICENSE.Apache-2.0.txt))
- **SemTalk** (`Xiangyue-Zhang/SemTalk`, evaluation protocol and BEAT2 25-speaker split conventions)
- **TM2T** (`EricGuo5513/TM2T`, MIT License, Copyright (c) 2022 Chuan Guo, [`third_party/s2g/LICENSE.TM2T.MIT.txt`](s2g/LICENSE.TM2T.MIT.txt))
- **DeepMotionEditing** (`DeepMotionEditing/deep-motion-editing`, BSD-2-Clause-style license retained in the header of [`third_party/s2g/emage_evaltools/skeleton_DME.py`](s2g/emage_evaltools/skeleton_DME.py))

## 4. Native Mamba Selective-Scan JVP Patch

The Mamba selective-scan Python interface patch in `third_party/native_patches/` is derived from:
- **Mamba** (`state-spaces/mamba`, Apache-2.0, [`third_party/native_patches/LICENSE.mamba.Apache-2.0.txt`](native_patches/LICENSE.mamba.Apache-2.0.txt)). See [`third_party/native_patches/README.md`](native_patches/README.md) for details.

## 5. Datasets and Body Models

All benchmark datasets (**HumanML3D**, **BABEL**, **BEAT2**, **FineDance**) and body models (**SMPL**, **SMPL-X**) remain subject to their respective upstream academic and research licenses. Obtain datasets and body models under their official provider terms; this code repository does not grant public redistribution rights for restricted datasets or body models.
