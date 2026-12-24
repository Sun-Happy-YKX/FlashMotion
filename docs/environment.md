# Environment Setup

Create one Conda environment per task from the repository root. These specifications target Linux `x86_64`, Python `3.10.12`, and PyTorch `2.7.1` with CUDA `12.8`.

## 1. Create and Activate the Task Environment

### Text-to-Motion (`flashmotion-t2m`)
```bash
conda env create -f environments/t2m.yaml
conda activate flashmotion-t2m
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --only-binary=numpy,scipy,scikit-learn,numba,llvmlite -r requirements/t2m.txt
```

### Speech-to-Gesture (`flashmotion-s2g`)
```bash
conda env create -f environments/s2g.yaml
conda activate flashmotion-s2g
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --only-binary=numpy,scipy,scikit-learn,numba,llvmlite -r requirements/s2g.txt
```

### Music-to-Dance (`flashmotion-m2d`)
```bash
conda env create -f environments/m2d.yaml
conda activate flashmotion-m2d
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --only-binary=numpy,scipy,scikit-learn,numba,llvmlite -r requirements/m2d.txt
```

## 2. Build `causal-conv1d` and `mamba-ssm`

Run the following in each activated task environment (replacing `--task t2m` with `s2g` or `m2d` accordingly):

```bash
export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@857842b10546d86aaf05c52570a51fba2eec04d2"
MAMBA_FORCE_BUILD=TRUE MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "mamba-ssm @ git+https://github.com/state-spaces/mamba.git@10b5d6358f27966f6a40e4bf0baa17a460688128"
python -B tools/patch_mamba_interface.py --task t2m --apply
```

The `patch_mamba_interface.py` utility applies a one-line out-of-place `addmm` patch (`third_party/native_patches/`) to `mamba_ssm` so PyTorch forward-over-reverse Jacobian-vector products (`torch.autograd.functional.jvp`) can differentiate cleanly through the selective scan interface during MeanFlow training.

## 3. Build `pytorch3d` (M2D Only)

In `flashmotion-m2d`, build `pytorch3d` `0.7.8` against the installed PyTorch and CUDA toolkit:

```bash
conda activate flashmotion-m2d
FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps \
  "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
```

## 4. Verify Environment

You can inspect the installed packages and native Mamba interface hashes at any time with:

```bash
python -B tools/check_environment.py --task t2m
```
