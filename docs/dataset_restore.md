# Dataset Restoration Guide

For authorized collaborators who have downloaded the staged dataset tar archives from `yangkaixing/FlashMotion-data` using `tools/fetch_hf.py` (see [`docs/published_artifacts.md`](published_artifacts.md)), `tools/restore_data.py` extracts and verifies each package against its SHA256 member manifest.

## Usage

```bash
# Dry-run verification of archive shards
python -B tools/restore_data.py \
  --stage-root /path/to/FlashMotion-data-stage \
  --manifest /path/to/FlashMotion-data-stage/m2d/canonical-stable-v2-members.json \
  --manifest-sha256 <MEMBERS_JSON_SHA256> \
  --output /path/to/restored/m2d_canonical \
  --dry-run

# Extract and verify all members
python -B tools/restore_data.py \
  --stage-root /path/to/FlashMotion-data-stage \
  --manifest /path/to/FlashMotion-data-stage/m2d/canonical-stable-v2-members.json \
  --manifest-sha256 <MEMBERS_JSON_SHA256> \
  --output /path/to/restored/m2d_canonical \
  --execute
```

## Package Layouts

| Task & Package | Extracted Directory Structure |
| :--- | :--- |
| **T2M** `babel-streamed` | `raw_data/BABEL_streamed/...` |
| **T2M** `humanml3d` | `raw_data/HumanML3D/...` |
| **T2M** `text-features` | `data/umt5_xxl_sentence_features/...` |
| **T2M** `cohort311` | `cohort311/...` |
| **S2G** `beat2-selected-raw` | `raw/beat_english_v2.0.0/...` |
| **S2G** `cache-exact` | `cache/...` |
| **M2D** `canonical-stable-v2` | `data/dataset_backups_stable_v2/...` |
| **M2D** `finedance-source` | `data_source/...` |

For **M2D**, place the extracted `train_tensor_dataset.pkl` and `test_tensor_dataset.pkl` inside `<data_dir>/dataset_backups/` and copy `data_source/test` to `<data_dir>/test/`.
