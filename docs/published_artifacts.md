# Artifact Downloads and Local Paths

## Paper Checkpoints

The six paper checkpoints are publicly hosted in
[`yangkaixing/FlashMotion-models`](https://huggingface.co/yangkaixing/FlashMotion-models/tree/fcf613fa1742b1655c7299e10de8c8dfc332a8c6)
at revision `fcf613fa1742b1655c7299e10de8c8dfc332a8c6` (see [`manifests/main6_checkpoints_download.json`](../manifests/main6_checkpoints_download.json)).

```bash
python -B tools/fetch_hf.py manifests/main6_checkpoints_download.json \
  --revision fcf613fa1742b1655c7299e10de8c8dfc332a8c6 \
  --stage-root /path/to/FlashMotion-models \
  --receipt /path/to/receipts/models.json
```

## Datasets and Evaluator Assets

Datasets and third-party evaluation/body models remain subject to their upstream licenses (HumanML3D, BABEL, BEAT2, FineDance, SMPL/SMPL-X). For authorized collaborators with access to the private staging repositories:

| Archive | Revision | Contents |
| :--- | :--- | :--- |
| `yangkaixing/FlashMotion-checkpoints` | `1e1ba4135613fcba36f0abf72de9fcde61ef549a` | T2M FloodDiffusion evaluator weights, S2G `AESKConv_240_100.bin` & `mean_vel_smplxflame_30.npy`, and neutral SMPL-X model |
| `yangkaixing/FlashMotion-data` | `52124dfa623e878aa8e4118d4066eb9135a8ca05` | Preprocessed dataset packages and S2G feature cache |

```bash
python -B tools/fetch_hf.py manifests/evaluator_assets_download.json \
  --revision 1e1ba4135613fcba36f0abf72de9fcde61ef549a \
  --stage-root /path/to/FlashMotion-assets \
  --receipt /path/to/receipts/evaluators.json

python -B tools/fetch_hf.py manifests/s2g_body_download.json \
  --revision 1e1ba4135613fcba36f0abf72de9fcde61ef549a \
  --stage-root /path/to/FlashMotion-assets \
  --receipt /path/to/receipts/smplx.json

python -B tools/fetch_hf.py manifests/data_download_complete.json \
  --revision 52124dfa623e878aa8e4118d4066eb9135a8ca05 \
  --stage-root /path/to/FlashMotion-data-stage \
  --receipt /path/to/receipts/data.json
```

Users without access to the private staging archives can obtain the datasets and SMPL-X model (`SMPLX_NEUTRAL_2020.npz`) directly from their official upstream providers:
- **HumanML3D:** [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D)
- **BABEL:** [BABEL Action Recognition & Motion Benchmark](https://babel.is.tue.mpg.de/)
- **BEAT2 & SemTalk Evaluator Assets:** [PantoMatrix / BEAT2](https://pantomatrix.github.io/EMAGE/) and [SemTalk](https://github.com/Xiangyue-Zhang/SemTalk)
- **FineDance:** [li-ronghui/FineDance](https://github.com/li-ronghui/FineDance)
- **SMPL-X:** [Official SMPL-X Download Page](https://smpl-x.is.tue.mpg.de/download.php)
- **HuBERT-Large (`facebook/hubert-large-ls960-ft`):** revision `ece5fabbf034c1073acae96d5401b25be96709d8` on Hugging Face
