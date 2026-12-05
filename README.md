# LiverMRI-MultiStage

Code, split manifests and results for the manuscript *LiverMRI-MultiStage: A Leakage-Aware Evaluation of a Multi-Stage
Deep Learning Framework for Multi-Class Liver Tumor Classification* (under review).

The pipeline classifies 2D liver images into five classes (angiosarcoma, cholangiocarcinoma, healthy, hemangioma and
hepatocellular carcinoma). Six enhancement methods, six unsupervised foreground-extraction methods and six
feature-optimization methods are benchmarked on validation data, and the selected methods are combined with six
ImageNet-pretrained backbones through a multi-scale head. The evaluation first audits the dataset for duplicated images
and then compares the stages in a cumulative ablation (A0 baseline, A1 + enhancement, A2 + foreground mask,
A3 + feature optimization) on a duplicate-free grouped split.

## Repository layout

| Path | Content |
|---|---|
| `src/liver_cancer/` | Pipeline modules. `revision.py` holds the duplicate audit, grouped split, ablation, shortcut controls and bootstrap statistics; `revision_cli.py` is its command line. |
| `configs/revision.yaml` | Settings of all reported experiments. |
| `configs/default.yaml` | Settings of the initial submission (kept for `verify_submission.py`). |
| `make_paper_assets.py` | Regenerates every table and figure of the paper from `outputs_r1/`. |
| `verify_submission.py` | Re-executes the pipeline of the initial submission and compares it with its saved outputs. |
| `outputs_r1/` | Results: duplicate audit, split manifests, and for every run the metrics, bootstrap intervals, per-class report, confusion matrix, training history and test-set predictions (class probabilities). `paper_assets/` contains all tables (CSV) and figures (PNG). |
| `outputs/` | Saved outputs of the initial submission (without model checkpoints). |
| `tests/` | Unit tests (`pytest`). |

Model checkpoints and the preprocessed image cache (about 10 GB) are not included; the commands below regenerate them.

## Data

Download the Liver Cancer Multiclass Dataset (version 1, CC0-1.0) from Kaggle:
https://www.kaggle.com/datasets/ucimachinelearning/liver-cancer-multiclass-dataset

Place the five class folders in `Liver_Dataset/` at the repository root (for example
`Liver_Dataset/Angiosarcoma/AS_0002.jpg`). Our copy contains 11,991 files. `outputs_r1/audit/image_audit.csv` lists the
SHA-256 hash of every file, so you can check that your copy is identical:

```python
import hashlib, pandas as pd
audit = pd.read_csv("outputs_r1/audit/image_audit.csv")
mismatch = [p for p, h in zip(audit.path, audit.sha256) if hashlib.sha256(open(p, "rb").read()).hexdigest() != h]
print(len(audit), "files checked,", len(mismatch), "differ")
```

## Setup

Python 3.12 was used. Install PyTorch for your CUDA version first (see pytorch.org), then:

```bash
pip install -e .
```

`requirements.txt` lists the exact versions used for the reported results.

## Reproducing the results

Run all commands from the repository root.

```bash
python -m liver_cancer.revision_cli audit                          # SHA-256 copies and near-duplicate families
python -m liver_cancer.revision_cli splits                         # image-level split and duplicate-free grouped split
python -m liver_cancer.revision_cli baselines                      # learning-free / anatomy-free reference classifiers
python -m liver_cancer.revision_cli run --protocol grouped         # ablation A0-A3, six backbones, seeds 42-44
python -m liver_cancer.revision_cli run --protocol grouped --controls   # shortcut controls (body only, corners only)
python -m liver_cancer.revision_cli run --protocol image_level     # the same ablation on the image-level split
python make_paper_assets.py                                        # all tables and figures, including the paired comparison
pytest                                                             # unit tests
```

Method selection uses validation data only and is written to `outputs_r1/<split>/selection.json` before any classifier
is trained. The full grouped protocol takes several hours on a single laptop GPU (NVIDIA RTX 5070 Ti, 12 GB). Finished
runs are skipped when a command is restarted.

`python verify_submission.py --with-features` re-executes the benchmarks of the initial submission. Its check of the
former classification results needs the original model checkpoints, which are not part of this repository.

## Licence

The code is released under the MIT licence (`LICENSE`). The image data are distributed by their provider under CC0-1.0
and are not included here.

## Citation

The manuscript is under review; citation details will be added after publication.
