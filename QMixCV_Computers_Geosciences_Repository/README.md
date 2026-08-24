# Q-Mix-CV reproducibility repository

This repository accompanies the manuscript **“Interpretable prediction of shear strength parameters in coarse-grained soils using local Mixup augmentation and leakage-controlled cross-validation.”**

The workflow predicts cohesion (`c`) and internal friction angle (`phi`) using RF, GBR, KNN and 1D-CNN. A fixed **70% development / 30% independent test** split is created before any data-dependent preprocessing, augmentation, cross-validation or hyperparameter selection. Model development uses repeated nested cross-validation with fold-local preprocessing and KNN-constrained local Mixup.

## Public-release principle

The complete experimental dataset is **not included**. The public source code retains the full validation logic, including the **10-repeat × 5-fold outer CV** and inner-CV tuning, but the main pipeline does **not write numerical result tables, sample identifiers, OOF predictions or independent-test predictions to disk**. Numerical summaries are calculated in memory and printed to the console only.

The supplied `data/example_synthetic.csv` is artificial and is intended only for installation/workflow testing. It cannot reproduce the numerical values reported in the manuscript.

## Repository contents

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── src/
│   └── qmixcv_pipeline.py
├── scripts/
│   ├── run_full_analysis.py
│   ├── validate_installation.py
│   └── generate_synthetic_example.py
├── data/
│   ├── example_synthetic.csv
│   ├── data_dictionary.csv
│   └── README.md
├── analysis/
│   ├── fig05_pca_tsne.py
│   ├── fig06_ablation.py
│   ├── shap_common.py
│   ├── fig09_10_shap_importance.py
│   ├── fig11_12_shap_dependence.py
│   └── README.md
└── docs/
    ├── USER_GUIDE.md
    ├── REPRODUCIBILITY_CHECKLIST.md
    ├── CODE_STATUS_CHECKLIST.md
    ├── DATA_AND_CODE_AVAILABILITY_TEXT.md
    └── GITHUB_UPLOAD_GUIDE.md
```

## Installation

The intended environment is Python 3.9. The pinned core versions follow the analysis environment used for the revised workflow.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Quick installation check

This uses only the public synthetic dataset and a KNN smoke test. It follows a **70/30** split and does not reproduce manuscript results.

```bash
python scripts/validate_installation.py
```

## Full analysis

```bash
python scripts/run_full_analysis.py --data PATH_TO_DATA.xlsx
```

For a fast workflow check only:

```bash
python scripts/run_full_analysis.py --data PATH_TO_DATA.xlsx --grid-profile compact --debug
```

Do not use `--debug` or the compact grid to generate manuscript statistics.

## Figure scripts

Available figure-analysis scripts save **figure files only**. They do not export per-sample CSV/Excel tables.

```bash
python analysis/fig05_pca_tsne.py --data PATH_TO_DATA.xlsx
python analysis/fig06_ablation.py --data PATH_TO_DATA.xlsx
python analysis/fig09_10_shap_importance.py --data PATH_TO_DATA.xlsx
python analysis/fig11_12_shap_dependence.py --data PATH_TO_DATA.xlsx
```

See `analysis/README.md` and `docs/CODE_STATUS_CHECKLIST.md` for figures whose original source code is unavailable or manually prepared.

## Data separation

All explicit independent hold-out splits use **70% development / 30% independent test**. Five-fold CV remains five-fold CV; its internal fold proportions are part of cross-validation and are not a separate fixed train/test split.

## Data availability

The original experimental dataset is not deposited in this repository because it remains part of an ongoing academic research program and will support additional analyses beyond the scope of the present study. The public repository instead provides a synthetic dataset with the same input schema for workflow testing. This repository does not claim that access is restricted by confidentiality, ownership, contractual terms, or lack of permission. Suggested manuscript wording is provided in `docs/DATA_AND_CODE_AVAILABILITY_TEXT.md`.

## License

The included MIT license is a draft for repository preparation. All authors/rightsholders should confirm the final license before public release.
