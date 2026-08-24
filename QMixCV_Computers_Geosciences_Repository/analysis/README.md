# Analysis scripts

The scripts in this directory reproduce the available computational figure analyses.

- `fig05_pca_tsne.py` — Fig. 5 PCA/t-SNE diagnostic. A 70% development / 30% independent hold-out split is created before preprocessing; only the development subset is cleaned, locally augmented and visualized.
- `fig06_ablation.py` — Fig. 6 ablation analysis on the 70% development set only; the independent 30% hold-out is excluded.
- `shap_common.py` — common leakage-controlled KNN/SHAP utilities.
- `fig09_10_shap_importance.py` — SHAP global importance and summary plots.
- `fig11_12_shap_dependence.py` — SHAP dependence plots.

The main model-development and repeated nested cross-validation workflow is in `src/qmixcv_pipeline.py`.

## Public output policy

These scripts keep numerical arrays in memory and save **figure files only**. They do not export feature matrices, SHAP matrices, hold-out predictions, split identifiers or CSV/Excel result tables.

## Data separation

All explicit independent hold-out splits use 70% development / 30% independent test. Five-fold cross-validation remains five-fold cross-validation and is not an alternative fixed hold-out split.

## Figures without source scripts

Some manuscript figures were manually assembled or their original plotting scripts are unavailable. They are not reconstructed from guessed code.
