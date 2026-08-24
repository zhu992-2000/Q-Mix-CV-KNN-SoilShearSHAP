# Code availability status for the manuscript

## Available in this repository

- **Main Q-Mix-CV workflow** — `src/qmixcv_pipeline.py`
  - 70% development / 30% independent test
  - fold-local median imputation and 1%-99% clipping
  - KNN-constrained local Mixup
  - target-specific preprocessing
  - RF, GBR, KNN and 1D-CNN
  - 10-repeat 5-fold outer CV with inner-CV tuning
  - independent-test evaluation
  - repeated-CV statistics calculated in memory
  - no numerical result tables or sample-level predictions written by the public main script
- **Fig. 5 PCA/t-SNE** — `analysis/fig05_pca_tsne.py`
- **Fig. 6 ablation** — `analysis/fig06_ablation.py`
- **Figs. 9-10 SHAP importance/summary** — `analysis/fig09_10_shap_importance.py`
- **Figs. 11-12 SHAP dependence** — `analysis/fig11_12_shap_dependence.py`

## Not included because source scripts are unavailable or the figure is manual

- **Fig. 1** — geographical/study-area figure if manually prepared.
- **Fig. 2** — workflow/framework schematic if manually drawn.
- **Fig. 3** — original plotting script not supplied.
- **Fig. 4** — original plotting script not supplied.
- **Fig. 7 / Table 3 presentation layer** — exact publication plotting/table-formatting script not supplied; the underlying model evaluation is implemented in the main workflow.
- **Fig. 8** — original neighbourhood-sensitivity plotting script not supplied.

No guessed replacement script is presented as the original source code.

## Split consistency

All explicit independent hold-out splits are 70% development / 30% test. The five-fold CV structure is retained because it is part of the reported cross-validation design, not a separate fixed hold-out split.
