# User guide

## 1. Purpose

The main pipeline implements the leakage-controlled Q-Mix-CV model-development and evaluation workflow. Preprocessing, local Mixup, target-specific processing and model tuning remain inside training data only.

## 2. Input

Accepted formats: `.csv`, `.xlsx`, `.xls`.

Required predictors and targets are listed in `data/data_dictionary.csv`. English public column names and the original Chinese aliases are accepted.

Rows with a missing value for the current target are excluded for that target. Missing predictor values are handled inside the relevant training fold by median imputation.

## 3. Main settings

- independent split: **70% development / 30% independent test**;
- random seed: 42;
- outer CV: **10 repeats × 5 folds**;
- inner tuning CV: 5 folds;
- quantile clipping: 1st–99th percentiles;
- local Mixup: 5 non-self neighbours;
- Beta parameter: alpha = 0.4;
- synthetic/original ratio: 3;
- candidate models: RF, GBR, KNN, 1D-CNN.

These values should match the final manuscript.

## 4. Run

```bash
python scripts/run_full_analysis.py --data /path/to/data.xlsx
```

## 5. Public output policy

The public pipeline retains the complete 10 × 5 validation algorithm, but does **not** write the following numerical data to disk:

- raw observations;
- train/test row identifiers;
- outer-fold prediction tables;
- OOF prediction tables;
- independent-test prediction tables;
- fold/repetition metric spreadsheets;
- hyperparameter-search spreadsheets.

These quantities are used in memory only when required to calculate the reported statistics. Aggregate summaries are printed to the console.

The available figure scripts save PNG/SVG figure files only.

## 6. Important reproducibility rule

The independent 30% test set must not be used to choose preprocessing settings, Mixup settings, model type, hyperparameters or SHAP-related model-selection decisions.

## 7. Data-release policy

The complete experimental dataset is not included in the public repository because it remains part of an ongoing academic research program and will support additional analyses beyond the scope of the present study. A synthetic dataset with the same input schema is supplied only for installation and workflow testing. No confidentiality, ownership, contractual, or permission-based restriction is asserted by this repository.

