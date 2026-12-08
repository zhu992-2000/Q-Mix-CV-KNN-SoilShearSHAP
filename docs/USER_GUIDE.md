# User guide

## 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Tested with Python 3.9-3.11 and the versions pinned in `requirements.txt`.
`tensorflow` is optional; without it the 1D-CNN benchmark is skipped and the
remaining models run normally.

## 2. Data schema

A single table with one row per specimen. Required columns:

| group | columns |
|---|---|
| physical state | `w`, `rho`, `Gs` |
| fine fractions (<= 5 mm) | `g5_2`, `g2_05`, `g05_025`, `g025_0075`, `g0075_0005`, `g_0005` |
| coarse total | `P5` (recomputed from the four coarse columns) |
| coarse fractions (> 5 mm) | `g200`, `g200_60`, `g60_20`, `g20_5` |
| targets | `c` (kPa), `phi` (degree) |
| metadata (optional) | `sample_id`, `record_no`, `source_file`, `depth`, `soil_class`, `specimen_key` |
| grouping (optional) | `source_id`, or `source_file` (used to derive `source_id`) |

See `data/data_dictionary.csv`.

The ten particle-size fractions must sum to 100% and `P5` must equal the sum of the
four coarse fractions. The pipeline recomputes `P5` internally, so a small rounding
difference in the input column is tolerated.

## 3. Running the pipeline

```bash
python scripts/run_main.py --data data/example_synthetic_184.csv --task main
```

Useful options:

| option | meaning |
|---|---|
| `--task main\|ablation\|input\|grouped\|all` | which experiment to run |
| `--repeats N` | number of repeated 70/30 hold-outs (default 20) |
| `--models KNN,RF,GBR,1D-CNN` | subset of models |

## 4. What each experiment does

**main** — for each repeat, a 70/30 split is drawn, the geometry (clipping bounds,
scaler, class weights, Ridge direction) is fitted on the training fold only, local
Mixup is applied inside the training fold, and the model is evaluated on the held-out
30%.

**ablation** — eight processing groups: `NoAug`, `Global`, `RandomPool`, `Local`,
`NoClip`, `NoRidge`, `NoSqrt`, `Full`. Only one component changes at a time, so the
comparison isolates the processing choice rather than hyperparameter retuning.

**input** — four input representations under one encoder: the nine-variable
configuration (physical state + fine fractions), the 13-variable configuration (plus
the four coarse fractions), the 14-variable configuration (plus `P5`), and an ILR
(isometric log-ratio) compositional representation.

**grouped** — `GroupKFold` on `source_id`. No source appears in both training and
test, so this is a cross-source estimate. If the dataset has fewer sources than folds,
the script falls back to `KFold` and prints a message.

## 5. Sensitivity scripts

```bash
python analysis/sensitivity/grouped_cv.py --data data/example_synthetic_184.csv
python analysis/sensitivity/augmentation_sensitivity.py --data data/example_synthetic_184.csv
python analysis/sensitivity/cnn_order_and_intervals.py --data data/example_synthetic_184.csv
```

## 6. Reproducibility notes

* Everything is deterministic given the seeds in the scripts.
* The geometry is always fitted inside the training fold; the held-out data never
  influence clipping bounds, scaling, class weights or the Ridge direction.
* No result table, sample identifier or per-sample prediction is written to disk.
