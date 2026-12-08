# Q-Mix-CV reproducibility repository

This repository accompanies the manuscript on interpretable prediction of shear-strength
parameters of coarse-grained soils using **KNN-constrained local Mixup** and
leakage-controlled cross-validation.

The workflow predicts cohesion (`c`, kPa) and internal friction angle (`phi`, degree)
from 14 input variables (water content, dry density, specific gravity, six
particle-size fractions below 5 mm, the total coarse content `P5`, and four coarse
fractions above 5 mm).

## Design principles

* A **70/30 development / hold-out split** is created before any data-dependent step.
* Every learned transformation is fitted **inside the training fold only**.
* The particle-size fractions are never clipped; only `w`, `rho` and `Gs` are.
* `P5` is always recomputed as the sum of the four coarse fractions, so the
  compositional closure (ten fractions summing to 100%) is preserved.

## Repository layout

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── environment.yml
├── src/
│   └── qmixcv_pipeline.py          core pipeline
├── scripts/
│   ├── run_main.py                 main entry point
│   └── validate_installation.py    smoke test
├── analysis/
│   └── sensitivity/
│       ├── grouped_cv.py
│       ├── augmentation_sensitivity.py
│       └── cnn_order_and_intervals.py
├── data/
│   ├── example_synthetic_184.csv
│   ├── example_synthetic_184.xlsx
│   └── data_dictionary.csv
└── docs/
    ├── USER_GUIDE.md
    └── DATA_AND_CODE_AVAILABILITY_TEXT.md
```

## Installation

Python 3.9 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`tensorflow` is optional and is only needed for the 1D-CNN benchmark.

## Quick check

```bash
python scripts/validate_installation.py
```

This loads the bundled example dataset, performs one 70/30 split and reports a
single KNN hold-out. It does **not** reproduce the manuscript numbers; it only
verifies that the environment and the data schema are correct.

## Full analysis

```bash
python scripts/run_main.py --data data/example_synthetic_184.csv --task main --repeats 20
```

Available tasks:

| `--task` | Content |
|---|---|
| `main` | repeated 70/30 hold-outs for KNN / RF / GBR |
| `ablation` | eight processing groups |
| `input` | 9 / 13 / 14 / ILR input representations |
| `grouped` | source-grouped cross-validation |
| `all` | all of the above |

All metrics are printed to the console. **Nothing is written to disk.**

## Data

`data/example_synthetic_184.csv` is a **fully synthetic** dataset with 184 records
and 46 anonymised sources. It mirrors the schema of the study tables column by
column (14 inputs, two targets and the same metadata categories) and satisfies the
same physical constraints, but it is **not** the study dataset and it **cannot**
reproduce the numerical results reported in the manuscript.

Columns (22): `sample_id`, `w`, `rho`, `Gs`, `g5_2`, `g2_05`, `g05_025`,
`g025_0075`, `g0075_0005`, `g_0005`, `P5`, `g200`, `g200_60`, `g60_20`, `g20_5`,
`c`, `phi`, `record_no`, `source_file`, `depth`, `soil_class`, `specimen_key`.
The XLSX version additionally contains a `Source_statistics` sheet
(`source_file`, `n_records`).

Constraints satisfied by the example dataset:

* the ten particle-size fractions are non-negative and sum to 100%;
* `P5` equals the sum of the four coarse fractions;
* the >200 mm and 200-60 mm fractions are sparse (mostly zero);
* the three-phase conversion satisfies `Sr <= 100%`;
* seven soil-class codes and 46 source identifiers are present.

## Custom data

Any CSV/XLSX with the columns listed in `data/data_dictionary.csv` can be used:

```bash
python scripts/run_main.py --data path/to/your_data.csv --task main
```

The split is a dynamic 70/30 ratio, so datasets of other sizes run without code
changes. Candidate `k` values larger than the current training fold are filtered out
automatically.

## License

MIT. See `LICENSE`.
