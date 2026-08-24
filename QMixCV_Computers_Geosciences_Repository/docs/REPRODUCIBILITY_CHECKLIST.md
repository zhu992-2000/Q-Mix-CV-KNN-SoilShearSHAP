# Reproducibility checklist before journal submission

## Prepared in this repository

- [x] English README with installation and usage instructions
- [x] Complete dependency list (`requirements.txt`, `environment.yml`)
- [x] Core leakage-controlled Q-Mix-CV training/evaluation code
- [x] 70% development / 30% independent-test hold-out throughout explicit splits
- [x] 10-repeat 5-fold outer validation implementation with inner-CV tuning
- [x] Public main pipeline performs validation in memory without exporting numerical result tables
- [x] Synthetic test dataset
- [x] Input data dictionary
- [x] Fig. 5 PCA/t-SNE source script
- [x] Fig. 6 ablation source script
- [x] SHAP importance and dependence source scripts
- [x] User guide and data/code-availability wording
- [x] Draft open-source license and citation metadata

## Before public release/submission

- [ ] Confirm the code license with all rightsholders/institution
- [ ] Confirm the factual basis for the chosen Data Availability statement
- [ ] Verify that no real project dataset, sample-level prediction file, private path or private output has been committed
- [ ] Run the complete repository from a clean **Python 3.9 + TensorFlow 2.15** environment
- [ ] Confirm that the full-grid manuscript run completes on the target workstation
- [ ] Verify that regenerated figures/statistical summaries are consistent with the final manuscript
- [ ] Confirm that unavailable/manual figure source code is described accurately rather than reconstructed from guessed code
- [ ] Make the repository public when required by the target journal
- [ ] Create a tagged release and archive it to a DOI-bearing repository if desired/required

## Important

The transfer ZIP is only for convenience. For a public Git repository, commit the individual files and directories rather than only uploading one ZIP.
