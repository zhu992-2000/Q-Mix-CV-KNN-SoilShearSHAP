# GitHub upload guide

1. Create a new public repository, for example `QMixCV-coarse-grained-soil`.
2. Unzip the author transfer package locally.
3. Upload/commit the **individual files and folders**, not the ZIP itself.
4. Confirm `README.md`, `LICENSE`, `requirements.txt`, `data/example_synthetic.csv`, and `docs/USER_GUIDE.md` are visible.
5. Never commit restricted raw project data.
6. Add the exact manuscript figure/SHAP scripts before submission.
7. From a clean environment, run `python scripts/validate_installation.py`.
8. If the real dataset is shareable, verify the documented full-analysis command reproduces the final manuscript results.
9. Create a release (`v1.0.0`).
10. Archive the release in Zenodo or another DOI-bearing repository and add the DOI badge/link to the README.
11. Insert the public repository URL and archived DOI into the manuscript.
