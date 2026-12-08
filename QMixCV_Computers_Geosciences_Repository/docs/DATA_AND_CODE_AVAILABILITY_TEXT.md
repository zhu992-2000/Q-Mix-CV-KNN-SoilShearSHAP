# Data and code availability - suggested wording

Following the reviewers' comments, the wording below distinguishes **workflow
reproducibility** from **numerical reproducibility**. Adapt the highlighted parts to
the final situation.

## Variant A - only the synthetic example dataset is public

> **Code availability.** The complete implementation of Q-Mix-CV, including the
> leakage-controlled preprocessing, the KNN-constrained local Mixup, the eight-group
> ablation, the repeated hold-out protocol, the input-representation comparison and
> the source-grouped evaluation, is available at `[repository URL]`.
>
> **Data availability.** The direct-shear records used in this study were compiled
> from third-party geotechnical investigation reports and are subject to
> **third-party engineering confidentiality and data-sharing restrictions**; the full
> database therefore cannot be redistributed. The repository provides a **fully
> synthetic** dataset with the same schema (14 inputs, `c` and `phi`) and the same
> physical constraints (fractions summing to 100%, `P5` equal to the sum of the four
> coarse fractions, `Sr <= 100%`), so that the complete pipeline can be executed
> end-to-end.
>
> In this paper, "open/reproducible" refers to **workflow reproducibility**: the code,
> the processing order, the augmentation and cross-validation protocols and the
> evaluation metrics are public, whereas the numerical values in Tables 3-4 cannot be
> regenerated without the restricted dataset.

## Variant B - an anonymised subset of the real data is public

> **Data availability.** The complete database cannot be redistributed because the
> underlying reports are subject to third-party engineering confidentiality and
> data-sharing restrictions. To allow verification of the workflow, we provide an
> **anonymised representative subset** of the database (`N` records from `M` anonymised
> sources, `Source_01`-`Source_MM`), in which all project names, locations and report
> identifiers have been removed. The subset preserves the real ranges of the input
> variables, the common zero values of the coarse fractions, the compositional closure
> and the observed magnitudes of `c` and `phi`. It is intended to demonstrate that the
> Q-Mix-CV workflow runs end-to-end on real coarse-grained soil data; it is **not**
> intended to reproduce the numerical performance metrics reported for the full
> dataset in Tables 3-4.

## Wording to avoid

* Do **not** translate "confidential" as "classified" or "state secret": a genuinely
  classified dataset could not be released at all, and a partially released one would
  look inconsistent.
* Do **not** describe a released subset as "part of the training and test sets": this
  invites the suspicion of cherry-picking and guarantees that the released subset
  cannot reproduce the reported metrics.
* State explicitly that the synthetic/example dataset **cannot** reproduce the
  manuscript numbers, so that a reader does not treat a mismatch as an error.
