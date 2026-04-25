# Maternal Health Risk: A Trustworthy ML Audit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam422002/maternal-health-trustworthy-ml/blob/main/notebooks/Maternal_Health_Risk_Pipeline.ipynb)

> **The UCI Maternal Health Risk benchmark contains 598 duplicate rows out of 1014 (59% of the data). Random train/test splits therefore place near-identical training and test rows together, inflating every published accuracy by approximately 12 percentage points.**

This repository contains the full audit code, figures, and manuscript for a leakage-corrected re-evaluation of the UCI Maternal Health Risk dataset (id 863). After deduplication and a leakage-free pipeline, true performance on this benchmark is approximately **73–74%**, not the **95–97%** reported in the literature.

The full preprint is in [`docs/manuscript_preprint.pdf`](docs/manuscript_preprint.pdf).

---

## TL;DR — what this audit found

| Finding | What it means |
|---|---|
| **L1 — Pipeline leakage is dataset-dependent** | Pre-split SMOTE does *not* inflate accuracy here (mean change −1.7 pp), opposite to the pattern on Cardiotocography. |
| **L2 — Duplicate-row leakage is the real story** | 598 of 1014 rows (59%) share feature tuples. Deduplication drops accuracy by 10.9–13.6 pp across five classifiers (mean 12.0 pp). |
| **L3 — Label noise** | 36 ambiguous feature tuples map to multiple labels — a hard ceiling on achievable accuracy. |
| **Calibration ≠ discrimination** | ExtraTrees wins macro-F1 (0.848) but Random Forest (raw) wins ECE (0.0169). |
| **Cost-sensitive thresholding recovers Mid-Risk** | Sweeping the Mid-Risk threshold to t\* = 0.350 lifts Mid-Risk recall from 0.806 to 0.866 at fixed High-Risk recall (0.964), without retraining. |
| **SHAP aligns with WHO risk factors** | Top-3 features (BS, SystolicBP, Age) ↔ gestational diabetes, hypertensive disorders, advanced maternal age. |

---

## The headline finding

![Duplicate-row inflation across five classifiers](figures/fig_duplicate_inflation.png)

```
                Original P-CLEAN     Deduplicated P-CLEAN     Inflation
LGBM            0.8473               0.7381                   +10.92 pp
XGBoost         0.8522               0.7381                   +11.41 pp
Random Forest   0.8473               0.7381                   +10.92 pp
CatBoost        0.8473               0.7143                   +13.30 pp
MLP             0.7783               0.6429                   +13.55 pp
─────────────────────────────────────────────────────────────────────
Mean            0.8345               0.7143                   +12.02 pp
```

A leak-resistant grouped-split sanity check (which preserves the full 1014-row training set but partitions duplicates into the same fold) lands within ~1.5 pp of the deduplicated number, ruling out training-set-size effects as the cause of the drop.

---

## Pipeline-leakage audit (P-LEAK vs P-SCALE vs P-CLEAN)

![Pipeline-leakage audit](figures/fig_leakage_audit.png)

Pre-split SMOTE (P-LEAK) does **not** inflate accuracy on this dataset — mean change is **−1.7 pp** across five classifiers. Mid-Risk recall is similarly stable. This is the opposite pattern from CTG and motivates the deeper question: where is the inflation in published 95–97% results coming from? (Answer: duplicate rows.)

---

## Statistical equivalence of imbalance strategies

![Mean ranks of NONE / SMOTE / CW per classifier](figures/fig_strategy_comparison.png)

Across 30 stratified seeds × 13 classifiers × 3 strategies (1170 fits), the Friedman test fails to reject equality of macro-F1 across strategies (χ² = 0.817, p = 0.665). All Nemenyi pairwise p-values exceed 0.68. **The SMOTE-vs-class-weighting choice is empirically ungrounded on this benchmark.**

---

## Calibration is not the same as discrimination

![Reliability diagrams for ExtraTrees](figures/fig_calibration.png)

ExtraTrees wins macro-F1 but is over-confident on Low Risk and under-confident on Mid Risk near the decision boundary. **Random Forest with raw outputs achieves the lowest ECE (0.0169)** and is preferable for clinical deployment.

---

## Cost-sensitive threshold recovers Mid-Risk recall

![Threshold sweep](figures/fig_threshold_sweep.png)

A 10:3:1 cost ratio (missed-High : missed-Mid : over-flagged-Low) yields a cost-optimal threshold of **t\* = 0.350**, lifting Mid-Risk recall from **0.806 → 0.866** without retraining and without sacrificing High-Risk recall (preserved at 0.964).

---

## SHAP alignment with WHO maternal mortality risk factors

![SHAP feature importance for High-Risk class](figures/fig_shap_high_risk.png)

| Rank | Feature | Mean \|SHAP\| | WHO/FIGO risk factor |
|---|---|---|---|
| 1 | BS (blood sugar) | 2.977 | Gestational diabetes |
| 2 | SystolicBP | 1.492 | Hypertensive disorders |
| 3 | Age | 1.124 | Advanced maternal age |
| 4 | BodyTemp | 1.023 | — |
| 5 | HeartRate | 0.961 | — |
| 6 | DiastolicBP | 0.709 | — |

Under proper evaluation, the model learns the same risk factors that human clinical experts use.

---

## Class distribution

![Class distribution and feature distributions](figures/fig_eda_distributions.png)

The benchmark is only mildly imbalanced (40.0 / 33.1 / 26.8% for Low / Mid / High Risk) — which is *why* SMOTE-style pipeline leakage doesn't manifest here, even though it would on a more imbalanced dataset like CTG.

---

## Repository layout

```
.
├── notebooks/
│   └── Maternal_Health_Risk_Pipeline.ipynb   # Main audit notebook (43 cells)
├── docs/
│   └── manuscript_preprint.pdf               # Full paper (Springer SN format)
├── figures/                                   # 7 PNGs from the canonical run
│   ├── fig_eda_distributions.png
│   ├── fig_leakage_audit.png
│   ├── fig_duplicate_inflation.png
│   ├── fig_strategy_comparison.png
│   ├── fig_calibration.png
│   ├── fig_threshold_sweep.png
│   └── fig_shap_high_risk.png
├── requirements.txt
├── LICENSE                  # MIT
├── CITATION.cff
└── README.md
```

---

## Quick start

### Option A — Run on Google Colab (no local setup)

Click the **Open in Colab** badge above. The first cell installs all dependencies; the full pipeline runs in roughly 15–20 minutes on a free Colab CPU runtime.

### Option B — Run locally

```bash
git clone https://github.com/Sam422002/maternal-health-trustworthy-ml.git
cd maternal-health-trustworthy-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/Maternal_Health_Risk_Pipeline.ipynb
```

The notebook fetches the UCI dataset directly via `ucimlrepo` — no manual download is required. All results at `seed=42` are deterministic; statistical tests average over 30 seeds.

---

## What the notebook produces (at runtime)

The notebook writes everything into an `outputs/` folder (created at runtime, gitignored).

**CSV tables:** `duplicate_diagnostic.csv`, `leakage_audit.csv`, `inflation_summary.csv`, `dedup_audit.csv`, `true_duplicate_inflation.csv`, `benchmark_30seeds.csv`, `mean_ranks_by_model.csv`, `nemenyi_pvalues.csv`, `calibration_results.csv`, `threshold_sweep.csv`, `shap_importances.csv`, `maternal_health_risk_clean.csv` (the deduplicated 416-row dataset).

**PNG figures:** the same 7 figures shown above.

---

## A deduplication-aware reporting protocol

Studies using small medical tabular benchmarks should:

1. **Report the duplicate-row diagnostic** (exact duplicates, feature-only duplicates, ambiguous tuples).
2. **Evaluate on the unique-feature-tuple subset** *in addition to* the original dataset.
3. **Report ECE and Brier alongside macro-F1** for the top models.
4. **Justify the decision threshold** with reference to clinical cost asymmetry rather than defaulting to argmax.

---

## Companion paper

This work pairs with a prior audit of the UCI Cardiotocography (CTG) benchmark, where the leakage pattern is the opposite — pipeline leakage (L1) inflates accuracy by 4.69–6.27 pp on CTG, while having no effect here. Together the two audits motivate a three-level taxonomy of leakage in small medical tabular benchmarks (L1: pipeline, L2: dataset-intrinsic, L3: label noise).

---

## Citation

```bibtex
@misc{roy2026maternal,
  author = {Roy, Soumyadeep},
  title  = {The Hidden Leakage in {UCI} Medical Benchmarks: A Duplicate-Row Audit
            of Maternal Health Risk Classification with Calibration and
            Cost-Sensitive Threshold Recovery},
  year   = {2026},
  note   = {Manuscript under review at SN Computer Science},
  howpublished = {\url{https://github.com/Sam422002/maternal-health-trustworthy-ml}}
}
```

A `CITATION.cff` file is also included for GitHub's "Cite this repository" widget.

---

## Author

**Soumyadeep Roy**
Post Graduate Department of Data Science
St. Xavier's College (Autonomous), Kolkata
ORCID: [0009-0005-7650-5624](https://orcid.org/0009-0005-7650-5624)
Email: roysam422002@gmail.com

---

## License

MIT — see [LICENSE](LICENSE).

The UCI Maternal Health Risk dataset is publicly available at the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) and is redistributed here under its original terms.
