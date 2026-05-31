# Cross-validation summary (5-fold stratified, train set only)

CV scores are for stability checks; champion selection still uses the held-out validation split.

| Model | MCC (mean ± std) | F1 macro (mean ± std) | F1 weighted (mean ± std) |
|-------|------------------|------------------------|---------------------------|
| lightgbm | 0.743 ± 0.022 | 0.752 ± 0.020 | 0.881 ± 0.009 |
| gradient_boosting | 0.751 ± 0.020 | 0.760 ± 0.025 | 0.885 ± 0.008 |

Source: `reports/cv_summary.csv`