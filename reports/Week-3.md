# Week 3 — Gradient Boosting, LightGBM, model comparison

**Project:** NovaSense  
**Focus:** Compare tree ensembles on the same split; pick a champion on validation; one test evaluation.

---

## What I did

- Retrained **Random Forest**, **HistGradientBoosting** (sklearn), and **LightGBM** on the same 60/20/20 split (seed 42).
- LightGBM used **early stopping** on the validation set (stopped around iteration 116).
- Built a validation **leaderboard** (`reports/model_leaderboard.csv`) using MCC and macro F1.
- Ran **5-fold stratified CV** on the train set for the top two models (LightGBM and gradient boosting).
- Selected **LightGBM** as champion on validation MCC, then evaluated it **once** on the held-out test set.

Re-run week 3 only:

```powershell
python scripts/train_week3.py
```

Full pipeline (weeks 1–3):

```powershell
python scripts/run.py
```

---

## Validation leaderboard

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Random forest | 0.74 | 0.81 | 0.88 |
| Gradient boosting | 0.76 | 0.81 | 0.89 |
| **LightGBM** | **0.80** | **0.83** | **0.91** |

LightGBM wins on validation. Gradient boosting is second; RF is still strong but a bit behind.

---

## Test set (champion = LightGBM, single run)

| Metric | Value |
|--------|-------|
| MCC | 0.79 |
| F1 (macro) | 0.78 |
| F1 (weighted) | 0.90 |

Class **2** is still the hardest (only 9 test samples). Classes **3** and **4** drive most of the remaining errors.

Details: `reports/final_test_metrics.md`

---

## Cross-validation (train only)

| Model | MCC (mean ± std) |
|-------|------------------|
| LightGBM | 0.74 ± 0.02 |
| Gradient boosting | 0.75 ± 0.02 |

CV is close — validation and test still favor LightGBM for this split. See `reports/cv_summary.md`.

---

## Outputs

| Output | Location |
|--------|----------|
| Leaderboard | `reports/model_leaderboard.csv` |
| Selection policy | `reports/model_selection.md` |
| Test metrics | `reports/final_test_metrics.md` |
| CV summary | `reports/cv_summary.md`, `reports/cv_summary.csv` |
| Training times | `reports/train_timings.csv` |
| Champion model | `models/champion_model.joblib` |
| All three models | `models/rf_model.joblib`, `gbm_model.joblib`, `lgbm_model.joblib` |
| Figures | `figures/week3/leaderboard_*.png`, `confusion_matrix_test.png` |

---

## Next (Week 4)

SHAP explainability, similarity retrieval, REST API skeleton — not started yet.
