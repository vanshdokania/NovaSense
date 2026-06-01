# Week 3 — Model comparison (RF, GB, LightGBM, XGBoost, CatBoost)

**Project:** NovaSense  
**Focus:** Compare tree ensembles on the same split; pick a champion on validation; one test evaluation.

---

## What I did

- Trained **five** models on the same 60/20/20 split (seed 42):
  - Random Forest, HistGradientBoosting (sklearn pipeline)
  - LightGBM, XGBoost, CatBoost (early stopping on validation)
- XGBoost uses 0-based labels internally; predictions are mapped back to NOVA 1–4.
- Built validation **leaderboard** (`reports/model_leaderboard.csv`) using MCC and macro F1.
- Ran **5-fold stratified CV** on train for the top two validation models (LightGBM and XGBoost).
- Selected **LightGBM** as champion on validation MCC, then evaluated it **once** on the test set.

Re-run week 3 only:

```powershell
python scripts/train_week3.py
```

---

## Validation leaderboard

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Random forest | 0.74 | 0.81 | 0.88 |
| Gradient boosting | 0.76 | 0.81 | 0.89 |
| CatBoost | 0.78 | 0.81 | 0.90 |
| XGBoost | 0.78 | 0.81 | 0.90 |
| **LightGBM** | **0.80** | **0.83** | **0.91** |

LightGBM is still best on validation. XGBoost and CatBoost sit between sklearn GB and LightGBM.

---

## Test set (champion = LightGBM, single run)

| Metric | Value |
|--------|-------|
| MCC | 0.79 |
| F1 (macro) | 0.78 |
| F1 (weighted) | 0.90 |

Details: `reports/final_test_metrics.md`

---

## Cross-validation (train only)

| Model | MCC (mean ± std) |
|-------|------------------|
| LightGBM | 0.74 ± 0.02 |
| XGBoost | 0.74 ± 0.03 |

See `reports/cv_summary.md`.

---

## Outputs

| Output | Location |
|--------|----------|
| Leaderboard | `reports/model_leaderboard.csv` |
| Champion model | `models/champion_model.joblib` |
| All models | `rf_model.joblib`, `gbm_model.joblib`, `lgbm_model.joblib`, `xgb_model.joblib`, `catboost_model.joblib` |
| Figures | `figures/week3/leaderboard_*.png`, `confusion_matrix_test.png` |

---

## Next (Week 4)

SHAP explainability, similarity retrieval, REST API skeleton — not started yet.
