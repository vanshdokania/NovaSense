# Model selection policy

1. **Split:** 60% train / 20% validation / 20% test, stratified on `novaclass`, seed 42.
2. **Preprocessing:** Median imputation + StandardScaler, fit on train only (same pipeline for all models).
3. **Candidates:** Random Forest, HistGradientBoosting (sklearn), LightGBM, XGBoost, CatBoost (boosters use early stopping on validation).
4. **Selection metric:** Validation **mcc**; if tied, higher validation macro F1.
5. **Champion:** `lightgbm` — saved as `models/champion_model.joblib`.
6. **Test set:** Used once after champion is fixed; results in `reports/final_test_metrics.md`.

Baselines from week 2 (majority, logistic) are not re-compared here; week 3 leaderboard is tree ensembles only.
