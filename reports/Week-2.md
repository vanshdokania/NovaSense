# Week 2 — Preprocessing & models

**Project:** NovaSense  
**Focus:** Reproducible pipeline + first real models.

---

## What I did

- Split data **60 / 20 / 20** (train / validation / test), **stratified** on `novaclass`, seed **42**.
- Built sklearn **Pipeline**: median imputation → StandardScaler (fit on **train only**).
- Trained three models on train, evaluated on **validation**:
  - majority class (sanity check)
  - logistic regression (`class_weight=balanced`)
  - random forest (200 trees, `class_weight=balanced`)
- Saved best model and confusion matrix plot.

Run again: `python scripts/run.py`

---

## Preprocessing choices

| Step | Choice |
|------|--------|
| Imputation | Median per feature |
| Scaling | StandardScaler |
| Leakage | Pipeline fit on train; val/test only transformed |
| SMOTE | Not used (stratified split + balanced RF instead) |

Config: `configs/default.yaml`

---

## Validation results

From `reports/baseline_metrics.csv`:

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Majority | 0.00 | 0.21 | 0.59 |
| Logistic | 0.53 | 0.58 | 0.75 |
| **Random forest** | **0.74** | **0.81** | **0.88** |

Random forest is clearly best. Majority baseline shows the imbalance problem (decent weighted F1 but MCC = 0). Logistic is a big step up; RF adds more, especially macro F1.

**Typical mistakes:** confusion between classes **3 and 4** (see heatmap).

---

## Outputs this week

| Output | Location |
|--------|----------|
| Metrics table | `reports/baseline_metrics.csv` |
| RF model (pipeline) | `models/rf_model.joblib` |
| Logistic baseline | `models/logistic.joblib` |
| Confusion matrix | `figures/week2/confusion_matrix.png` |

Test set (20%) is saved in the split but not used for final numbers yet — keeping it for week 3 after tuning.

