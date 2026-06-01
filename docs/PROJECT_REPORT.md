# NovaSense — Project Report (Weeks 1–3)

**Student:** Vansh Dokania  
**Project:** NovaSense — classifying foods into NOVA processing groups 1–4 using nutrient data  
**Status:** Weeks 1, 2, and 3 complete

---

## 1. Introduction

NOVA groups foods by how much industrial processing they went through:

| Class | Meaning (short) |
|-------|------------------|
| 1 | Unprocessed or minimally processed |
| 2 | Processed culinary ingredients (oils, sugar, etc.) |
| 3 | Processed foods (few ingredients) |
| 4 | Ultra-processed (many additives, formulations) |

**Goal of NovaSense:** take a nutrient profile (amounts per 100 g) and predict which NOVA class (1–4) the food likely belongs to. Tabular ML uses RF, gradient boosting, LightGBM, XGBoost, and CatBoost with F1 and MCC. SHAP and a web platform are planned for later weeks.

---

## 2. Data

### 2.1 Files used

| File | Role |
|------|------|
| `data/processed/Numerical/65_Nutrients_Data.csv` | Main ML table — 65 nutrient columns + `novaclass` |
| `data/processed/Textual/65_Nutrients.csv` | Food names, categories, same nutrients + metadata (EDA) |

Raw copies are under `data/raw/` and are not edited.

### 2.2 Size and labels

- **Numerical set:** 2593 rows, 65 features, target column `novaclass`
- **Class counts:**

| NOVA class | Count | Share (approx.) |
|------------|-------|-----------------|
| 1 | 294 | 11% |
| 2 | 47 | 2% |
| 3 | 414 | 16% |
| 4 | 1838 | 71% |

Class **4** dominates. Class **2** is very small (47 samples), so the model will struggle on that class unless we use stratified splitting and class weights.

### 2.3 Missing values and quality

For the numerical file, nutrient columns are effectively complete (0% missing on the main fields checked in week 1). There are **10 duplicate rows** on features (noted during schema check).

The textual file has **2970** rows (more than numerical). If I combine text + numbers later, I need to join on `Food code` carefully.

### 2.4 Exploratory analysis (Week 1)

- **Notebook:** `notebooks/01_eda.ipynb` — class counts, boxplots, sample descriptions per class
- **Script plots:** `figures/week1/class_distribution.png`, `figures/week1/protein_by_class.png`
- **Observation:** protein (and other nutrients) differ by class, but distributions overlap a lot between 3 and 4, which matches the idea that those classes are hard to separate.

---

## 3. Methods

### 3.1 Split

- **Train / validation / test:** 60% / 20% / 20%
- **Stratified** on `novaclass` so each split keeps similar class ratios
- **Random seed:** 42 (in `configs/default.yaml`)

Validation and test are each about **519** rows.

### 3.2 Preprocessing

All models use the same steps in a **sklearn Pipeline** fit **only on training data**:

1. Median imputation for any missing values (per column)
2. `StandardScaler` on all numeric features

Validation and test only get `transform`, not fit — avoids leakage.

### 3.3 Week 2 models (baselines)

| Model | Purpose |
|-------|---------|
| Majority class | Sanity baseline |
| Logistic regression | Linear baseline (`class_weight=balanced`) |
| Random Forest | First strong tree model — 200 trees, `class_weight=balanced` |

**SMOTE** was not used; imbalance handled with stratified split + balanced weights / class weights.

### 3.4 Week 3 models (proposal comparison)

All three use the **same split and preprocessing**:

| Model | Notes |
|-------|--------|
| Random Forest | Same hyperparameters as week 2 |
| HistGradientBoosting | sklearn; early stopping on 15% of train |
| LightGBM | Early stopping on **validation**; `class_weight=balanced` |
| XGBoost | Early stopping on validation; labels shifted to 0–3 for training |
| CatBoost | Early stopping on validation; `auto_class_weights=Balanced` |

**Selection policy:** pick champion by validation **MCC** (tie-break: macro F1). Documented in `reports/model_selection.md`.

**Test set:** evaluated **once** for the champion only (`reports/final_test_metrics.md`).

**Cross-validation:** 5-fold stratified on **train** for the top two validation models (stability check, not used to pick champion).

### 3.5 Metrics

- **MCC** — primary metric for model choice under imbalance
- **F1 macro** — treats all four classes equally
- **F1 weighted** — reflects overall accuracy-like behavior on the majority class

---

## 4. Results

### 4.1 Week 2 — baselines (validation)

From `reports/baseline_metrics.csv`:

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Majority | 0.00 | 0.21 | 0.59 |
| Logistic | 0.53 | 0.58 | 0.75 |
| Random Forest | 0.74 | 0.81 | 0.88 |

RF clearly beat the simple baselines. Confusion matrix: `figures/week2/confusion_matrix.png`.

### 4.2 Week 3 — ensemble comparison (validation)

From `reports/model_leaderboard.csv`:

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Random Forest | 0.74 | 0.81 | 0.88 |
| Gradient boosting | 0.76 | 0.81 | 0.89 |
| CatBoost | 0.78 | 0.81 | 0.90 |
| XGBoost | 0.78 | 0.81 | 0.90 |
| **LightGBM** | **0.80** | **0.83** | **0.91** |

**Champion (validation):** LightGBM (early stopping at iteration 116).

Charts: `figures/week3/leaderboard_mcc.png`, `leaderboard_f1_macro.png`.

### 4.3 Week 3 — test set (single run, champion only)

| Metric | Value |
|--------|-------|
| MCC | 0.79 |
| F1 (macro) | 0.78 |
| F1 (weighted) | 0.90 |

Confusion matrix: `figures/week3/confusion_matrix_test.png`.

Class 2 remains weak (few samples). Most remaining errors are between classes 3 and 4.

### 4.4 Cross-validation (train only)

| Model | MCC (mean ± std) |
|-------|------------------|
| LightGBM | 0.74 ± 0.02 |
| XGBoost | 0.74 ± 0.03 |

See `reports/cv_summary.md`. CV scores are close; validation still favored LightGBM.

---

## 5. Project structure

```
NovaSense/
  configs/default.yaml       paths, seed, split, model hyperparameters
  data/                      raw + processed CSVs
  src/novasense/             load, split, preprocess, train, evaluate, plots
  scripts/run.py             weeks 1–3
  scripts/train_week3.py     week 3 only
  notebooks/01_eda.ipynb
  models/                    rf, gbm, lgbm, xgb, catboost, champion, logistic
  reports/                   week notes, leaderboard, test metrics
  figures/week1|week2|week3/
  docs/PROJECT_REPORT.md
```

---

## 6. How to reproduce

```powershell
pip install -r requirements.txt
python scripts/run.py
```

Week 3 only: `python scripts/train_week3.py`

---

## 7. Limitations

- Heavy class imbalance; class 2 has very few samples
- NOVA labels can be ambiguous; 3 vs 4 is inherently difficult
- Hyperparameters were a modest budget (not a large random search)
- Models trained on one dataset; may not generalize to other countries/brands
- NLP, SHAP, and the web platform are **not** implemented yet

---

## 8. Next steps (planned)

| Week | Plan |
|------|------|
| 4 | SHAP explainability; similarity (k-NN); REST API skeleton |
| 5 | Web UI — browse, predict, filter, search; optional NLP ablation |

---

## 9. Summary

- **Week 1:** Data audit, EDA, imbalance documented.  
- **Week 2:** Reproducible pipeline; RF beats majority and logistic on validation (MCC **0.74**).  
- **Week 3:** Compared five tree/boosting models; **LightGBM** is champion on validation (MCC **0.80**) and test (MCC **0.79**, macro F1 **0.78**). XGBoost and CatBoost added alongside RF, sklearn GB, and LightGBM.
