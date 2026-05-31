# NovaSense — Project Report (Weeks 1–2)

**Student:** Vansh Dokania  
**Project:** NovaSense — classifying foods into NOVA processing groups 1–4 using nutrient data  
**Status:** Weeks 1 and 2 complete

---

## 1. Introduction

NOVA groups foods by how much industrial processing they went through:

| Class | Meaning (short) |
|-------|------------------|
| 1 | Unprocessed or minimally processed |
| 2 | Processed culinary ingredients (oils, sugar, etc.) |
| 3 | Processed foods (few ingredients) |
| 4 | Ultra-processed (many additives, formulations) |

**Goal of NovaSense:** take a nutrient profile (amounts per 100 g) and predict which NOVA class (1–4) the food likely belongs to. This is a research project.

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

## 3. Methods (Week 2)

### 3.1 Split

- **Train / validation / test:** 60% / 20% / 20%
- **Stratified** on `novaclass` so each split keeps similar class ratios
- **Random seed:** 42 (in `configs/default.yaml`)

Approximate validation set size: 519 rows (same class proportions as full data).

### 3.2 Preprocessing

All steps are in a **sklearn Pipeline** fit **only on training data**:

1. Median imputation for any missing values (per column)
2. `StandardScaler` on all numeric features

Validation and test only get `transform`, not fit — avoids leakage.

### 3.3 Models trained

| Model | Purpose |
|-------|---------|
| Majority class | Baseline — always predict the most common class |
| Logistic regression | Simple linear baseline (`class_weight=balanced`) |
| Random Forest | Main model — 200 trees, `min_samples_leaf=2`, `class_weight=balanced` |

Saved artifacts:

- `models/rf_model.joblib` — preprocessing + RF (use this for prediction)
- `models/logistic.joblib` — baseline pipeline
- `reports/baseline_metrics.csv` — validation metrics
- `figures/week2/confusion_matrix.png` — RF on validation set

**SMOTE** was not used in this phase; imbalance handled with stratified split + balanced weights.

### 3.4 Metrics

- **MCC** (Matthews correlation): good when classes are imbalanced; 0 = random, 1 = perfect
- **F1 macro:** average F1 across classes (treats rare classes equally)
- **F1 weighted:** weighted by class support

---

## 4. Results (validation set)

From `reports/baseline_metrics.csv` (seed 42):

| Model | MCC | F1 (macro) | F1 (weighted) |
|-------|-----|------------|---------------|
| Majority | 0.00 | 0.21 | 0.59 |
| Logistic | 0.53 | 0.58 | 0.75 |
| **Random Forest** | **0.74** | **0.81** | **0.88** |

**Best model:** Random Forest.

The majority baseline shows why imbalance matters — high weighted F1 but useless MCC and macro F1. Logistic regression is much better than majority. RF improves further, especially on macro F1.

**Errors:** most confusion is between nearby processing levels (especially 3 vs 4). See `figures/week2/confusion_matrix.png`.

Test set (20%) is held for later evaluation once hyperparameter tuning for week 3 is done.

---

## 5. Project structure (what each part does)

```
NovaSense/
  configs/default.yaml     paths, seed, split, RF settings
  data/                    CSV datasets
  src/novasense/           Python package (load, split, train, plots)
  scripts/run.py           week1 plots + week2 train
  notebooks/01_eda.ipynb   exploration
  models/                  saved .joblib models
  reports/                 short summaries + baseline_metrics.csv
  figures/                 PNG outputs
  docs/PROJECT_REPORT.md   this file
```

---

## 6. How to reproduce

```powershell
cd "D:\NovaSense - Copy"
pip install -r requirements.txt
python scripts/run.py
```


---

## 7. Limitations

- Heavy class imbalance; class 2 has very few samples
- NOVA labels can be ambiguous; 3 vs 4 is inherently difficult
- Models trained on one dataset; may not generalize to other countries/brands


---

## 8. Next steps (planned)

| Week | Plan |
|------|------|
| 3 | Gradient Boosting + LightGBM, compare on same split, tune on validation |
| 4 | SHAP — which nutrients drive predictions |
| 5 | Simple API/UI — predict from custom nutrient input, browse foods |

---

## 9. Summary

Week 1: understood the data, imbalance, and basic EDA.  
Week 2: built a reproducible pipeline and showed that **Random Forest** clearly beats baselines on validation (MCC **0.74**, macro F1 **0.81**).  

