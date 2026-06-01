# NovaSense

NOVA 1–4 classification from nutrient profiles.  
**Student:** Vansh Dokania

**Status:** Weeks **1–3** complete (EDA → baselines + RF → ensemble comparison + test evaluation).

Models compared in week 3: Random Forest, gradient boosting, LightGBM, **XGBoost**, **CatBoost**.

## Quick start

```powershell
pip install -r requirements.txt
python scripts/run.py
```

Week 3 only (model comparison + test metrics):

```powershell
python scripts/train_week3.py
```

## What’s in the repo

| Week | What you get |
|------|----------------|
| 1 | EDA notebook, class/nutrient plots in `figures/week1/` |
| 2 | Stratified split, baselines, Random Forest on validation |
| 3 | RF, gradient boosting, LightGBM, XGBoost, CatBoost — leaderboard, champion + **one** test run |

**Docs:** `docs/PROJECT_REPORT.md` · **Week notes:** `reports/Week-1.md`, `Week-2.md`, `Week-3.md`

## Main outputs

- `models/champion_model.joblib` — best model after week 3 comparison
- `models/xgb_model.joblib`, `models/catboost_model.joblib` — saved boosters
- `reports/model_leaderboard.csv` — validation comparison
- `reports/final_test_metrics.md` — held-out test results
- `configs/default.yaml` — paths, seed, model settings

## Layout

```
configs/          settings
data/             raw + processed CSVs
src/novasense/    load, split, preprocess, train, evaluate, plots
scripts/          run.py (weeks 1–3), train_week3.py
notebooks/        01_eda.ipynb
models/           saved pipelines
reports/          metrics + week summaries
figures/          week1 / week2 / week3 plots
```

Week 4+ (SHAP, API, web UI) are planned but **not** in this repo yet.
