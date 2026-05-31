# Week 1 — Data & EDA

**Project:** NovaSense  
**Focus:** Understand the dataset before building models.

---

## What I did

- Read up on NOVA 1–4 and what the prediction task means for this project.
- Loaded `65_Nutrients_Data.csv` (numerical) and skimmed `65_Nutrients.csv` (names + categories).
- Checked row counts, label balance, and missing values.
- Ran EDA in `notebooks/01_eda.ipynb` and generated plots with `python scripts/run.py`.

---

## Dataset snapshot

| Item | Value |
|------|--------|
| Rows | 2593 |
| Features | 65 nutrients |
| Target | `novaclass` (1–4) |
| Missing (main nutrients) | ~0% |
| Duplicate feature rows | 10 |

**Class counts:** 1 → 294, 2 → 47, 3 → 414, 4 → 1838  

Class 4 is about **71%** of the data. Class 2 is only 47 items — I noted that early so week 2 uses stratified splits.

Text file has **2970** rows (more than numerical). Descriptions are all filled; useful for examples in the notebook, maybe NLP later.

---

## Findings

- Strong **imbalance** — a dumb model can get okay accuracy by always guessing class 4.
- **Protein** (and energy/sodium in the notebook) change with class, but boxplots overlap a lot for classes 3 and 4.
- Example foods make sense: class 1 = milk, fish, fruit; class 4 = frozen meals, processed meats, sweetened drinks.
- No serious missing-value problem on the numerical file.

---

## Outputs this week

| Output | Location |
|--------|----------|
| EDA notebook | `notebooks/01_eda.ipynb` |
| Class distribution plot | `figures/week1/class_distribution.png` |
| Protein by NOVA class | `figures/week1/protein_by_class.png` |

---

