"""Markdown reports written after week 3 training."""

from pathlib import Path

import pandas as pd


def write_test_report(
    reports_dir: Path,
    champion: str,
    metrics: dict,
    report_text: str,
    primary: str,
    best_iter: int | None,
) -> None:
    iter_note = ""
    if best_iter is not None:
        iter_note = f"\nEarly stopping for `{champion}` stopped at iteration **{best_iter}** (validation).\n"
    body = f"""# Final test evaluation (single run)

**Policy:** Champion chosen on **validation only** using **{primary.upper()}** (tie-break: macro F1).  
**Champion model:** `{champion}`  
**Test set:** 20% hold-out, stratified, seed 42 — evaluated **once** for the champion.
{iter_note}
## Test metrics

| Metric | Value |
|--------|-------|
| MCC | {metrics['mcc']:.4f} |
| F1 (macro) | {metrics['f1_macro']:.4f} |
| F1 (weighted) | {metrics['f1_weighted']:.4f} |

Figure: `figures/week3/confusion_matrix_test.png`

## Per-class report

```
{report_text.strip()}
```

## Notes

- Do not re-tune on test; if models change, treat a new test run as exploratory.
- Main errors are usually between NOVA 3 and 4 (similar nutrient profiles).
"""
    (reports_dir / "final_test_metrics.md").write_text(body, encoding="utf-8")


def write_cv_report(reports_dir: Path, cv_df: pd.DataFrame, n_folds: int) -> None:
    lines = [
        f"# Cross-validation summary ({n_folds}-fold stratified, train set only)",
        "",
        "CV scores are for stability checks; champion selection still uses the held-out validation split.",
        "",
        "| Model | MCC (mean ± std) | F1 macro (mean ± std) | F1 weighted (mean ± std) |",
        "|-------|------------------|------------------------|---------------------------|",
    ]
    for _, row in cv_df.iterrows():
        lines.append(
            f"| {row['model']} | {row['mcc_mean']:.3f} ± {row['mcc_std']:.3f} | "
            f"{row['f1_macro_mean']:.3f} ± {row['f1_macro_std']:.3f} | "
            f"{row['f1_weighted_mean']:.3f} ± {row['f1_weighted_std']:.3f} |"
        )
    lines += ["", "Source: `reports/cv_summary.csv`"]
    (reports_dir / "cv_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_selection_policy(reports_dir: Path, champion: str, primary: str) -> None:
    text = f"""# Model selection policy

1. **Split:** 60% train / 20% validation / 20% test, stratified on `novaclass`, seed 42.
2. **Preprocessing:** Median imputation + StandardScaler, fit on train only (same pipeline for all models).
3. **Candidates:** Random Forest, HistGradientBoosting (sklearn), LightGBM, XGBoost, CatBoost (boosters use early stopping on validation).
4. **Selection metric:** Validation **{primary}**; if tied, higher validation macro F1.
5. **Champion:** `{champion}` — saved as `models/champion_model.joblib`.
6. **Test set:** Used once after champion is fixed; results in `reports/final_test_metrics.md`.

Baselines from week 2 (majority, logistic) are not re-compared here; week 3 leaderboard is tree ensembles only.
"""
    (reports_dir / "model_selection.md").write_text(text, encoding="utf-8")
