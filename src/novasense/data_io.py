from pathlib import Path
from typing import Tuple

import pandas as pd

from novasense.config import ROOT, load_config


def load_numerical(path: Path | str | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Load numeric nutrient matrix; return features X and target y."""
    cfg = load_config() 
    csv_path = Path(path) if path else ROOT / cfg["data"]["numerical_path"]
    df = pd.read_csv(csv_path)
    target_col = cfg["data"]["target_column"]
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {csv_path}")
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    return X, y


def load_textual(path: Path | str | None = None) -> pd.DataFrame:
    """Load textual/metadata nutrient table."""
    cfg = load_config()
    csv_path = Path(path) if path else ROOT / cfg["data"]["textual_path"]
    return pd.read_csv(csv_path)


def schema_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    """Counts and distributions for Week 1 reporting."""
    missing = X.isna().mean().sort_values(ascending=False)
    return {
        "n_rows": len(X),
        "n_features": X.shape[1],
        "feature_names": list(X.columns),
        "dtypes": X.dtypes.astype(str).to_dict(),
        "label_counts": y.value_counts().sort_index().to_dict(),
        "missing_pct_top10": (missing.head(10) * 100).round(2).to_dict(),
        "duplicate_rows": int(X.duplicated().sum()),
    }


def text_coverage(df: pd.DataFrame) -> dict:
    desc_col = "Main_food_description"
    if desc_col not in df.columns:
        return {"has_text_column": False}
    nonempty = df[desc_col].notna() & (df[desc_col].astype(str).str.strip() != "")
    return {
        "has_text_column": True,
        "n_rows": len(df),
        "nonempty_descriptions": int(nonempty.sum()),
        "pct_nonempty": round(100 * nonempty.mean(), 2),
    }
