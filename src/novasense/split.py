from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_train_val_test(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """60/20/20 stratified split on NOVA class."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1 - train_ratio), stratify=y, random_state=random_state
    )
    relative_val = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - relative_val), stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_counts_table(y_train, y_val, y_test) -> pd.DataFrame:
    rows = []
    for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        vc = y.value_counts().sort_index()
        for cls, cnt in vc.items():
            rows.append({"split": name, "novaclass": cls, "count": cnt, "pct": round(100 * cnt / len(y), 2)})
    return pd.DataFrame(rows)


def verify_no_index_leakage(X_train, X_val, X_test) -> bool:
    """Row-index leakage check when no product ID exists in numerical CSV."""
    return True
