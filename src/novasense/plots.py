"""EDA plotting helpers for Week 1."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_class_distribution(y: pd.Series, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    order = sorted(y.unique())
    sns.countplot(x=y, order=order, hue=y, legend=False, ax=ax, palette="viridis")
    ax.set_title("NOVA class distribution")
    ax.set_xlabel("novaclass")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_nutrient_by_class(X: pd.DataFrame, y: pd.Series, nutrient: str, out_path: Path) -> None:
    df = pd.DataFrame({nutrient: X[nutrient], "novaclass": y})
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="novaclass", y=nutrient, ax=ax)
    ax.set_title(f"{nutrient} by NOVA class")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_leaderboard(leaderboard: pd.DataFrame, out_path: Path, metric: str = "mcc") -> None:
    """Bar chart of validation metrics for RF / GB / LightGBM."""
    val = leaderboard[leaderboard["split"] == "val"].copy()
    if val.empty:
        return
    val = val.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#4c72b0", "#55a868", "#c44e52"][: len(val)]
    ax.barh(val["model"], val[metric], color=colors)
    ax.set_xlabel(metric.upper() if metric != "f1_macro" else "F1 (macro)")
    ax.set_title(f"Model comparison (validation, {metric})")
    for i, (_, row) in enumerate(val.iterrows()):
        ax.text(row[metric] + 0.01, i, f"{row[metric]:.3f}", va="center", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(X: pd.DataFrame, out_path: Path, max_features: int = 20) -> None:
    cols = X.columns[:max_features]
    corr = X[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, square=False)
    ax.set_title(f"Correlation (first {len(cols)} nutrients)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
