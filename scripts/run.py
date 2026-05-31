"""Run week 1 plots, week 2 baselines, week 3 model comparison."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novasense.data_io import load_numerical
from novasense.plots import plot_class_distribution, plot_nutrient_by_class
from novasense.train import run_week2_training, run_week3_training

X, y = load_numerical()
fig = ROOT / "figures" / "week1"
fig.mkdir(parents=True, exist_ok=True)

plot_class_distribution(y, fig / "class_distribution.png")
plot_nutrient_by_class(X, y, "Protein", fig / "protein_by_class.png")

print("week 1 plots -> figures/week1/")
run_week2_training()
run_week3_training()
