"""Week 3 only — RF vs GB vs LightGBM + test evaluation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from novasense.train import run_week3_training

if __name__ == "__main__":
    run_week3_training()
