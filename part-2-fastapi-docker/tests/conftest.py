"""Trains the churn model once if it is missing, so importing the app works."""

import subprocess
import sys
from pathlib import Path

PART2_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PART2_DIR / "models" / "churn_model.pkl"

if not MODEL_PATH.exists():
    subprocess.run(
        [sys.executable, str(PART2_DIR / "scripts" / "train_model.py")],
        check=True,
    )
