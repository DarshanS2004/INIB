from __future__ import annotations

from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "digit_cnn.pt"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

CLASS_NAMES = [str(index) for index in range(10)]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

