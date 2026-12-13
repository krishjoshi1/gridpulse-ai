"""Shared paths and settings. Set GP_DATA to keep the (large) data somewhere else."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GP_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
MODELS = ROOT / "models"
CHANNELS = ["usage_vs_own_baseline", "usage_vs_peers_change", "level_vs_peers", "peak_share_change",
            "tamper_event", "reading_missing", "power_factor_dev", "is_weekend"]
BASELINE_DAYS = 60
SEQ_LEN = 365
