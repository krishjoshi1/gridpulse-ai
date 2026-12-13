"""Save 600 TEST meters (never used in training) so the dashboard and predict.py work right after cloning."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT
from data import load, split

d = load("main"); _, _, te = split(d)
rng = np.random.default_rng(7)
theft, honest = te[d["y"][te] == 1], te[d["y"][te] == 0]
pick = np.sort(np.concatenate([rng.choice(theft, 30, replace=False), rng.choice(honest, 570, replace=False)]))
keys = ["X", "y", "kwh", "meter_id", "state", "discom", "category", "theft_type", "confuser", "onset"]
out = ROOT / "data" / "demo"
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "demo_meters.npz", dates=d["dates"], **{k: d[k][pick] for k in keys})
print("saved", out / "demo_meters.npz", (out / "demo_meters.npz").stat().st_size // 1024, "KB")
