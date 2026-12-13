"""
GridPulse AI inference.

  python src/inference/predict.py                     # top 10 suspicious meters in the demo sample
  python src/inference/predict.py --meter MTR000123
"""
import argparse, sys, json
from pathlib import Path
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "models")]
from common import MODELS, RESULTS, ROOT, CHANNELS, SEQ_LEN
from architectures import MODELS as NETS

DEMO = ROOT / "data" / "demo" / "demo_meters.npz"


class NTLPredictor:
    def __init__(self, name=None):
        self.name = name or json.load(open(RESULTS / "comparison.json"))["final_model"]
        self.threshold = json.load(open(RESULTS / f"{self.name}.json"))["validation"]["threshold"]
        self.model = NETS[self.name]()
        self.model.load_state_dict(torch.load(MODELS / f"{self.name}_best.pt", map_location="cpu"))
        self.model.eval()

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        if X.shape[1] != len(CHANNELS) or not 28 <= X.shape[2] <= SEQ_LEN or not np.isfinite(X).all():
            raise ValueError(f"expected (meters, {len(CHANNELS)}, 28..{SEQ_LEN}) finite values, got {X.shape}")
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(self.model(torch.from_numpy(X[i:i + 256]))).numpy() for i in range(0, len(X), 256)])
        return p

    def day_importance(self, x):
        """Which days pushed the score up? |gradient x input| summed over channels, 14-day smoothed (works for any model)."""
        t = torch.from_numpy(np.asarray(x, np.float32)[None].copy()).requires_grad_(True)
        self.model.zero_grad()
        self.model(t).sum().backward()
        imp = (t.grad * t).abs().sum(1)[0].detach().numpy()
        imp = np.convolve(imp, np.ones(14) / 14, mode="same")
        return imp / max(imp.max(), 1e-12)

    def risk(self, p):
        return "HIGH - inspect" if p >= self.threshold else "WATCH" if p >= self.threshold * 0.5 else "normal"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meter")
    ap.add_argument("--data", default=str(DEMO))
    a = ap.parse_args()
    z = np.load(a.data)
    model = NTLPredictor()
    ids = z["meter_id"]
    sel = np.where(ids == a.meter)[0] if a.meter else np.arange(len(ids))
    if len(sel) == 0:
        sys.exit(f"meter {a.meter} is not in {a.data}")
    p = model.predict(z["X"][sel])
    print(f"model: {model.name}   alert threshold: {model.threshold:.3f}")
    for j in np.argsort(-p)[:10]:
        i = sel[j]
        print(f"{ids[i]}  {str(z['discom'][i]):8s} {str(z['category'][i]):12s} probability {p[j]:.3f}  {model.risk(p[j])}")
