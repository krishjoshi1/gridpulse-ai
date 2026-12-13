"""Experiment 1 - traditional ML baseline: hand-made summary features + Logistic Regression."""
import sys, json, pickle
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import MODELS, RESULTS
from data import load, split, best_threshold, metrics


def features(X):
    own, peer, level, share, tamper, miss, pf = (X[:, i] for i in range(7))
    roll = lambda x: np.lib.stride_tricks.sliding_window_view(x, 30, axis=1).mean(-1)
    return np.stack([
        peer[:, -90:].mean(1), own[:, -90:].mean(1), roll(peer).min(1), peer.std(1),
        np.abs(np.diff(peer, axis=1)).mean(1), (own < -1.2).mean(1), level.mean(1),
        share[:, -90:].mean(1), tamper.sum(1), miss.mean(1), pf.std(1)], axis=1)


if __name__ == "__main__":
    d = load("main")
    tr, va, te = split(d)
    F, y = features(d["X"]), d["y"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(F[tr], y[tr])
    p_va, p_te = clf.predict_proba(F[va])[:, 1], clf.predict_proba(F[te])[:, 1]
    th = best_threshold(y[va], p_va)
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    pickle.dump(clf, open(MODELS / "baseline_logreg.pkl", "wb"))
    np.savez(RESULTS / "pred_baseline.npz", val=p_va, test=p_te)
    out = {"model": "baseline", "validation": metrics(y[va], p_va, th), "test": metrics(y[te], p_te, th)}
    json.dump(out, open(RESULTS / "baseline.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
