"""Loading, meter-level train/validation/test split and metrics shared by every experiment."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split

from common import DATA


def load(name="main"):
    z = np.load(DATA / name / "sequences.npz")
    return {k: z[k] for k in z.files}


def split(d, seed=42):
    """70 / 15 / 15 split BY METER (no meter appears twice), stratified on theft type."""
    idx = np.arange(len(d["y"]))
    strata = np.where(d["y"] == 1, d["theft_type"], "NORMAL")
    tr, rest = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strata)
    va, te = train_test_split(rest, test_size=0.50, random_state=seed, stratify=strata[rest])
    return tr, va, te


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[int(np.argmax(f1))])


def metrics(y, p, threshold):
    yhat = p >= threshold
    tp, fp = int((yhat & (y == 1)).sum()), int((yhat & (y == 0)).sum())
    fn, tn = int((~yhat & (y == 1)).sum()), int((~yhat & (y == 0)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            "accuracy": round((tp + tn) / len(y), 4), "threshold": round(float(threshold), 4),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}
