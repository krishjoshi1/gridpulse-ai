"""Helpers for the evaluation scripts: load saved models and their validation thresholds."""
import sys, json, pickle
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "models")]
from common import MODELS, RESULTS, FIGURES
from data import load, split, best_threshold, metrics
from architectures import MODELS as NETS, LABELS
from trainer import predict, device
from train_baseline import features

FIGURES.mkdir(parents=True, exist_ok=True)
NAMES = ["baseline", "cnn", "bilstm", "hybrid", "transformer"]
COLORS = {"baseline": "#8a9a9b", "cnn": "#0f8b8d", "bilstm": "#e2a33b", "hybrid": "#d1495b", "transformer": "#5b5f97"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def result(name):
    return json.load(open(RESULTS / f"{name}.json"))


def net(name):
    m = NETS[name]()
    m.load_state_dict(torch.load(MODELS / f"{name}_best.pt", map_location="cpu"))
    return m.to(device()).eval()


def scores(name, X):
    """Theft probability for every meter in X with a saved model."""
    if name == "baseline":
        return pickle.load(open(MODELS / "baseline_logreg.pkl", "rb")).predict_proba(features(X))[:, 1]
    return predict(net(name), X, device())


def threshold(name):
    return result(name)["validation"]["threshold"]


def final_model():
    """Chosen on VALIDATION PR-AUC only (never on test or stress results)."""
    return max(NAMES[1:], key=lambda n: result(n)["validation"]["pr_auc"])


def save(out, filename):
    json.dump(out, open(RESULTS / filename, "w"), indent=2)
