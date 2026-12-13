"""
Experiments 2-5 - deep sequence models.   python train_deep.py cnn bilstm hybrid transformer --seeds 3
Keeps the seed with the best VALIDATION PR-AUC as the saved model and reports mean +/- std over seeds.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, RESULTS
from data import load, split, best_threshold, metrics
from architectures import MODELS as NETS
from trainer import train, predict, device

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+", choices=list(NETS))
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=30)
a = ap.parse_args()

d = load("main")
tr, va, te = split(d)
X, y = d["X"], d["y"]
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

for name in a.models:
    runs, best = [], None
    for seed in range(42, 42 + a.seeds):
        print(f"== {name} seed {seed}", flush=True)
        torch.manual_seed(seed)
        net = NETS[name]()
        net, history, secs = train(net, X[tr], y[tr], X[va], y[va], seed=seed, epochs=a.epochs,
                                   log=lambda s: print(s, flush=True))
        p_va, p_te = predict(net, X[va], device()), predict(net, X[te], device())
        th = best_threshold(y[va], p_va)
        run = {"seed": seed, "seconds": secs, "history": history,
               "validation": metrics(y[va], p_va, th), "test": metrics(y[te], p_te, th)}
        runs.append(run)
        print("  test", run["test"], flush=True)
        if best is None or run["validation"]["pr_auc"] > best[0]["validation"]["pr_auc"]:
            best = (run, p_va, p_te)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, MODELS / f"{name}_best.pt")
    keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    summary = {k: {"mean": round(float(np.mean([r["test"][k] for r in runs])), 4),
                   "std": round(float(np.std([r["test"][k] for r in runs])), 4)} for k in keys}
    out = {"model": name, "parameters": sum(p.numel() for p in NETS[name]().parameters()), "best_seed": best[0]["seed"],
           "validation": best[0]["validation"], "test": best[0]["test"], "test_over_seeds": summary, "runs": runs}
    json.dump(out, open(RESULTS / f"{name}.json", "w"), indent=2)
    np.savez(RESULTS / f"pred_{name}.npz", val=best[1], test=best[2])
    print(name, "DONE", summary, flush=True)
