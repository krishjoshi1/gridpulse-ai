"""
Ablation study on the proposed hybrid model (one seed each) + the report's original 30-day window design.
"""
from common_eval import *
from trainer import train
from common import CHANNELS

d = load("main"); tr, va, te = split(d); X, y = d["X"], d["y"]
s = load("stress")
quiet = lambda _: None
out = {}

def run(label, keep=None, weighted=True):
    f = (lambda A: A) if keep is None else (lambda A: A * np.isin(np.arange(len(CHANNELS)), keep).astype(np.float32)[None, :, None])
    torch.manual_seed(42)
    m, hist, secs = train(NETS["hybrid"](), f(X[tr]), y[tr], f(X[va]), y[va], weighted=weighted, log=quiet)
    pv, pt, ps = (predict(m, f(A), device()) for A in (X[va], X[te], s["X"]))
    th = best_threshold(y[va], pv)
    out[label] = {"test": metrics(y[te], pt, th), "stress": metrics(s["y"], ps, th),
                  "test_recall_at_default_0.5": metrics(y[te], pt, 0.5)["recall"], "seconds": secs}
    print(label, "test F1", out[label]["test"]["f1"], "stress PR-AUC", out[label]["stress"]["pr_auc"], flush=True)

run("All 8 channels (proposed)")
run("No class weighting", weighted=False)
run("Without tamper flag", keep=[0, 1, 2, 3, 5, 6, 7])
run("Without peer comparison", keep=[0, 3, 4, 5, 6, 7])
run("Only usage vs own baseline", keep=[0])

# ---- 30-day sliding windows (the design in the project report) : meter score = max over its windows
starts = np.arange(0, 365 - 30 + 1, 15)
windows = lambda A: np.stack([A[:, :, t:t + 30] for t in starts], 1)          # (meters, windows, 8, 30)
def labels(dd, idx):
    on = dd["onset"][idx][:, None]
    return ((on >= 0) & (starts[None] + 30 - on >= 10)).astype(np.int64)     # window holds >= 10 theft days

Wtr, Wva = windows(X[tr]), windows(X[va])
flat = lambda A: A.reshape(-1, 8, 30)
rng = np.random.default_rng(42)
lt, lv = labels(d, tr).ravel(), labels(d, va).ravel()
keep = np.concatenate([np.where(lt == 1)[0], rng.choice(np.where(lt == 0)[0], 8 * int(lt.sum()), replace=False)])
sub = rng.choice(len(lv), 20000, replace=False)
torch.manual_seed(42)
m, _, secs = train(NETS["hybrid"](), flat(Wtr)[keep], lt[keep], flat(Wva)[sub], lv[sub], epochs=12, patience=4, bs=256, log=quiet)
meter_score = lambda A: predict(m, flat(windows(A)), device(), bs=2048).reshape(len(A), -1).max(1)
pv, pt, ps = meter_score(X[va]), meter_score(X[te]), meter_score(s["X"])
th = best_threshold(y[va], pv)
out["30-day windows (report design)"] = {"test": metrics(y[te], pt, th), "stress": metrics(s["y"], ps, th), "seconds": secs}
print("windows", out["30-day windows (report design)"]["test"], flush=True)
save(out, "ablation.json")
