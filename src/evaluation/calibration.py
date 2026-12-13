"""Are the probabilities trustworthy? Reliability diagram, ECE and temperature scaling fitted on validation."""
from common_eval import *
import torch.nn.functional as F

name = final_model()
d = load("main"); _, va, te = split(d)
pred = np.load(RESULTS / f"pred_{name}.npz")
logit = lambda p: torch.tensor(np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))), dtype=torch.float64)
lv, lt = logit(pred["val"]), logit(pred["test"])
yv, yt = d["y"][va], d["y"][te]
# Platt-style scaling (slope + bias) also undoes the probability shift caused by the class weight
a, b = torch.ones(1, dtype=torch.float64, requires_grad=True), torch.zeros(1, dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200)
def closure():
    opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(a * lv + b, torch.tensor(yv, dtype=torch.float64)); loss.backward(); return loss
opt.step(closure)
cal = torch.sigmoid(a * lt + b).detach().numpy()

def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); total, pts = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean()); pts.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return float(total), pts

brier = lambda p: float(np.mean((p - yt) ** 2))
e0, p0 = ece(pred["test"], yt); e1, p1 = ece(cal, yt)
out = {"model": name, "slope": round(a.item(), 3), "bias": round(b.item(), 3),
       "before": {"ece": round(e0, 4), "brier": round(brier(pred["test"]), 4)},
       "after": {"ece": round(e1, 4), "brier": round(brier(cal), 4)}}
save(out, "calibration.json"); print(out)
plt.figure(figsize=(5, 4.4))
plt.plot([0, 1], [0, 1], "--", color="#999")
for pts, lab, col in ((p0, f"raw (ECE {e0:.3f})", "#d1495b"), (p1, f"calibrated (ECE {e1:.3f})", "#0f8b8d")):
    plt.plot([x[0] for x in pts], [x[1] for x in pts], "o-", color=col, label=lab)
plt.xlabel("Predicted probability"); plt.ylabel("Observed theft fraction"); plt.legend(frameon=False); plt.title(LABELS[name], fontsize=11)
plt.tight_layout(); plt.savefig(FIGURES / "calibration.png"); plt.close()
