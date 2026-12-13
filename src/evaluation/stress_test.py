"""
Robustness test on data the models never saw: a different year (real 2024 demand), 5,000 new meters,
rarer (3%) and much subtler theft that may start earlier. Thresholds stay those from validation.
"""
from common_eval import *

s = load("stress"); y = s["y"]
out = {"meters": int(len(y)), "theft": int(y.sum()), "models": {}}
for n in NAMES:
    p = scores(n, s["X"])
    np.save(RESULTS / f"stress_{n}.npy", p)
    m = metrics(y, p, threshold(n))
    by_type = {t: round(float((p[(y == 1) & (s["theft_type"] == t)] >= threshold(n)).mean()), 3)
               for t in np.unique(s["theft_type"][y == 1])}
    # operational view: if the utility can inspect only the top 150 meters, how many are thieves?
    top = np.argsort(-p)[:150]
    out["models"][n] = {**m, "recall_by_theft_type": by_type, "thieves_in_top_150": int(y[top].sum())}
    print(f"{LABELS[n]:32s} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  PR-AUC {m['pr_auc']:.3f}  top150 {y[top].sum()}")
save(out, "stress_test.json")

names = [LABELS[n] for n in NAMES]
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(NAMES))
ax.bar(x - 0.2, [result(n)["test"]["pr_auc"] for n in NAMES], 0.4, color="#0f8b8d", label="Test (same year)")
ax.bar(x + 0.2, [out["models"][n]["pr_auc"] for n in NAMES], 0.4, color="#d1495b", label="Stress (new year, subtler theft)")
ax.set_xticks(x, ["LogReg", "1D-CNN", "BiLSTM", "CNN+BiLSTM\n+Attention", "Transformer"])
ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.15); ax.legend(frameon=False, ncol=2)
for i, n in enumerate(NAMES):
    ax.text(i + 0.2, out["models"][n]["pr_auc"] + 0.02, f"{out['models'][n]['pr_auc']:.2f}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(FIGURES / "stress_test.png"); plt.close()
