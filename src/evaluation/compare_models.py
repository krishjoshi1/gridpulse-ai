"""Model comparison table + ROC / precision-recall / training-curve / confusion-matrix figures."""
from common_eval import *
from sklearn.metrics import roc_curve, precision_recall_curve

d = load("main"); _, va, te = split(d); y = d["y"][te]
table = []
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for n in NAMES:
    r = result(n)
    p = np.load(RESULTS / f"pred_{n}.npz")["test"]
    row = {"model": n, "label": LABELS[n], **r["test"], "validation_pr_auc": r["validation"]["pr_auc"],
           "parameters": r.get("parameters"), "over_seeds": r.get("test_over_seeds")}
    table.append(row)
    fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
    ax[0].plot(fpr, tpr, color=COLORS[n], label=LABELS[n]); ax[1].plot(rc, pr, color=COLORS[n], label=LABELS[n])
ax[0].set(xlim=(0, 0.1), ylim=(0.8, 1.005), xlabel="False positive rate", ylabel="True positive rate", title="ROC (zoomed)")
ax[1].set(xlim=(0.5, 1.005), ylim=(0.5, 1.02), xlabel="Recall", ylabel="Precision", title="Precision-Recall (zoomed)")
ax[1].legend(fontsize=9, frameon=False)
plt.tight_layout(); plt.savefig(FIGURES / "roc_pr_curves.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in NAMES[1:]:
    h = next(r for r in result(n)["runs"] if r["seed"] == result(n)["best_seed"])["history"]
    ax[0].plot([e["epoch"] for e in h], [e["train_loss"] for e in h], color=COLORS[n], label=LABELS[n])
    ax[1].plot([e["epoch"] for e in h], [e["val_pr_auc"] for e in h], color=COLORS[n])
ax[0].set(xlabel="Epoch", ylabel="Weighted BCE loss", title="Training loss", yscale="log")
ax[1].set(xlabel="Epoch", title="Validation PR-AUC", ylim=(0.9, 1.0))
ax[0].legend(fontsize=9, frameon=False)
plt.tight_layout(); plt.savefig(FIGURES / "training_curves.png"); plt.close()

best = final_model()
m = result(best)["test"]
cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
plt.figure(figsize=(4.4, 4))
plt.imshow(np.log1p(cm), cmap="BuGn")
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=18, color="white" if np.log1p(cm[i, j]) > 5 else "black")
plt.xticks([0, 1], ["Honest", "Theft"]); plt.yticks([0, 1], ["Honest", "Theft"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{LABELS[best]} - test set", fontsize=11)
plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrix.png"); plt.close()

save({"final_model": best, "test_meters": int(len(te)), "test_theft": int(y.sum()), "table": table}, "comparison.json")
for r in table:
    print(f"{r['label']:32s} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  PR-AUC {r['pr_auc']:.3f}")
print("final model (by validation):", best)
