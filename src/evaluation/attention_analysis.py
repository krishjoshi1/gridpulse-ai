"""Where does the hybrid model look? Attention weights around the true theft start day."""
from common_eval import *

d = load("main"); _, _, te = split(d)
model = net("hybrid")
with torch.no_grad():
    W = np.concatenate([model(torch.from_numpy(d["X"][te[i:i + 512]]).to(device()), return_attention=True)[1].cpu().numpy()
                        for i in range(0, len(te), 512)])
steps = W.shape[1]; step_day = (np.arange(steps) + 0.5) * 365 / steps
p = np.load(RESULTS / "pred_hybrid.npz")["test"]
caught = [j for j, i in enumerate(te) if d["y"][i] == 1 and p[j] >= threshold("hybrid")]
after = [float(W[j][step_day >= d["onset"][te[j]]].sum()) for j in caught]
share = [float((step_day >= d["onset"][te[j]]).mean()) for j in caught]
out = {"caught_thieves": len(caught), "mean_attention_after_onset": round(float(np.mean(after)), 3),
       "uniform_attention_would_give": round(float(np.mean(share)), 3)}
save(out, "attention.json"); print(out)

examples = []
for t in ["PARTIAL_BYPASS", "INTERMITTENT_TAMPER", "GRADUAL_DRIFT"]:
    c = [j for j in caught if d["theft_type"][te[j]] == t]
    if c: examples.append(c[0])
fig, ax = plt.subplots(len(examples), 1, figsize=(10, 2.5 * len(examples)), sharex=True)
for a_, j in zip(np.atleast_1d(ax), examples):
    i = te[j]
    a_.plot(d["kwh"][i].astype(float), color="#132b38", lw=0.9)
    a_.axvline(d["onset"][i], color="#d1495b", ls="--")
    a_.set_ylabel("kWh / day"); a_.set_title(f"{d['meter_id'][i]} - {d['theft_type'][i].replace('_', ' ').title()} (dashed = true start)", fontsize=10)
    t = a_.twinx(); t.fill_between(step_day, W[j], color="#0f8b8d", alpha=0.25); t.set_yticks([]); t.set_ylim(0, W[j].max() * 1.3)
plt.xlabel("Day of year (shaded = model attention)")
plt.tight_layout(); plt.savefig(FIGURES / "attention_examples.png"); plt.close()
