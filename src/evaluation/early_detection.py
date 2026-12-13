"""How soon after theft starts is it caught? Score each test meter using only the days up to day T."""
from common_eval import *

d = load("main"); _, _, te = split(d)
X, y, onset = d["X"][te], d["y"][te], d["onset"][te]
cuts = list(range(105, 366, 15)) + ([365] if (365 - 105) % 15 else [])
out = {"cut_days": cuts, "models": {}}
for n in NAMES[1:]:
    model, th = net(n), threshold(n)
    P = np.stack([predict(model, X[:, :, :t], device()) for t in cuts], 1)      # (meters, cuts)
    first = np.full(len(y), -1)
    for i in np.where(y == 1)[0]:
        hits = [t for t, p in zip(cuts, P[i]) if t > onset[i] and p >= th]
        first[i] = hits[0] if hits else -1
    theft = y == 1
    delay = (first - onset)[theft & (first > 0)]
    out["models"][n] = {
        "median_delay_days": int(np.median(delay)) if len(delay) else None,
        "caught_within": {str(k): round(float(((first[theft] > 0) & (first[theft] - onset[theft] <= k)).mean()), 3) for k in (30, 60, 90, 180)},
        "caught_eventually": round(float((first[theft] > 0).mean()), 3),
        "false_alarm_rate_by_cut": [round(float((P[~theft, j] >= th).mean()), 4) for j in range(len(cuts))]}
    print(LABELS[n], {k: v for k, v in out["models"][n].items() if k != "false_alarm_rate_by_cut"},
          "max false alarm rate", max(out["models"][n]["false_alarm_rate_by_cut"]))
save(out, "early_detection.json")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in NAMES[1:]:
    m = out["models"][n]
    ax[0].plot([30, 60, 90, 180], [100 * v for v in m["caught_within"].values()], "o-", color=COLORS[n], label=LABELS[n])
    ax[1].plot(cuts, [100 * v for v in m["false_alarm_rate_by_cut"]], color=COLORS[n])
ax[0].set(xlabel="Days after theft starts", ylabel="% of thieves caught", title="Speed of detection", ylim=(0, 105))
ax[1].set(xlabel="Days of history available", ylabel="% of honest meters flagged", title="False alarms")
ax[0].legend(fontsize=9, frameon=False)
plt.tight_layout(); plt.savefig(FIGURES / "early_detection.png"); plt.close()
