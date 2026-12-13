"""Which thieves are missed, and which honest behaviours fool the models? (main test set)"""
from common_eval import *

d = load("main"); _, _, te = split(d)
y, tt, cf = d["y"][te], d["theft_type"][te], d["confuser"][te]
out = {}
for n in NAMES:
    p = np.load(RESULTS / f"pred_{n}.npz")["test"]; hit = p >= threshold(n)
    out[n] = {"recall_by_theft_type": {t: [int(hit[(tt == t)].sum()), int((tt == t).sum())] for t in np.unique(tt[y == 1])},
              "false_alarms_by_honest_behaviour": {(c or "ORDINARY"): [int(hit[(y == 0) & (cf == c)].sum()), int(((y == 0) & (cf == c)).sum())] for c in np.unique(cf)},
              "missed_meters": [{"meter_id": str(d["meter_id"][i]), "type": str(d["theft_type"][i]), "onset_day": int(d["onset"][i])}
                                for i in te[(y == 1) & ~hit]][:40]}
    print(LABELS[n], out[n]["recall_by_theft_type"], out[n]["false_alarms_by_honest_behaviour"])
save(out, "error_analysis.json")
