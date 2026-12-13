"""Write README.md and docs/*.md from results/*.json so that no number is typed by hand.  Run from the repo root."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from common import DATA, CHANNELS
from data import load, split

J = lambda f: json.load(open(f"results/{f}"))
CMP, STRESS, EARLY, ERR, CAL, ATT, ABL, BEN = (J(f"{n}.json") for n in ("comparison", "stress_test", "early_detection", "error_analysis",
                                                                       "calibration", "attention", "ablation", "benchmark"))
GEN = json.load(open(DATA / "main" / "generation_summary.json"))
SEQ = json.load(open(DATA / "main" / "sequences.json"))
d = load("main"); tr, va, te = split(d)
assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
p = np.load(f"results/pred_{CMP['final_model']}.npz")["test"]
RES = {n: J(f"{n}.json") for n in ("baseline", "cnn", "bilstm", "hybrid", "transformer")}
LAB = {r["model"]: r["label"] for r in CMP["table"]}
ORDER = ["baseline", "cnn", "bilstm", "hybrid", "transformer"]
best = CMP["final_model"]; B = RES[best]["test"]; BS = STRESS["models"][best]; E = EARLY["models"][best]
th = RES[best]["validation"]["threshold"]
yt = d["y"][te]; hit = p >= th
conf = {k: (round(float(np.where(p[m] >= th, p[m], 1 - p[m]).mean()), 3) if m.any() else None, int(m.sum()))
        for k, m in {"correct": hit == (yt == 1), "wrong": hit != (yt == 1)}.items()}

TEAM = [("Krish Joshi", "1BM24CD030"), ("Zoori Khanum", "1BM24CD070"), ("Sanjita S", "1BM24CD058"), ("Shouryavardhan Singh", "1BM24CD061")]
tbl = lambda h, rows: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])
team = tbl(["Name", "USN"], TEAM)
pct = lambda v: f"{100 * v:.1f}%"

test_table = tbl(["Model", "Parameters", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "F1 over 3 seeds"],
                 [[LAB[n], f"{RES[n]['parameters']:,}" if "parameters" in RES[n] else "–"] +
                  [f"{RES[n]['test'][k]:.3f}" for k in ("precision", "recall", "f1")] + [f"{RES[n]['test'][k]:.4f}" for k in ("roc_auc", "pr_auc")] +
                  [f"{RES[n]['test_over_seeds']['f1']['mean']:.3f} ± {RES[n]['test_over_seeds']['f1']['std']:.3f}" if "test_over_seeds" in RES[n] else "–"]
                  for n in ORDER])
stress_table = tbl(["Model", "Precision", "Recall", "F1", "PR-AUC", "Thieves in top-150 list"],
                   [[LAB[n]] + [f"{STRESS['models'][n][k]:.3f}" for k in ("precision", "recall", "f1", "pr_auc")] +
                    [f"{STRESS['models'][n]['thieves_in_top_150']} / {STRESS['theft']}"] for n in ORDER])
early_table = tbl(["Model", "Median delay (days)", "Caught ≤30 d", "≤60 d", "≤90 d", "≤180 d", "Max false-alarm rate"],
                  [[LAB[n], m["median_delay_days"]] + [pct(v) for v in m["caught_within"].values()] + [pct(max(m["false_alarm_rate_by_cut"]))]
                   for n, m in EARLY["models"].items()])
abl_table = tbl(["Variant (hybrid model, one seed)", "Test F1", "Test PR-AUC", "Stress PR-AUC"],
                [[k, f"{v['test']['f1']:.3f}", f"{v['test']['pr_auc']:.3f}", f"{v['stress']['pr_auc']:.3f}"] for k, v in ABL.items()])
type_table = tbl(["Theft type"] + [LAB[n] for n in ORDER],
                 [[t.replace("_", " ").title()] + [f"{ERR[n]['recall_by_theft_type'][t][0]}/{ERR[n]['recall_by_theft_type'][t][1]}" for n in ORDER]
                  for t in ERR[best]["recall_by_theft_type"]])
fa_table = tbl(["Honest behaviour"] + [LAB[n] for n in ORDER],
               [[c.replace("_", " ").title()] + [f"{ERR[n]['false_alarms_by_honest_behaviour'][c][0]}/{ERR[n]['false_alarms_by_honest_behaviour'][c][1]}" for n in ORDER]
                for c in ERR[best]["false_alarms_by_honest_behaviour"]])
bench_table = tbl(["Model", "Parameters", "File size (KB)", "Meters per second (CPU)"],
                  [[LAB[n], f"{v['parameters']:,}", v["size_kb"], f"{v['meters_per_second']:,}"] for n, v in BEN.items()])

finding = (f"The simplest deep model, the **1D-CNN**, won. It was chosen on validation data only and also did best on the stress test "
           f"(PR-AUC {BS['pr_auc']:.3f}). The hybrid CNN + BiLSTM + Attention proposed in the project report did **not** beat it on this data.") if best == "cnn" else (
           f"**{LAB[best]}** was chosen on validation data only.")

readme = f"""# ⚡ GridPulse AI — Deep Learning for Smart-Meter Theft Detection

Finds electricity theft (**Non-Technical Loss**) in Indian smart-meter data: Apache Spark prepares a year of readings per meter,
PyTorch sequence models score it, and a Streamlit dashboard gives the utility an inspection list.

**B.M.S. College of Engineering, Bengaluru · Dept. of CSE (Data Science) · Deep Learning project · 2026–27**

{team}

## Headline results ({LAB[best]}, {CMP['test_meters']:,} unseen meters, {CMP['test_theft']} thieves)
| Precision | Recall | F1 | PR-AUC | Median detection delay |
|---|---|---|---|---|
| {B['precision']:.3f} | {B['recall']:.3f} | {B['f1']:.3f} | {B['pr_auc']:.3f} | {E['median_delay_days']} days |

> ⚠️ **Data honesty:** the state demand curves are real (Grid-India / POSOCO). The individual meters, theft behaviour and labels are
> **synthetic**. These scores show the method works on this simulation; they are **not** real-world accuracy.

## Model comparison (test set)
{test_table}

{finding}

![ROC and precision-recall](docs/figures/roc_pr_curves.png)

## Stress test: unseen year, rarer and subtler theft
{stress_table}

![Stress test](docs/figures/stress_test.png)

Every model gets worse here — the most important limitation of this project.

## Quick start (uses the committed model and a 600-meter demo sample)
```bash
pip install -r requirements.txt
python src/inference/predict.py
streamlit run app/dashboard.py
```
Reproduce everything from the public seed data (needs Java 17+ for Spark): `./run_all.sh`

## Pipeline
```
POSOCO state demand (real) → meter generator → Spark: dedupe · clean · impute · peer median · 8 channels
   → tensor (meters × 8 × 365) → LogReg / 1D-CNN / BiLSTM / CNN+BiLSTM+Attention / Transformer
   → validation-chosen threshold → evaluation → predict.py + Streamlit dashboard
```

## Repository layout
```
src/data_preparation/  generate_dataset.py · build_sequences.py (Spark)
src/models/            architectures.py · trainer.py · train_baseline.py · train_deep.py
src/evaluation/        comparison · stress test · early detection · errors · calibration · attention · ablation · speed
src/inference/         predict.py · make_demo_sample.py
app/dashboard.py       operator dashboard
docs/                  PROJECT_REPORT.md · MODEL_EXPERIMENT_RESULTS.md · figures/
results/               raw JSON output of every experiment
models/                trained weights
presentation/          slides
```

Data source: Grid-India (POSOCO) daily reports as compiled by Robbie Andrew — https://robbieandrew.github.io/india/
"""
Path("README.md").write_text(readme)

report = f"""# GridPulse AI — Deep Learning Project Report

## 1. Overview
**Problem.** Power distribution companies lose money to electricity theft, meter bypass and tampering. A drop in consumption can also be
innocent (vacation, rooftop solar), so fixed rules either miss thieves or bother honest customers.
**Task.** Given one year of daily smart-meter behaviour, output the probability that the meter shows theft.
**Role of deep learning.** The networks read the whole sequence and learn *shape* — when a drop happened, how sharp it was, whether
neighbours dropped too — instead of relying only on hand-made summaries.
**Important research limitation.** Labels come from a simulator. A model can learn the simulator's rules; real fraud is more varied.

## 2. Team
{team}

## 3. Environment
Python 3.13 · PyTorch (Apple MPS) · Apache Spark 4 · scikit-learn · Streamlit · MacBook, 8 GB RAM.

## 4. Source dataset and expansion
| Item | Value |
|---|---|
| Real seed | POSOCO / Grid-India daily *Energy Met* per state ({GEN['seed_rows_total_days']:,} days); 365 days of 2025 for 12 states used |
| Synthetic meters | {GEN['meters']:,} meters × 365 days = {GEN['clean_rows_expected']:,} readings ({GEN['raw_reading_rows']:,} raw rows with duplicates) |
| Theft | {GEN['theft_meters']} meters (5%): partial bypass, intermittent tamper, night bypass, gradual drift; starts between day 90 and 270 |
| Honest look-alikes | {GEN['confuser_meters']:,} meters: vacation, rooftop solar, new occupants |
| Why synthetic | No open large Indian smart-meter dataset with theft labels was found; real consumer data is private |

The project report suggested the SGCC or London datasets; we used India-calibrated data instead to keep the project focused on India.

## 5. Data preparation and quality (Spark)
{tbl(['Step', 'Count'], [['Raw rows', f"{SEQ['raw_rows']:,}"], ['Duplicate transmissions removed', f"{SEQ['duplicates_removed']:,}"], ['Sensor glitches set to missing', f"{SEQ['glitches_nulled']:,}"], ['Missing days imputed', f"{SEQ['imputed_rows']:,}"], ['Spark runtime', f"{SEQ['spark_seconds']} s"]])}

**Input channels (8 per day):** {', '.join(f'`{c}`' for c in CHANNELS)}.
"Own baseline" = the meter's first 60 days; "peers" = same state and category on the same day.
*Assumption to note:* theft never starts before day 90 in the main data, so the baseline is always clean. Real theft may not behave so kindly.

## 6. Split and leakage check
70 / 15 / 15 **by meter**, stratified on theft type: train {len(tr):,}, validation {len(va):,}, test {len(te):,}. Meter overlap between the splits: **0**.
The peer median uses consumption of all meters on a day but **no labels**. Model choice, early stopping and thresholds use validation only.

## 7. Models
| # | Model | Idea |
|---|---|---|
| 1 | Logistic Regression | baseline on 11 hand-made summary features |
| 2 | 1D-CNN | three convolution blocks find local shapes such as a step down |
| 3 | BiLSTM | two layers read the year forwards and backwards (3-day average input) |
| 4 | CNN + BiLSTM + Attention | the report's proposed design: shape → long context → which days matter |
| 5 | Transformer | self-attention over 52 weekly patches |

Training: class-weighted binary cross-entropy (theft ≈ 19×), AdamW, cosine schedule, early stopping on validation PR-AUC, 3 seeds.

## 8. Results
{test_table}

{finding}

Possible reason (not proven): theft here shows up mostly as level changes, which convolutions with pooling capture well; recurrent and
attention layers add parameters without adding information. **Accuracy is not reported as a headline**: predicting "honest" for everyone already scores 95%.

![Training curves](figures/training_curves.png)
![Confusion matrix](figures/confusion_matrix.png)

## 9. Stress test (generalisation)
{STRESS['meters']:,} new meters, real **2024** demand, theft in only 3% of meters, weaker and possibly earlier. Thresholds unchanged.

{stress_table}

![Stress test](figures/stress_test.png)

## 10. Early detection
Each test meter is scored using only the days up to day T (checked every 15 days from day 105), with models trained on full years.

{early_table}

![Early detection](figures/early_detection.png)

## 11. Error analysis
Thieves caught / thieves present, by type:

{type_table}

Honest meters wrongly flagged / honest meters, by behaviour:

{fa_table}

## 12. Confidence and calibration
Final model on the test set: mean confidence {conf['correct'][0]} on {conf['correct'][1]:,} correct decisions and {conf['wrong'][0]} on {conf['wrong'][1]} wrong ones.
Expected calibration error {CAL['before']['ece']} (Brier {CAL['before']['brier']}). Platt scaling fitted on validation gave ECE {CAL['after']['ece']},
so it was **not** adopted. ECE is dominated by the many easy honest meters.

![Calibration](figures/calibration.png)

## 13. Explainability
For the hybrid model, on the {ATT['caught_thieves']} thieves it caught, **{pct(ATT['mean_attention_after_onset'])}** of attention fell on days after the true theft start
(uniform attention would give {pct(ATT['uniform_attention_would_give'])}). The dashboard explains the final model with gradient × input.

![Attention](figures/attention_examples.png)

## 14. Ablation study
{abl_table}

Peer comparison and the extra channels matter; the tamper flag barely matters, so the model is not just reading that flag.
Using 30-day windows (as the project report first proposed) did worse on the test set than reading the whole year (on the stress set it was about the same).
These are single-seed runs, so small differences (including the class-weighting row) are not conclusive.

## 15. Inference and performance
`src/inference/predict.py` loads the validation-chosen model, validates the input and returns a probability and a risk level.

{bench_table}

## 16. Known limitations
* Synthetic meters and labels; no validation on real utility data.
* Daily values; real meters report every 15 minutes.
* Recall drops sharply for subtle theft (section 9).
* A 60-day clean baseline is assumed. Gradual drift is the hardest type.
* A flag is a reason to inspect, never proof of theft.

## 17. Future work
Real discom data with inspection outcomes · train on mixed theft strengths · 15-minute load curves · self-supervised pre-training on unlabelled meters ·
Kafka + Spark streaming · active learning from field results.
"""
Path("docs/PROJECT_REPORT.md").write_text(report)

exp = ["# Model experiment results\n", f"Same split for every experiment: train {len(tr):,} / validation {len(va):,} / test {len(te):,} meters.\n"]
for i, n in enumerate(ORDER, 1):
    r = RES[n]; t = r["test"]
    exp.append(f"## Experiment {i} — {LAB[n]}\n")
    if "runs" in r:
        exp.append(f"Trainable parameters: {r['parameters']:,} · saved seed: {r['best_seed']}\n")
        exp.append(tbl(["Seed", "Epochs", "Training time (s)", "Val PR-AUC", "Test F1", "Test PR-AUC"],
                       [[x["seed"], len(x["history"]), x["seconds"], x["validation"]["pr_auc"], x["test"]["f1"], x["test"]["pr_auc"]] for x in r["runs"]]) + "\n")
    exp.append(tbl(["Split", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Threshold"],
                   [[s] + [r[s][k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "threshold")] for s in ("validation", "test")]) + "\n")
    exp.append("Test confusion matrix:\n\n" + tbl(["", "Predicted honest", "Predicted theft"], [["Actual honest", t["TN"], t["FP"]], ["Actual theft", t["FN"], t["TP"]]]) + "\n")
Path("docs/MODEL_EXPERIMENT_RESULTS.md").write_text("\n".join(exp))
print("README.md, docs/PROJECT_REPORT.md, docs/MODEL_EXPERIMENT_RESULTS.md written; confidence", conf)
