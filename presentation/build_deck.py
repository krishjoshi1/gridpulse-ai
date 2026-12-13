"""Build the slide deck from results/*.json.  Run from the repo root:  python presentation/build_deck.py [out.pptx]"""
import json, sys
from pathlib import Path
sys.path[:0] = ["presentation", "src"]
from pptx_helpers import *
from common import DATA

J = lambda f: json.load(open(f"results/{f}"))
CMP, STRESS, EARLY, ERR, CAL, ATT, ABL, BEN = (J(f"{n}.json") for n in ("comparison", "stress_test", "early_detection", "error_analysis",
                                                                       "calibration", "attention", "ablation", "benchmark"))
SEQ = json.load(open(DATA / "main" / "sequences.json"))
RES = {n: J(f"{n}.json") for n in ("baseline", "cnn", "bilstm", "hybrid", "transformer")}
ORDER = list(RES)
LAB = {r["model"]: r["label"] for r in CMP["table"]}
SHORT = {"baseline": "LogReg", "cnn": "1D-CNN", "bilstm": "BiLSTM", "hybrid": "CNN+BiLSTM+Att", "transformer": "Transformer"}
best = CMP["final_model"]
assert best == "cnn", "slide wording assumes the 1D-CNN won - update the text if a re-run changes that"
B, BS, E = RES[best]["test"], STRESS["models"][best], EARLY["models"][best]
pct = lambda v: f"{100 * v:.0f}%"
FIG = "docs/figures"
D = Deck("GRIDPULSE AI  /  DEEP LEARNING")
pic = lambda s, f, x, y, **kw: s.shapes.add_picture(f"{FIG}/{f}", Inches(x), Inches(y), **{k: Inches(v) for k, v in kw.items()})

# 1 cover
s = D.slide(NAVY)
for i, c in enumerate((SAFFRON, WHITE, GREEN)): D.rect(s, 0, i * 2.5, 0.17, 2.5, fill=c, line=None)
D.text(s, 0.72, 0.55, 11.8, 0.35, "DEEP LEARNING  /  PROJECT PRESENTATION", 14, True, SAFFRON)
D.text(s, 0.72, 1.15, 11.8, 1.1, "GridPulse AI", 56, True, WHITE)
D.text(s, 0.76, 2.30, 11.8, 0.7, "Deep Sequence Models for Electricity-Theft Detection", 30, True, MINT)
D.text(s, 0.78, 3.12, 11.6, 0.8, "1D-CNN, BiLSTM, Attention and Transformer on Indian smart-meter sequences, with Apache Spark and PyTorch", 18, False, "E0ECEB")
D.text(s, 0.78, 4.02, 11.8, 0.34, "Krish Joshi (1BM24CD030)   ·   Zoori Khanum (1BM24CD070)", 16, True, WHITE)
D.text(s, 0.78, 4.40, 11.8, 0.34, "Sanjita S (1BM24CD058)   ·   Shouryavardhan Singh (1BM24CD061)", 16, True, WHITE)
D.text(s, 0.78, 4.84, 11.8, 0.3, "B.M.S. College of Engineering, Bengaluru  ·  Dept. of CSE (Data Science)  ·  AY 2026–27", 12.5, False, "A9C0C1")
D.line(s, 0.8, 5.32, 12.5, 5.32, "55717A", 1)
for i, (big, sm) in enumerate([(f"{B['f1']:.2f}", "F1-score on unseen test meters"), (f"{E['median_delay_days']} days", "median time to detect a theft"),
                               ("5", "models trained and compared")]):
    D.text(s, 0.8 + i * 4.05, 5.5, 3.9, 0.66, big, 31, True, SAFFRON)
    D.text(s, 0.8 + i * 4.05, 6.22, 3.9, 0.5, sm, 14, False, WHITE)
D.text(s, 0.8, 7.02, 11.6, 0.25, "Results are on synthetic meters driven by real POSOCO state demand  |  github.com/krishjoshi1/gridpulse-ai", 10, False, "A9C0C1")
D.notes(s, "Say: Our project is GridPulse AI. Electricity companies lose money when meters are bypassed or tampered. We give a deep learning model one year of daily readings for a meter and it says how likely theft is. We compared five models. Be upfront: the meters are simulated, the demand pattern is real.")

# 2 problem
s = D.slide(); D.header(s, "01 / PURPOSE", "Problem statement & objectives", "A drop in consumption can be theft – or just a family on holiday. Fixed rules cannot tell them apart.", "GridPulse AI project report §1–2")
D.card(s, 0.60, 2.02, 5.93, 4.2, "Problem")
D.bullets(s, 0.80, 2.62, 5.55, 3.5, ["Discoms lose revenue to **Non-Technical Loss**: theft, bypass, tampering, faulty meters.",
    "Sending a technician to every house is impossible.", "Honest changes (vacation, rooftop solar, new tenant) **look like theft**.",
    "Theft is rare (about 5%), so the data is **highly imbalanced**."], 16.5, gap=10)
D.card(s, 6.75, 2.02, 5.98, 4.2, "Objectives")
D.bullets(s, 6.95, 2.62, 5.6, 3.5, ["Prepare one-year sequences per meter with **Apache Spark**.", "Train and compare **deep sequence models** in PyTorch.",
    "Handle imbalance with a **weighted loss**.", "Test generalisation, speed of detection and errors.", "Deliver a **dashboard** with an inspection list."], 16.5, gap=9)
D.callout(s, "Input: 365 days of one meter   →   Output: probability of theft")
D.notes(s, "Simple idea: the model is a smart inspector that reads a meter's diary for a whole year.")

# 3 why DL
s = D.slide(); D.header(s, "02 / WHY DEEP LEARNING", "Order in time matters", "Summary numbers lose when and how a change happened; sequence models keep it.", "project report §3.2")
for i, (t, body) in enumerate([("1D-CNN", "Slides small filters over the days.\n\nFinds local shapes: a sudden step down, a burst of near-zero days."),
                               ("BiLSTM", "Reads the year forwards and backwards with a memory.\n\nConnects what happened before and after."),
                               ("Attention / Transformer", "Lets the model weigh some days more than others.\n\nAlso shows us where it looked.")]):
    x = 0.60 + i * 4.09; D.card(s, x, 2.05, 3.93, 4.1, t)
    D.text(s, x + 0.2, 2.75, 3.55, 3.2, body.split("\n"), 17, False, TEXT)
D.callout(s, "We did not assume the most complex model would win – we measured it.")
D.notes(s, "CNN = looks at short pieces. LSTM = has memory. Attention = highlights important days.")

# 4 dataset
s = D.slide(); D.header(s, "03 / DATA", "Real Indian demand, synthetic meters", "No open large Indian smart-meter dataset with theft labels was found, so we expanded a real seed.", "Grid-India (POSOCO) via robbieandrew.github.io/india")
for i, (big, sm) in enumerate([("12", "states · real daily demand, 2025"), ("15,000", "synthetic smart meters"), (f"{SEQ['raw_rows'] / 1e6:.2f}M", "raw daily readings"), ("750", "theft meters (5%)")]):
    D.stat(s, 0.60 + i * 3.06, 1.95, 2.9, big, sm)
D.table(s, 0.60, 3.45, 7.4, [["Theft type", "What the meter shows"], ["Partial bypass", "records only 30–60% after onset"], ["Intermittent tamper", "near zero on many days"],
                             ["Night bypass", "off-peak part hidden"], ["Gradual drift", "slowly falls over 60 days"]], [2.0, 3.4], row_h=0.46, size=14)
D.card(s, 8.25, 3.45, 4.48, 2.7, "Honest look-alikes")
D.bullets(s, 8.45, 4.0, 4.1, 2.0, ["Vacation (10–30 days low)", "Rooftop solar / efficient appliances", "New tenant: usage goes up"], 15, gap=8)
D.callout(s, "Disclosure: meters, theft behaviour and labels are synthetic. Only the state demand curves are real.")
D.notes(s, "If asked why synthetic: real consumer data is private. We used a real Indian demand curve to drive the seasons.")

# 5 preparation
s = D.slide(); D.header(s, "04 / BIG DATA PIPELINE", "Apache Spark turns raw rows into tensors", "Output tensor: 15,000 meters × 8 channels × 365 days.", "src/data_preparation/build_sequences.py")
D.table(s, 0.60, 1.95, 5.2, [["Spark step", "Rows"], ["Raw rows", f"{SEQ['raw_rows']:,}"], ["Duplicates removed", f"{SEQ['duplicates_removed']:,}"], ["Sensor glitches nulled", f"{SEQ['glitches_nulled']:,}"],
                             ["Missing days imputed", f"{SEQ['imputed_rows']:,}"], ["Runtime (laptop)", f"{SEQ['spark_seconds']} s"]], [3.2, 2.0], row_h=0.52, size=15, align=["l", "r"])
D.table(s, 6.05, 1.95, 6.68, [["Channel", "Meaning"], ["usage vs own baseline", "compared with its first 60 days"], ["usage vs peers (change)", "same state + category, same day"],
                              ["level vs peers", "small or large consumer"], ["peak share change", "day / night mix"], ["tamper event", "meter's own flag"], ["reading missing", "communication gap"],
                              ["power factor deviation", "electrical behaviour"], ["is weekend", "weekly rhythm"]], [2.6, 4.0], row_h=0.44, size=13)
D.callout(s, "Comparing with peers removes the season: if everyone drops in winter, it is not theft.")
D.notes(s, "Baseline = the meter's own normal. Peers = neighbours of the same type.")

# 6 split & metrics
s = D.slide(); D.header(s, "05 / EXPERIMENT DESIGN", "Fair testing and the right metrics", "Split by meter, choose everything on validation, report on test.", "src/data.py")
for i, (big, sm) in enumerate([("70%", "train · 10,500 meters"), ("15%", "validation · early stopping + threshold"), ("15%", "test · 2,250 unseen meters")]):
    D.stat(s, 0.60 + i * 4.09, 1.95, 3.93, big, sm)
D.table(s, 0.60, 3.45, 12.13, [["Metric", "Question it answers"], ["Recall", "Of all thieves, how many did we catch?"], ["Precision", "Of the meters we flagged, how many were thieves?"],
                               ["F1", "Balance of precision and recall"], ["PR-AUC", "Ranking quality on rare theft, across all thresholds"]], [2.2, 8.0], row_h=0.48, size=15, bold_first_col=True)
D.callout(s, "Accuracy is misleading: saying “honest” for everyone already scores 95%.")
D.notes(s, "No meter is in two splits, so the model cannot memorise a house.")

# 7 models
s = D.slide(); D.header(s, "06 / MODELS", "Five models, one test", "Class-weighted loss (theft ≈ 19×), AdamW, early stopping, 3 random seeds for every deep model.", "src/models/architectures.py")
D.table(s, 0.60, 2.0, 12.13, [["#", "Model", "Core idea", "Parameters"], ["1", "Logistic Regression", "baseline on 11 hand-made features", "–"]] +
        [[str(i), LAB[n], idea, f"{RES[n]['parameters']:,}"] for i, (n, idea) in enumerate([("cnn", "3 convolution blocks + global pooling"), ("bilstm", "2-layer bidirectional LSTM"),
         ("hybrid", "proposed: CNN → BiLSTM → attention"), ("transformer", "self-attention over 52 weekly patches")], 2)],
        [0.5, 3.0, 4.6, 1.4], row_h=0.62, size=15.5)
D.callout(s, "Same data, same split, same rules – so differences come from the model.")
D.notes(s, "Model 1 is classical machine learning, the reference point. Models 2 to 5 are deep learning.")

# 8 architecture
s = D.slide(); D.header(s, "07 / PROPOSED ARCHITECTURE", "CNN + BiLSTM + Attention", "The design from the project report, built in PyTorch.", "project report §4, phase 2")
steps = [("Input", "8 × 365"), ("Conv1D ×2", "64 × 91"), ("BiLSTM", "96 × 91"), ("Attention", "weights over 91 steps"), ("Dense + sigmoid", "P(theft)")]
for i, (a, b) in enumerate(steps):
    x = 0.60 + i * 2.48
    D.rect(s, x, 2.75, 2.1, 1.5, fill=WHITE)
    D.text(s, x + 0.05, 2.95, 2.0, 0.45, a, 17, True, TEAL, align="c")
    D.text(s, x + 0.05, 3.55, 2.0, 0.45, b, 13, False, MUTED, align="c")
    if i < 4: D.line(s, x + 2.12, 3.5, x + 2.46, 3.5, TEAL, 2, arrow=True)
D.bullets(s, 0.80, 4.75, 11.8, 1.5, ["CNN extracts short-term shapes and shortens the sequence from 365 to 91 steps.", "BiLSTM adds long-term context; attention picks the days that matter."], 16.5, gap=8)
D.callout(s, "Shapes: (channels × time steps). About 73,000 trainable parameters.")
D.notes(s, "Read the boxes left to right. Sigmoid turns the final number into a probability between 0 and 1.")

# 9 training
s = D.slide(); D.header(s, "08 / TRAINING", "All models learn quickly", "Curves for the best seed of each deep model.", "results/*.json")
pic(s, "training_curves.png", 0.9, 1.85, width=11.5)
D.callout(s, "Early stopping keeps the epoch with the best validation PR-AUC, which limits overfitting.")
D.notes(s, "Left: error going down. Right: validation score going up.")

# 10 results
s = D.slide(); D.header(s, "09 / RESULTS", "The simple 1D-CNN won", f"Test set: {CMP['test_meters']:,} unseen meters, {CMP['test_theft']} thieves.", "results/comparison.json")
D.table(s, 0.60, 1.95, 12.13, [["Model", "Precision", "Recall", "F1", "PR-AUC", "F1 over 3 seeds"]] +
        [[LAB[n]] + [f"{RES[n]['test'][k]:.3f}" for k in ("precision", "recall", "f1", "pr_auc")] +
         [f"{RES[n]['test_over_seeds']['f1']['mean']:.3f} ± {RES[n]['test_over_seeds']['f1']['std']:.3f}" if "test_over_seeds" in RES[n] else "–"] for n in ORDER],
        [3.6, 1.4, 1.4, 1.2, 1.3, 2.0], row_h=0.55, size=15, align=["l", "c", "c", "c", "c", "c"])
D.card(s, 0.60, 5.4, 12.13, 0.9)
D.text(s, 0.8, 5.5, 11.8, 0.7, f"Chosen on validation, not on test. 1D-CNN caught **{B['TP']} of {B['TP'] + B['FN']}** thieves with **{B['FP']}** false alarms.", 16, False, TEXT, anchor="m")
D.callout(s, "Honest finding: the more complex proposed hybrid did not beat the CNN on this data.")
D.notes(s, "Why might CNN win? Theft here is mostly a change in level, which convolution plus pooling captures well. This is a likely reason, not a proof. The gap in mean F1 over seeds is small.")

# 11 curves
s = D.slide(); D.header(s, "10 / RESULTS", "ROC, precision–recall and confusion matrix", "Curves are zoomed because all models separate the classes well on this simulation.", "results/pred_*.npz")
pic(s, "roc_pr_curves.png", 0.45, 2.0, width=8.6); pic(s, "confusion_matrix.png", 9.15, 2.0, width=3.75)
D.callout(s, f"ROC-AUC {B['roc_auc']:.4f} for the 1D-CNN – very high scores also show the simulated test set is easy.")
D.notes(s, "Confusion matrix: top-left honest correct, bottom-right thieves caught.")

# 12 stress
s = D.slide(); D.header(s, "11 / ROBUSTNESS", "Stress test: new year, subtler theft", f"{STRESS['meters']:,} new meters, real 2024 demand, 3% theft, weaker theft. Nothing was re-tuned.", "results/stress_test.json")
pic(s, "stress_test.png", 0.55, 1.85, width=8.3)
D.stat(s, 9.2, 1.95, 3.53, f"{pct(B['recall'])} → {pct(BS['recall'])}", "1D-CNN recall: test → stress", color=RED, bigsize=26)
D.stat(s, 9.2, 3.35, 3.53, f"{BS['thieves_in_top_150']} / {STRESS['theft']}", "thieves found in the CNN's top-150 list", bigsize=28)
D.stat(s, 9.2, 4.75, 3.53, f"{STRESS['models']['baseline']['recall'] * 100:.0f}%", "recall of the classical baseline here", color=MUTED, bigsize=28)
D.callout(s, "Subtle theft is much harder. This is the main limitation – and why the CNN is still the best choice.")
D.notes(s, "This is the honest part examiners like: we tested on data unlike the training data and reported the drop.")

# 13 early
s = D.slide(); D.header(s, "12 / EARLY WARNING", "How fast is a thief caught?", "Models see only the days up to 'today'; checked every 15 days.", "results/early_detection.json")
pic(s, "early_detection.png", 0.9, 1.85, width=11.5)
D.callout(s, f"1D-CNN: median {E['median_delay_days']} days; {pct(E['caught_within']['30'])} caught within 30 days, {pct(E['caught_within']['90'])} within 90 days.")
D.notes(s, "Waiting a whole year is useless for a utility. The CNN raises the alarm within about a month for most thieves.")

# 14 errors
s = D.slide(); D.header(s, "13 / ERROR ANALYSIS", "Which cases are hard?", "Caught / total on the test set, by theft type and by honest behaviour.", "results/error_analysis.json")
D.table(s, 0.60, 1.95, 12.13, [["Theft type (caught)"] + [SHORT[n] for n in ORDER]] + [[t.replace("_", " ").title()] + [f"{ERR[n]['recall_by_theft_type'][t][0]}/{ERR[n]['recall_by_theft_type'][t][1]}" for n in ORDER]
        for t in ERR[best]["recall_by_theft_type"]], [2.9, 1.5, 1.5, 1.5, 2.0, 1.6], row_h=0.4, size=13.5, align=["l"] + ["c"] * 5)
D.table(s, 0.60, 4.15, 12.13, [["Honest behaviour (false alarms)"] + [SHORT[n] for n in ORDER]] + [[c.replace("_", " ").title()] + [f"{ERR[n]['false_alarms_by_honest_behaviour'][c][0]}/{ERR[n]['false_alarms_by_honest_behaviour'][c][1]}" for n in ORDER]
        for c in ERR[best]["false_alarms_by_honest_behaviour"]], [2.9, 1.5, 1.5, 1.5, 2.0, 1.6], row_h=0.4, size=13.5, align=["l"] + ["c"] * 5)
D.callout(s, "Gradual drift is the hardest theft; rooftop solar is the main source of false alarms.")
D.notes(s, "Solar looks like theft because usage from the grid really does fall.")

# 15 explain
s = D.slide(); D.header(s, "14 / EXPLAINABILITY", "Where does the model look?", "Attention of the hybrid model: shaded areas are the days it weighs most.", "results/attention.json")
pic(s, "attention_examples.png", 0.55, 1.8, height=4.5)
D.stat(s, 9.2, 2.0, 3.53, pct(ATT["mean_attention_after_onset"]), "of attention falls after the true theft start", bigsize=34)
D.stat(s, 9.2, 3.45, 3.53, pct(ATT["uniform_attention_would_give"]), "if attention were spread evenly", color=MUTED, bigsize=34)
D.callout(s, "The model looks at the right part of the year – an inspector can check why a meter was flagged.")
D.notes(s, "Dashed red line = when theft really started. Shading appears after it.")

# 16 ablation
s = D.slide(); D.header(s, "15 / ABLATION STUDY", "What actually helps?", "Remove one thing at a time from the hybrid model (one seed each).", "results/ablation.json")
D.table(s, 0.60, 1.95, 12.13, [["Variant", "Test F1", "Test PR-AUC", "Stress PR-AUC"]] + [[k, f"{v['test']['f1']:.3f}", f"{v['test']['pr_auc']:.3f}", f"{v['stress']['pr_auc']:.3f}"] for k, v in ABL.items()],
        [5.5, 2.0, 2.2, 2.2], row_h=0.52, size=15, align=["l", "c", "c", "c"])
D.callout(s, "Peer comparison and extra channels matter; the tamper flag barely does, so the model is not just reading it.")
D.notes(s, "Small differences, such as class weighting, are not conclusive with one seed. The 30-day window design from our report was weaker on test than using the whole year.")

# 17 calibration and speed
s = D.slide(); D.header(s, "16 / TRUST & SPEED", "Calibration and model size", "Can we trust the probability, and can it run cheaply?", "results/calibration.json, benchmark.json")
pic(s, "calibration.png", 0.6, 1.85, height=4.4)
D.table(s, 6.2, 2.0, 6.53, [["Model", "Size (KB)", "Meters / s (CPU)"]] + [[SHORT[n], str(v["size_kb"]), f"{v['meters_per_second']:,}"] for n, v in BEN.items()], [3.0, 1.4, 2.0], row_h=0.48, size=14, align=["l", "r", "r"])
D.card(s, 6.2, 4.65, 6.53, 1.6, "Calibration")
D.text(s, 6.4, 5.15, 6.1, 1.0, f"Expected calibration error {CAL['before']['ece']}. Extra Platt scaling did not improve it ({CAL['after']['ece']}), so we kept the raw output.", 15)
D.callout(s, f"The final CNN is {BEN['cnn']['size_kb']} KB and screens about {BEN['cnn']['meters_per_second']:,} meters per second on a laptop CPU.")
D.notes(s, "Calibration means: if the model says 90 percent, it should be right about 90 percent of the time.")

# 18 deployment
s = D.slide(); D.header(s, "17 / DEPLOYMENT", "Inference tool and operator dashboard", "Both work straight after cloning, on 600 test meters.", "src/inference/predict.py, app/dashboard.py")
D.code(s, 0.60, 1.95, 6.2, 2.5, ["pip install -r requirements.txt", "", "python src/inference/predict.py", "python src/inference/predict.py --meter MTR000303", "", "streamlit run app/dashboard.py"], size=14, title="Terminal")
D.card(s, 7.05, 1.95, 5.68, 4.25, "What the operator sees")
D.bullets(s, 7.25, 2.55, 5.3, 3.5, ["Ranked **inspection list** with probability and risk level.", "Filters by state and category; adjustable alert threshold.", "Flags per state.",
    "Each meter's consumption curve and the **days that influenced the score**."], 16, gap=10)
D.card(s, 0.60, 4.65, 6.2, 1.55, "Safe use")
D.text(s, 0.8, 5.15, 5.85, 0.95, "A flag is a reason to inspect, never proof of theft. A person decides.", 15.5)
D.callout(s, "Live demo: open the dashboard, pick a flagged meter, show the drop and the highlighted days.")
D.notes(s, "Run the dashboard before the presentation starts.")

# 19 conclusion
s = D.slide(); D.header(s, "18 / CONCLUSION", "Outcomes, limitations & future work", "What we can claim – and what we cannot.", "docs/PROJECT_REPORT.md")
D.card(s, 0.60, 1.95, 3.93, 4.3, "Achieved", GREEN)
D.bullets(s, 0.78, 2.55, 3.6, 3.6, ["Spark pipeline to sequence tensors", "Five models compared fairly", f"1D-CNN F1 {B['f1']:.3f}", "Stress, early-detection, error and ablation studies", "Dashboard + inference tool"], 15, gap=8)
D.card(s, 4.70, 1.95, 3.93, 4.3, "Limitations", RED)
D.bullets(s, 4.88, 2.55, 3.6, 3.6, ["Synthetic meters and labels", "Daily, not 15-minute data", "Recall falls for subtle theft", "Assumes a clean 60-day baseline", "No field validation"], 15, gap=8)
D.card(s, 8.80, 1.95, 3.93, 4.3, "Future work")
D.bullets(s, 8.98, 2.55, 3.6, 3.6, ["Real discom data with inspection results", "Train on mixed theft strengths", "15-minute load curves", "Self-supervised pre-training", "Kafka + Spark streaming"], 15, gap=8)
D.callout(s, "Thank you – questions welcome.")
D.notes(s, "End with the honest line: the method works on simulation; real data is the next step.")

# 20 references
s = D.slide(); D.header(s, "19 / REFERENCES", "References & code", "All code, results and figures are in the repository.", "github.com/krishjoshi1/gridpulse-ai")
D.bullets(s, 0.80, 2.1, 11.8, 4.0, ["Grid-India (POSOCO) daily reports, compiled by Robbie Andrew – robbieandrew.github.io/india",
    "Hochreiter & Schmidhuber (1997), Long Short-Term Memory, Neural Computation.", "Vaswani et al. (2017), Attention Is All You Need, NeurIPS.",
    "Zheng et al. (2018), Wide and Deep CNNs for Electricity-Theft Detection, IEEE Trans. Industrial Informatics.",
    "PyTorch, Apache Spark, scikit-learn and Streamlit documentation.", "Code: **github.com/krishjoshi1/gridpulse-ai**"], 17, gap=12)

out = sys.argv[1] if len(sys.argv) > 1 else "presentation/GridPulse_AI_Deep_Learning.pptx"
cp = D.prs.core_properties
cp.author = cp.last_modified_by = "GridPulse AI team"; cp.title = "GridPulse AI - Deep Learning"
D.prs.save(out); print("slides", D.n, "->", out)
