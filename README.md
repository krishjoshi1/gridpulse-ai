# ⚡ GridPulse AI — Deep Learning for Smart-Meter Theft Detection

Finds electricity theft (**Non-Technical Loss**) in Indian smart-meter data: Apache Spark prepares a year of readings per meter,
PyTorch sequence models score it, and a Streamlit dashboard gives the utility an inspection list.

**B.M.S. College of Engineering, Bengaluru · Dept. of CSE (Data Science) · Deep Learning project · 2026–27**

| Name | USN |
|---|---|
| Krish Joshi | 1BM24CD030 |
| Zoori Khanum | 1BM24CD070 |
| Sanjita S | 1BM24CD058 |
| Shouryavardhan Singh | 1BM24CD061 |

## Headline results (1D-CNN, 2,250 unseen meters, 112 thieves)
| Precision | Recall | F1 | PR-AUC | Median detection delay |
|---|---|---|---|---|
| 0.965 | 0.973 | 0.969 | 0.996 | 27 days |

> ⚠️ **Data honesty:** the state demand curves are real (Grid-India / POSOCO). The individual meters, theft behaviour and labels are
> **synthetic**. These scores show the method works on this simulation; they are **not** real-world accuracy.

## Model comparison (test set)
| Model | Parameters | Precision | Recall | F1 | ROC-AUC | PR-AUC | F1 over 3 seeds |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | – | 0.990 | 0.839 | 0.908 | 0.9994 | 0.9896 | – |
| 1D-CNN | 53,793 | 0.965 | 0.973 | 0.969 | 0.9998 | 0.9955 | 0.952 ± 0.012 |
| BiLSTM | 90,753 | 0.990 | 0.902 | 0.944 | 0.9996 | 0.9928 | 0.933 ± 0.007 |
| CNN + BiLSTM + Attention | 73,218 | 1.000 | 0.884 | 0.938 | 0.9997 | 0.9945 | 0.947 ± 0.009 |
| Transformer | 82,241 | 0.980 | 0.893 | 0.935 | 0.9995 | 0.9911 | 0.945 ± 0.007 |

The simplest deep model, the **1D-CNN**, won. It was chosen on validation data only and also did best on the stress test (PR-AUC 0.913). The hybrid CNN + BiLSTM + Attention proposed in the project report did **not** beat it on this data.

![ROC and precision-recall](docs/figures/roc_pr_curves.png)

## Stress test: unseen year, rarer and subtler theft
| Model | Precision | Recall | F1 | PR-AUC | Thieves in top-150 list |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 1.000 | 0.387 | 0.558 | 0.851 | 108 / 150 |
| 1D-CNN | 0.960 | 0.647 | 0.773 | 0.913 | 124 / 150 |
| BiLSTM | 0.961 | 0.487 | 0.646 | 0.819 | 98 / 150 |
| CNN + BiLSTM + Attention | 1.000 | 0.513 | 0.678 | 0.847 | 107 / 150 |
| Transformer | 0.500 | 0.860 | 0.632 | 0.587 | 87 / 150 |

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
