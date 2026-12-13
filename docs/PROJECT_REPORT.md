# GridPulse AI — Deep Learning Project Report

## 1. Overview
**Problem.** Power distribution companies lose money to electricity theft, meter bypass and tampering. A drop in consumption can also be
innocent (vacation, rooftop solar), so fixed rules either miss thieves or bother honest customers.
**Task.** Given one year of daily smart-meter behaviour, output the probability that the meter shows theft.
**Role of deep learning.** The networks read the whole sequence and learn *shape* — when a drop happened, how sharp it was, whether
neighbours dropped too — instead of relying only on hand-made summaries.
**Important research limitation.** Labels come from a simulator. A model can learn the simulator's rules; real fraud is more varied.

## 2. Team
| Name | USN |
|---|---|
| Krish Joshi | 1BM24CD030 |
| Zoori Khanum | 1BM24CD070 |
| Sanjita S | 1BM24CD058 |
| Shouryavardhan Singh | 1BM24CD061 |

## 3. Environment
Python 3.13 · PyTorch (Apple MPS) · Apache Spark 4 · scikit-learn · Streamlit · MacBook, 8 GB RAM.

## 4. Source dataset and expansion
| Item | Value |
|---|---|
| Real seed | POSOCO / Grid-India daily *Energy Met* per state (5,083 days); 365 days of 2025 for 12 states used |
| Synthetic meters | 15,000 meters × 365 days = 5,475,000 readings (5,488,688 raw rows with duplicates) |
| Theft | 750 meters (5%): partial bypass, intermittent tamper, night bypass, gradual drift; starts between day 90 and 270 |
| Honest look-alikes | 1,994 meters: vacation, rooftop solar, new occupants |
| Why synthetic | No open large Indian smart-meter dataset with theft labels was found; real consumer data is private |

The project report suggested the SGCC or London datasets; we used India-calibrated data instead to keep the project focused on India.

## 5. Data preparation and quality (Spark)
| Step | Count |
|---|---|
| Raw rows | 5,488,688 |
| Duplicate transmissions removed | 13,688 |
| Sensor glitches set to missing | 2,687 |
| Missing days imputed | 84,607 |
| Spark runtime | 91.6 s |

**Input channels (8 per day):** `usage_vs_own_baseline`, `usage_vs_peers_change`, `level_vs_peers`, `peak_share_change`, `tamper_event`, `reading_missing`, `power_factor_dev`, `is_weekend`.
"Own baseline" = the meter's first 60 days; "peers" = same state and category on the same day.
*Assumption to note:* theft never starts before day 90 in the main data, so the baseline is always clean. Real theft may not behave so kindly.

## 6. Split and leakage check
70 / 15 / 15 **by meter**, stratified on theft type: train 10,500, validation 2,250, test 2,250. Meter overlap between the splits: **0**.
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
| Model | Parameters | Precision | Recall | F1 | ROC-AUC | PR-AUC | F1 over 3 seeds |
|---|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | – | 0.990 | 0.839 | 0.908 | 0.9994 | 0.9896 | – |
| 1D-CNN | 53,793 | 0.965 | 0.973 | 0.969 | 0.9998 | 0.9955 | 0.952 ± 0.012 |
| BiLSTM | 90,753 | 0.990 | 0.902 | 0.944 | 0.9996 | 0.9928 | 0.933 ± 0.007 |
| CNN + BiLSTM + Attention | 73,218 | 1.000 | 0.884 | 0.938 | 0.9997 | 0.9945 | 0.947 ± 0.009 |
| Transformer | 82,241 | 0.980 | 0.893 | 0.935 | 0.9995 | 0.9911 | 0.945 ± 0.007 |

The simplest deep model, the **1D-CNN**, won. It was chosen on validation data only and also did best on the stress test (PR-AUC 0.913). The hybrid CNN + BiLSTM + Attention proposed in the project report did **not** beat it on this data.

Possible reason (not proven): theft here shows up mostly as level changes, which convolutions with pooling capture well; recurrent and
attention layers add parameters without adding information. **Accuracy is not reported as a headline**: predicting "honest" for everyone already scores 95%.

![Training curves](figures/training_curves.png)
![Confusion matrix](figures/confusion_matrix.png)

## 9. Stress test (generalisation)
5,000 new meters, real **2024** demand, theft in only 3% of meters, weaker and possibly earlier. Thresholds unchanged.

| Model | Precision | Recall | F1 | PR-AUC | Thieves in top-150 list |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 1.000 | 0.387 | 0.558 | 0.851 | 108 / 150 |
| 1D-CNN | 0.960 | 0.647 | 0.773 | 0.913 | 124 / 150 |
| BiLSTM | 0.961 | 0.487 | 0.646 | 0.819 | 98 / 150 |
| CNN + BiLSTM + Attention | 1.000 | 0.513 | 0.678 | 0.847 | 107 / 150 |
| Transformer | 0.500 | 0.860 | 0.632 | 0.587 | 87 / 150 |

![Stress test](figures/stress_test.png)

## 10. Early detection
Each test meter is scored using only the days up to day T (checked every 15 days from day 105), with models trained on full years.

| Model | Median delay (days) | Caught ≤30 d | ≤60 d | ≤90 d | ≤180 d | Max false-alarm rate |
|---|---|---|---|---|---|---|
| 1D-CNN | 27 | 58.0% | 79.5% | 90.2% | 97.3% | 0.7% |
| BiLSTM | 50 | 0.0% | 74.1% | 85.7% | 91.1% | 0.1% |
| CNN + BiLSTM + Attention | 63 | 0.0% | 37.5% | 79.5% | 88.4% | 0.0% |
| Transformer | 46 | 19.6% | 64.3% | 81.2% | 90.2% | 0.8% |

![Early detection](figures/early_detection.png)

## 11. Error analysis
Thieves caught / thieves present, by type:

| Theft type | Logistic Regression (baseline) | 1D-CNN | BiLSTM | CNN + BiLSTM + Attention | Transformer |
|---|---|---|---|---|---|
| Gradual Drift | 9/21 | 19/21 | 12/21 | 10/21 | 12/21 |
| Intermittent Tamper | 31/31 | 31/31 | 31/31 | 31/31 | 31/31 |
| Night Bypass | 21/22 | 22/22 | 22/22 | 22/22 | 22/22 |
| Partial Bypass | 33/38 | 37/38 | 36/38 | 36/38 | 35/38 |

Honest meters wrongly flagged / honest meters, by behaviour:

| Honest behaviour | Logistic Regression (baseline) | 1D-CNN | BiLSTM | CNN + BiLSTM + Attention | Transformer |
|---|---|---|---|---|---|
| Ordinary | 0/1838 | 0/1838 | 0/1838 | 0/1838 | 0/1838 |
| Occupancy Increase | 0/56 | 0/56 | 0/56 | 0/56 | 0/56 |
| Rooftop Solar | 1/66 | 4/66 | 1/66 | 0/66 | 2/66 |
| Vacation | 0/178 | 0/178 | 0/178 | 0/178 | 0/178 |

## 12. Confidence and calibration
Final model on the test set: mean confidence 0.998 on 2,243 correct decisions and 0.798 on 7 wrong ones.
Expected calibration error 0.0026 (Brier 0.0028). Platt scaling fitted on validation gave ECE 0.0031,
so it was **not** adopted. ECE is dominated by the many easy honest meters.

![Calibration](figures/calibration.png)

## 13. Explainability
For the hybrid model, on the 99 thieves it caught, **99.1%** of attention fell on days after the true theft start
(uniform attention would give 52.4%). The dashboard explains the final model with gradient × input.

![Attention](figures/attention_examples.png)

## 14. Ablation study
| Variant (hybrid model, one seed) | Test F1 | Test PR-AUC | Stress PR-AUC |
|---|---|---|---|
| All 8 channels (proposed) | 0.944 | 0.993 | 0.807 |
| No class weighting | 0.923 | 0.996 | 0.841 |
| Without tamper flag | 0.944 | 0.993 | 0.809 |
| Without peer comparison | 0.903 | 0.985 | 0.797 |
| Only usage vs own baseline | 0.860 | 0.955 | 0.684 |
| 30-day windows (report design) | 0.915 | 0.983 | 0.819 |

Peer comparison and the extra channels matter; the tamper flag barely matters, so the model is not just reading that flag.
Using 30-day windows (as the project report first proposed) did worse on the test set than reading the whole year (on the stress set it was about the same).
These are single-seed runs, so small differences (including the class-weighting row) are not conclusive.

## 15. Inference and performance
`src/inference/predict.py` loads the validation-chosen model, validates the input and returns a probability and a risk level.

| Model | Parameters | File size (KB) | Meters per second (CPU) |
|---|---|---|---|
| 1D-CNN | 53,793 | 220 | 1,876 |
| BiLSTM | 90,753 | 361 | 2,779 |
| CNN + BiLSTM + Attention | 73,218 | 296 | 2,216 |
| Transformer | 82,241 | 331 | 12,637 |

## 16. Known limitations
* Synthetic meters and labels; no validation on real utility data.
* Daily values; real meters report every 15 minutes.
* Recall drops sharply for subtle theft (section 9).
* A 60-day clean baseline is assumed. Gradual drift is the hardest type.
* A flag is a reason to inspect, never proof of theft.

## 17. Future work
Real discom data with inspection outcomes · train on mixed theft strengths · 15-minute load curves · self-supervised pre-training on unlabelled meters ·
Kafka + Spark streaming · active learning from field results.
