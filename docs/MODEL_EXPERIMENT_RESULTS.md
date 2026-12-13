# Model experiment results

Same split for every experiment: train 10,500 / validation 2,250 / test 2,250 meters.

## Experiment 1 — Logistic Regression (baseline)

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| validation | 1.0 | 0.9204 | 0.9585 | 0.9995 | 0.9918 | 0.9963 |
| test | 0.9895 | 0.8393 | 0.9082 | 0.9994 | 0.9896 | 0.9963 |

Test confusion matrix:

|  | Predicted honest | Predicted theft |
|---|---|---|
| Actual honest | 2137 | 1 |
| Actual theft | 18 | 94 |

## Experiment 2 — 1D-CNN

Trainable parameters: 53,793 · saved seed: 42

| Seed | Epochs | Training time (s) | Val PR-AUC | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|
| 42 | 16 | 21.4 | 0.9947 | 0.9689 | 0.9955 |
| 43 | 16 | 21.2 | 0.9931 | 0.9412 | 0.9924 |
| 44 | 15 | 19.8 | 0.9909 | 0.9455 | 0.9931 |

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| validation | 0.9643 | 0.9558 | 0.96 | 0.9997 | 0.9947 | 0.4849 |
| test | 0.9646 | 0.9732 | 0.9689 | 0.9998 | 0.9955 | 0.4849 |

Test confusion matrix:

|  | Predicted honest | Predicted theft |
|---|---|---|
| Actual honest | 2134 | 4 |
| Actual theft | 3 | 109 |

## Experiment 3 — BiLSTM

Trainable parameters: 90,753 · saved seed: 42

| Seed | Epochs | Training time (s) | Val PR-AUC | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|
| 42 | 21 | 65.4 | 0.9908 | 0.9439 | 0.9928 |
| 43 | 12 | 38.2 | 0.9902 | 0.9282 | 0.9927 |
| 44 | 29 | 88.2 | 0.9908 | 0.9282 | 0.9946 |

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| validation | 0.9636 | 0.9381 | 0.9507 | 0.9995 | 0.9908 | 0.9886 |
| test | 0.9902 | 0.9018 | 0.9439 | 0.9996 | 0.9928 | 0.9886 |

Test confusion matrix:

|  | Predicted honest | Predicted theft |
|---|---|---|
| Actual honest | 2137 | 1 |
| Actual theft | 11 | 101 |

## Experiment 4 — CNN + BiLSTM + Attention

Trainable parameters: 73,218 · saved seed: 43

| Seed | Epochs | Training time (s) | Val PR-AUC | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|
| 42 | 9 | 21.0 | 0.992 | 0.9439 | 0.9926 |
| 43 | 18 | 37.4 | 0.9944 | 0.9384 | 0.9945 |
| 44 | 15 | 30.3 | 0.9924 | 0.9589 | 0.993 |

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| validation | 0.9817 | 0.9469 | 0.964 | 0.9997 | 0.9944 | 0.9896 |
| test | 1.0 | 0.8839 | 0.9384 | 0.9997 | 0.9945 | 0.9896 |

Test confusion matrix:

|  | Predicted honest | Predicted theft |
|---|---|---|
| Actual honest | 2138 | 0 |
| Actual theft | 13 | 99 |

## Experiment 5 — Transformer

Trainable parameters: 82,241 · saved seed: 42

| Seed | Epochs | Training time (s) | Val PR-AUC | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|
| 42 | 15 | 26.4 | 0.9934 | 0.9346 | 0.9911 |
| 43 | 12 | 19.4 | 0.9923 | 0.9507 | 0.9924 |
| 44 | 16 | 25.9 | 0.9933 | 0.9484 | 0.992 |

| Split | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| validation | 0.973 | 0.9558 | 0.9643 | 0.9996 | 0.9934 | 0.9735 |
| test | 0.9804 | 0.8929 | 0.9346 | 0.9995 | 0.9911 | 0.9735 |

Test confusion matrix:

|  | Predicted honest | Predicted theft |
|---|---|---|
| Actual honest | 2136 | 2 |
| Actual theft | 12 | 100 |
