# SLEEPWATCH AI — Phase 4.1.5 (Schema V2.1) Grouped CV & Evaluation Report

## 1. Protocol, Dataset Integrity & Preservation
- **Dataset**: UTA-RLDD (`fold1_v2_1`, Schema `2.1`)
- **Counts**: 702 windows | 36 videos (`session_id`) | 12 participants (`01`–`12`)
- **Class Balance**: `ALERT=238`, `SLIGHTLY_DROWSY=234`, `HIGHLY_DROWSY=230`
- **Input Integrity Re-Check**: `passed=True`, unexpected missing=0, expected missing in calibration-independent=0, baseline-dependent NaN verified across all 13 excluded columns.
- **Features Used (13)**: `avg_ear`, `left_ear`, `right_ear`, `ear_std`, `ear_iqr`, `ear_p10`, `ear_p90`, `ear_p10_to_p90_ratio`, `avg_mar`, `mar_std`, `pitch_std`, `measurement_coverage_ratio`, `missing_face_percentage`
- **CV Strategy**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (zero participant overlap, 1 OOF prediction per window)
- **Scope Caveat**: Only UTA-RLDD Fold1 (12 participants, 36 videos) is present; grouped CV partitions participants inside Fold1 rather than implementing official 5-fold cross-dataset evaluation.

## 2. Fold-Level CV Summary (Mean ± Std across 5 Folds)

| Model | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.3354 ± 0.0749 | 0.3326 ± 0.0796 | 0.3499 ± 0.1003 | 0.3326 ± 0.0796 | 0.3072 ± 0.0817 |
| `random_forest` | 0.3248 ± 0.0834 | 0.3214 ± 0.0841 | 0.3230 ± 0.1077 | 0.3214 ± 0.0841 | 0.3021 ± 0.0965 |

## 3. Out-of-Fold Evaluation — Window (702) & Video (36 Primary)

### Window-Level OOF (Diagnostic)
| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | `HIGHLY_DROWSY` Recall | `HIGHLY_DROWSY->ALERT` FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.3362 | 0.3359 | 0.3267 | 0.3359 | 0.3299 | 0.3301 | 0.3826 | 64/230 |
| `random_forest` | 0.3205 | 0.3202 | 0.3235 | 0.3202 | 0.3210 | 0.3213 | 0.2913 | 66/230 |

### Video-Level OOF — Mean Predicted Probability (Primary)
| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | `HIGHLY_DROWSY` Recall | `HIGHLY_DROWSY->ALERT` FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.2778 | 0.2778 | 0.2641 | 0.2778 | 0.2703 | 0.2703 | 0.3333 | 3/12 |
| `random_forest` | 0.4167 | 0.4167 | 0.4231 | 0.4167 | 0.4182 | 0.4182 | 0.4167 | 2/12 |

### Video-Level OOF — Majority Vote (Secondary Consistency Check)
| Model | Accuracy | Balanced Acc | Macro F1 | `HIGHLY_DROWSY` Recall |
|---|---:|---:|---:|---:|
| `logistic_regression` | 0.3056 | 0.3056 | 0.2910 | 0.3333 |
| `random_forest` | 0.3889 | 0.3889 | 0.3821 | 0.2500 |

### Per-Class OOF Video & Window Details
#### `logistic_regression`
- **Window OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `[[104, 67, 67], [103, 44, 87], [64, 78, 88]]`
- **Video OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `[[5, 4, 3], [5, 1, 6], [3, 5, 4]]`
```text
WINDOW OOF CLASSIFICATION REPORT:
                 precision    recall  f1-score   support

          ALERT       0.38      0.44      0.41       238
SLIGHTLY_DROWSY       0.23      0.19      0.21       234
  HIGHLY_DROWSY       0.36      0.38      0.37       230

       accuracy                           0.34       702
      macro avg       0.33      0.34      0.33       702
   weighted avg       0.33      0.34      0.33       702

VIDEO OOF CLASSIFICATION REPORT (MEAN PROBABILITY):
                 precision    recall  f1-score   support

          ALERT       0.38      0.42      0.40        12
SLIGHTLY_DROWSY       0.10      0.08      0.09        12
  HIGHLY_DROWSY       0.31      0.33      0.32        12

       accuracy                           0.28        36
      macro avg       0.26      0.28      0.27        36
   weighted avg       0.26      0.28      0.27        36
```
#### `random_forest`
- **Window OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `[[84, 98, 56], [77, 74, 83], [66, 97, 67]]`
- **Video OOF Confusion Matrix** (`ALERT, SLIGHTLY_DROWSY, HIGHLY_DROWSY`): `[[6, 4, 2], [5, 4, 3], [2, 5, 5]]`
```text
WINDOW OOF CLASSIFICATION REPORT:
                 precision    recall  f1-score   support

          ALERT       0.37      0.35      0.36       238
SLIGHTLY_DROWSY       0.28      0.32      0.29       234
  HIGHLY_DROWSY       0.33      0.29      0.31       230

       accuracy                           0.32       702
      macro avg       0.32      0.32      0.32       702
   weighted avg       0.32      0.32      0.32       702

VIDEO OOF CLASSIFICATION REPORT (MEAN PROBABILITY):
                 precision    recall  f1-score   support

          ALERT       0.46      0.50      0.48        12
SLIGHTLY_DROWSY       0.31      0.33      0.32        12
  HIGHLY_DROWSY       0.50      0.42      0.45        12

       accuracy                           0.42        36
      macro avg       0.42      0.42      0.42        36
   weighted avg       0.42      0.42      0.42        36
```

## 4. V1 (17 Features, 704 Windows) vs V2.1 (13 Calibration-Independent Features, 702 Windows)

- **Split Shift Check**: Exact V1 participant fold match = `False`
  - V1 Folds: `[['04', '06', '11'], ['01', '07', '12'], ['08', '10'], ['03', '05'], ['02', '09']]`
  - V2.1 Primary Folds: `[['05', '06', '11'], ['01', '04', '12'], ['02', '03'], ['08', '10'], ['07', '09']]`
- **Window Diff**: `01_10` (20 -> 19) and `07_0` (20 -> 19) due to 15 FPS stride boundary alignment in V2.1.

| Model | Setting | Win Acc | Win Macro F1 | Win HD Recall | Vid Acc (Prob) | Vid Macro F1 (Prob) | Vid HD Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | V1 Baseline (17 feat, 704 win) | 0.4403 | 0.4409 | 0.4199 | 0.4722 | 0.4735 | 0.5000 |
| `logistic_regression` | V2.1 Primary SGKF Split (13 feat, 702 win) | 0.3362 | 0.3299 | 0.3826 | 0.2778 | 0.2703 | 0.3333 |
| `logistic_regression` | V2.1 Matched V1 Participant Folds (13 feat, 702 win) | 0.3647 | 0.3509 | 0.4565 | 0.3889 | 0.3704 | 0.5000 |
| `random_forest` | V1 Baseline (17 feat, 704 win) | 0.3409 | 0.3328 | 0.1991 | 0.4167 | 0.3956 | 0.1667 |
| `random_forest` | V2.1 Primary SGKF Split (13 feat, 702 win) | 0.3205 | 0.3210 | 0.2913 | 0.4167 | 0.4182 | 0.4167 |
| `random_forest` | V2.1 Matched V1 Participant Folds (13 feat, 702 win) | 0.3604 | 0.3604 | 0.2957 | 0.4167 | 0.4181 | 0.3333 |

## 5. Held-Out Permutation Importance & LR Standardized Coefficients
> Interpret as statistical associations in 12 UTA-RLDD Fold1 participants, NOT causal effects.

### `logistic_regression` — Held-Out Fold Permutation Importance (5-Fold Mean ± Std)
| Rank | Feature | Macro F1 Drop (Mean ± Std) | Balanced Acc Drop (Mean ± Std) |
|---:|---|---:|---:|
| 1 | `ear_std` | +0.0141 ± 0.0216 | +0.0262 ± 0.0182 |
| 2 | `ear_p90` | +0.0102 ± 0.0326 | +0.0096 ± 0.0386 |
| 3 | `ear_iqr` | +0.0064 ± 0.0174 | +0.0089 ± 0.0137 |
| 4 | `right_ear` | +0.0054 ± 0.0515 | +0.0107 ± 0.0482 |
| 5 | `missing_face_percentage` | +0.0021 ± 0.0065 | +0.0021 ± 0.0056 |
| 6 | `mar_std` | +0.0015 ± 0.0097 | +0.0043 ± 0.0141 |
| 7 | `measurement_coverage_ratio` | +0.0015 ± 0.0070 | +0.0030 ± 0.0077 |
| 8 | `pitch_std` | -0.0034 ± 0.0073 | -0.0057 ± 0.0096 |
| 9 | `ear_p10_to_p90_ratio` | -0.0038 ± 0.0575 | -0.0029 ± 0.0715 |
| 10 | `ear_p10` | -0.0094 ± 0.0211 | -0.0126 ± 0.0369 |
| 11 | `avg_mar` | -0.0138 ± 0.0430 | -0.0117 ± 0.0466 |
| 12 | `avg_ear` | -0.0284 ± 0.0868 | -0.0162 ± 0.0765 |
| 13 | `left_ear` | -0.0571 ± 0.0938 | -0.0554 ± 0.0977 |

### `logistic_regression` — 5-Fold Averaged Standardized Coefficients (z-score units)
| Feature | Mean |Coef| (Mean ± Std) | ALERT Mean | SLIGHTLY_DROWSY Mean | HIGHLY_DROWSY Mean |
|---|---:|---:|---:|---:|
| `ear_std` | 0.7513 ± 0.2034 | -1.1269 | +0.6723 | +0.4546 |
| `left_ear` | 0.7321 ± 0.3693 | +0.6807 | -0.8213 | +0.1406 |
| `ear_p10` | 0.4637 ± 0.3443 | -0.2746 | +0.0370 | +0.2375 |
| `right_ear` | 0.4617 ± 0.2510 | -0.0479 | +0.4426 | -0.3947 |
| `avg_mar` | 0.3964 ± 0.1970 | -0.3518 | +0.4441 | -0.0923 |
| `ear_p90` | 0.3478 ± 0.1376 | +0.0379 | +0.4309 | -0.4689 |
| `mar_std` | 0.3103 ± 0.1608 | -0.0103 | -0.2349 | +0.2452 |
| `avg_ear` | 0.2828 ± 0.0677 | +0.3214 | -0.1989 | -0.1224 |
| `ear_iqr` | 0.2713 ± 0.1190 | +0.1826 | -0.3014 | +0.1188 |
| `ear_p10_to_p90_ratio` | 0.2556 ± 0.1105 | +0.1729 | +0.2043 | -0.3772 |
| `missing_face_percentage` | 0.1874 ± 0.0749 | -0.1616 | +0.2811 | -0.1195 |
| `measurement_coverage_ratio` | 0.1323 ± 0.0473 | +0.1510 | +0.0057 | -0.1567 |
| `pitch_std` | 0.0929 ± 0.0500 | +0.1237 | -0.0084 | -0.1153 |

### `random_forest` — Held-Out Fold Permutation Importance (5-Fold Mean ± Std)
| Rank | Feature | Macro F1 Drop (Mean ± Std) | Balanced Acc Drop (Mean ± Std) |
|---:|---|---:|---:|
| 1 | `ear_p90` | +0.0122 ± 0.0149 | +0.0105 ± 0.0149 |
| 2 | `avg_ear` | +0.0110 ± 0.0285 | +0.0105 ± 0.0283 |
| 3 | `pitch_std` | +0.0101 ± 0.0160 | +0.0083 ± 0.0120 |
| 4 | `ear_iqr` | +0.0056 ± 0.0056 | +0.0051 ± 0.0055 |
| 5 | `ear_std` | +0.0045 ± 0.0643 | +0.0037 ± 0.0645 |
| 6 | `left_ear` | +0.0024 ± 0.0347 | +0.0024 ± 0.0321 |
| 7 | `measurement_coverage_ratio` | -0.0000 ± 0.0003 | -0.0000 ± 0.0003 |
| 8 | `missing_face_percentage` | -0.0002 ± 0.0002 | -0.0001 ± 0.0002 |
| 9 | `right_ear` | -0.0002 ± 0.0424 | -0.0020 ± 0.0403 |
| 10 | `ear_p10` | -0.0013 ± 0.0313 | -0.0050 ± 0.0249 |
| 11 | `mar_std` | -0.0018 ± 0.0074 | -0.0022 ± 0.0096 |
| 12 | `ear_p10_to_p90_ratio` | -0.0029 ± 0.0093 | -0.0031 ± 0.0098 |
| 13 | `avg_mar` | -0.0372 ± 0.0537 | -0.0404 ± 0.0563 |

### `random_forest` — 5-Fold Averaged Gini Impurity Importance (Contrast with Permutation)
| Gini Rank | Feature | Gini Importance (Mean ± Std) |
|---:|---|---:|
| 1 | `ear_std` | 0.1073 ± 0.0081 |
| 2 | `right_ear` | 0.1062 ± 0.0131 |
| 3 | `avg_mar` | 0.1005 ± 0.0158 |
| 4 | `left_ear` | 0.1003 ± 0.0094 |
| 5 | `ear_p90` | 0.0972 ± 0.0085 |
| 6 | `avg_ear` | 0.0921 ± 0.0065 |
| 7 | `ear_p10` | 0.0913 ± 0.0101 |
| 8 | `ear_p10_to_p90_ratio` | 0.0826 ± 0.0058 |
| 9 | `mar_std` | 0.0820 ± 0.0069 |
| 10 | `ear_iqr` | 0.0748 ± 0.0016 |
| 11 | `pitch_std` | 0.0611 ± 0.0038 |
| 12 | `measurement_coverage_ratio` | 0.0025 ± 0.0005 |
| 13 | `missing_face_percentage` | 0.0022 ± 0.0004 |

## 6. Participant-Level Error Analysis (12 Participants)
- Only n=12 participants (36 videos total); per-participant percentages fluctuate heavily from single videos and must NOT be used for post-hoc tuning.
- **LR Participant Window Acc**: 0.3367 ± 0.1211 (min=0.0968, max=0.5254; top-3 error share=32.83%)
- **RF Participant Window Acc**: 0.3188 ± 0.1106 (min=0.1833, max=0.5345; top-3 error share=29.98%)

| PID | Fold | Win | LR Win Acc | LR HD Rec | LR Vid Hits | RF Win Acc | RF HD Rec | RF Vid Hits | Mean EAR (ALERT / HD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 2 | 58 | 0.362 | 0.684 | 1/3 | 0.362 | 0.421 | 2/3 | 0.161 / 0.154 |
| 02 | 3 | 60 | 0.367 | 0.350 | 1/3 | 0.183 | 0.050 | 1/3 | 0.159 / 0.155 |
| 03 | 3 | 63 | 0.222 | 0.200 | 0/3 | 0.286 | 0.000 | 1/3 | 0.168 / 0.313 |
| 04 | 2 | 60 | 0.417 | 0.150 | 1/3 | 0.200 | 0.150 | 1/3 | 0.489 / 0.171 |
| 05 | 1 | 60 | 0.483 | 0.650 | 2/3 | 0.433 | 0.400 | 2/3 | 0.181 / 0.162 |
| 06 | 1 | 48 | 0.271 | 0.143 | 0/3 | 0.188 | 0.000 | 1/3 | 0.482 / 0.467 |
| 07 | 5 | 59 | 0.407 | 0.950 | 1/3 | 0.407 | 1.000 | 1/3 | 0.146 / 0.143 |
| 08 | 4 | 59 | 0.525 | 0.842 | 2/3 | 0.373 | 0.684 | 2/3 | 0.189 / 0.153 |
| 09 | 5 | 62 | 0.097 | 0.182 | 0/3 | 0.258 | 0.545 | 1/3 | 0.167 / 0.173 |
| 10 | 4 | 58 | 0.362 | 0.300 | 1/3 | 0.534 | 0.100 | 2/3 | 0.144 / 0.134 |
| 11 | 1 | 61 | 0.213 | 0.000 | 0/3 | 0.361 | 0.000 | 1/3 | 0.543 / 0.493 |
| 12 | 2 | 54 | 0.315 | 0.062 | 1/3 | 0.241 | 0.000 | 0/3 | 0.545 / 0.436 |

## 7. SHA-256 Verification Summary
- **Protected Pre-Existing Files Verified**: 14
- **New Phase 4.1.5 Experimental Artifacts Hashed**: 12

## 8. Recommendation Before Next Step
- Hold live integration (`MonitoringService`) and hyperparameter tuning pending human review of V2.1 performance, error structure, and uncalibrated baseline limitations.
