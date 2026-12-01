# SLEEPWATCH AI — UTA-RLDD Fold1 Grouped CV Model Comparison

## Protocol & Scope
- **Dataset**: UTA-RLDD (`fold1_v1`)
- **Windows**: 704 | **Videos (`session_id`)**: 36 | **Participants**: 12
- **CV Strategy**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (5 participant-disjoint folds, zero participant overlap)
- **Features**: 17 core features (excluded 5 missing baseline-relative features; zero-filled `avg_blink_duration_ms=0.0` on 464 `blink_count==0` windows)
- **Scope Caveat**: Only Fold1 (12 participants, 36 videos) is present in this dataset; cross-validation splits participants within Fold1 rather than across official UTA-RLDD Folds 1-5.

## 1. Fold-Level CV Summary (Mean ± Std across 5 Folds)

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.4306 ± 0.0871 | 0.4324 ± 0.0885 | 0.4237 ± 0.1881 | 0.4324 ± 0.0885 | 0.4002 ± 0.1231 |
| `random_forest` | 0.3392 ± 0.0399 | 0.3390 ± 0.0411 | 0.3441 ± 0.0840 | 0.3390 ± 0.0411 | 0.3047 ± 0.0472 |

## 2. Out-of-Fold Window-Level Metrics (Diagnostic — 704 Windows)

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.4403 | 0.4397 | 0.4561 | 0.4397 | 0.4409 |
| `random_forest` | 0.3409 | 0.3401 | 0.3419 | 0.3401 | 0.3328 |

## 3. Out-of-Fold Video-Level Metrics (`session_id` — 36 Videos)

### Mean Predicted Probability Aggregation (Primary)

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.4722 | 0.4722 | 0.4852 | 0.4722 | 0.4735 |
| `random_forest` | 0.4167 | 0.4167 | 0.4228 | 0.4167 | 0.3956 |

### Majority-Vote Aggregation (Secondary Check)

| Model | Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.5000 | 0.5000 | 0.5139 | 0.5000 | 0.4960 |
| `random_forest` | 0.3889 | 0.3889 | 0.3652 | 0.3889 | 0.3590 |

## 4. Diagnostic Reference: Phase 3 RuleClassifier (Window Level)
- Accuracy: `0.3608` | Balanced Accuracy: `0.3627` | Macro F1: `0.2887`
- `POSSIBLE_SLEEP` raw window count: `441` (mapped to `HIGHLY_DROWSY` for 3-class comparison)
