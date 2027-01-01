# Recorded Evidence

Generated: 2026-12-03T11:28:32+00:00

Every value below was read from the development SQLite database after real
preprocessing, training, evaluation and prediction runs. The dataset is the
deterministic **synthetic demo dataset**, so these numbers demonstrate that the
pipeline works; they are not real-world fraud performance estimates.

## Datasets

| ID | Name | Rows | Columns | Synthetic | Status |
|---|---|---|---|---|---|
| 1 | Synthetic e-commerce fraud demo (not Kaggle) | 900 | 16 | yes | Processed |

## Preprocessing

- Dataset 1: 900 rows in, 900 rows kept; train 630, validation 135, test 135; split report {'train': 630, 'validation': 135, 'test': 135}.

## Experiments (held-out test metrics after validation-only thresholding)

| ID | Scenario | Model | Status | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tabular | Random Forest | Completed | 0.25 | 0.785185 | 0.404255 | 0.95 | 0.567164 | 0.886522 | 0.506152 |
| 2 | gnn | GraphSAGE | Completed | 0.51 | 0.837037 | 0.472222 | 0.85 | 0.607143 | 0.881304 | 0.546814 |
| 3 | hybrid | Random Forest | Completed | 0.17 | 0.755556 | 0.367347 | 0.9 | 0.521739 | 0.861304 | 0.418769 |

## Separate test evaluations

| ID | Experiment | Split | Status | Samples | Threshold | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| 1 | 1 | test | Completed | 135 | 0.25 | 0.567164 | 0.785185 |
| 2 | 2 | test | Completed | 135 | 0.51 | 0.607143 | 0.837037 |
| 3 | 3 | test | Completed | 135 | 0.17 | 0.521739 | 0.755556 |

## Stored predictions

Total stored predictions: **40**.

| ID | Transaction | Scenario | Probability | Label | Risk | Explanation | Graph nodes | Graph edges |
|---|---|---|---|---|---|---|---|---|
| 1 | TXN-DEMO-TABULAR-01 | tabular | 0.043351 | Legitimate | Low | shap_tree | 0 | 0 |
| 2 | TXN-DEMO-TABULAR-02 | tabular | 0.947238 | Fraud | High | shap_tree | 0 | 0 |
| 3 | TXN-DEMO-TABULAR-03 | tabular | 0.370905 | Fraud | High | shap_tree | 0 | 0 |
| 4 | TXN-DEMO-TABULAR-04 | tabular | 0.043428 | Legitimate | Low | shap_tree | 0 | 0 |
| 5 | TXN-DEMO-TABULAR-05 | tabular | 0.876726 | Fraud | High | shap_tree | 0 | 0 |
| 6 | TXN-DEMO-GNN-01 | gnn | 0.319062 | Legitimate | Low | graph_neighbourhood | 90 | 136 |
| 7 | TXN-DEMO-GNN-02 | gnn | 0.755609 | Fraud | High | graph_neighbourhood | 90 | 134 |
| 8 | TXN-DEMO-GNN-03 | gnn | 0.498664 | Legitimate | Review | graph_neighbourhood | 90 | 130 |
| 9 | TXN-DEMO-GNN-04 | gnn | 0.270251 | Legitimate | Low | graph_neighbourhood | 90 | 126 |
| 10 | TXN-DEMO-GNN-05 | gnn | 0.656818 | Fraud | High | graph_neighbourhood | 90 | 128 |
| 11 | TXN-DEMO-HYBRID-01 | hybrid | 0.053993 | Legitimate | Low | shap_tree | 90 | 136 |
| 12 | TXN-DEMO-HYBRID-02 | hybrid | 0.89507 | Fraud | High | shap_tree | 90 | 134 |
| 13 | TXN-DEMO-HYBRID-03 | hybrid | 0.700456 | Fraud | High | shap_tree | 90 | 130 |
| 14 | TXN-DEMO-HYBRID-04 | hybrid | 0.01521 | Legitimate | Low | shap_tree | 90 | 126 |
| 15 | TXN-DEMO-HYBRID-05 | hybrid | 0.877297 | Fraud | High | shap_tree | 90 | 128 |
| 16 | TXN-100000 | hybrid | 0.073533 | Legitimate | Low | shap_tree | 90 | 120 |
| 17 | TXN-100001 | hybrid | 0.053416 | Legitimate | Low | shap_tree | 90 | 110 |
| 18 | TXN-100002 | hybrid | 0.643503 | Fraud | High | shap_tree | 90 | 122 |
| 19 | TXN-100003 | hybrid | 0.067538 | Legitimate | Low | shap_tree | 90 | 130 |
| 20 | TXN-100004 | hybrid | 0.125463 | Legitimate | Low | shap_tree | 90 | 104 |
| 21 | TXN-100005 | hybrid | 0.12744 | Legitimate | Low | shap_tree | 90 | 102 |
| 22 | TXN-100006 | hybrid | 0.465307 | Fraud | High | shap_tree | 90 | 128 |
| 23 | TXN-100007 | hybrid | 0.012226 | Legitimate | Low | shap_tree | 90 | 128 |
| 24 | TXN-100008 | hybrid | 0.013007 | Legitimate | Low | shap_tree | 90 | 130 |
| 25 | TXN-100009 | hybrid | 0.159739 | Legitimate | Low | shap_tree | 90 | 114 |
| 26 | TXN-100010 | hybrid | 0.013351 | Legitimate | Low | shap_tree | 90 | 140 |
| 27 | TXN-100011 | hybrid | 0.880886 | Fraud | High | shap_tree | 90 | 126 |
| 28 | TXN-100012 | hybrid | 0.436243 | Fraud | High | shap_tree | 90 | 126 |
| 29 | TXN-100013 | hybrid | 0.003517 | Legitimate | Low | shap_tree | 90 | 134 |
| 30 | TXN-100014 | hybrid | 0.453575 | Fraud | High | shap_tree | 90 | 110 |
| 31 | TXN-100015 | hybrid | 0.005821 | Legitimate | Low | shap_tree | 90 | 140 |
| 32 | TXN-100016 | hybrid | 0.010582 | Legitimate | Low | shap_tree | 90 | 100 |
| 33 | TXN-100017 | hybrid | 0.025219 | Legitimate | Low | shap_tree | 90 | 130 |
| 34 | TXN-100018 | hybrid | 0.960706 | Fraud | High | shap_tree | 90 | 120 |
| 35 | TXN-100019 | hybrid | 0.054138 | Legitimate | Low | shap_tree | 90 | 126 |
| 36 | TXN-100020 | hybrid | 0.031014 | Legitimate | Low | shap_tree | 90 | 128 |
| 37 | TXN-100021 | hybrid | 0.98363 | Fraud | High | shap_tree | 90 | 118 |
| 38 | TXN-100022 | hybrid | 0.043387 | Legitimate | Low | shap_tree | 90 | 126 |
| 39 | TXN-100023 | hybrid | 0.15154 | Legitimate | Low | shap_tree | 90 | 132 |
| 40 | TXN-100024 | hybrid | 0.076728 | Legitimate | Low | shap_tree | 90 | 130 |

## Batch jobs

- Job 1: Completed, 25/25 rows, 0 failed, results stored: yes.

Machine-readable copy: `evidence/evidence.json`.
