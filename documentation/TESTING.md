# Testing FraudShield

All tests run against a fresh in-memory SQLite database created from the real application factory, so no production data or network access is touched. Demo accounts are provisioned by the `testing` configuration.

## Running the suite

```powershell
python -m pytest -q
```

Recorded result in this workspace: **29 passed**.

## What is covered

| Area | Test file | Checks |
|---|---|---|
| Public pages | `tests/test_public_and_auth.py` | Landing, project hub, docs, methodology, login, register all render; custom 404; protected routes redirect anonymous users. |
| Authentication | `tests/test_public_and_auth.py` | Wrong password rejected with 401; role-based redirect after login; registration validation; account creation; disabled accounts rejected; logout clears session. |
| CSRF | `tests/test_public_and_auth.py` | State-changing API call without `X-CSRFToken` is rejected with the explicit CSRF error. |
| RBAC | `tests/test_rbac.py` | All 13 admin routes render for an admin; all 5 user routes render for a user; users get 403 on admin routes; admin may open user routes; admin-only API rejects users; unauthenticated API returns 401. |
| Ownership | `tests/test_rbac.py` | Analyst cannot open another user's prediction page or API record; admin can view any prediction. |
| Upload | `tests/test_dataset_api.py` | Real multipart CSV upload, row count, validation report, preview pagination and columns; non-CSV rejected; CSV template download. |
| Schema | `tests/test_ml_units.py` | Kaggle-style header detection; missing required columns rejected; generated frame accepted; stateless feature engineering; ID preservation. |
| Splits | `tests/test_ml_units.py` | Train/validation/test counts are disjoint and sum to the processed rows; transformer fits and produces finite matrices. |
| Graph | `tests/test_ml_units.py` | One transaction node per row, entity nodes present, real edges, entity schema counts, k-hop subgraph statistics. |
| Threshold | `tests/test_ml_units.py` | Threshold search stays inside the configured range, reports a frontier, and respects the precision floor flag. |
| Metrics | `tests/test_ml_units.py` | Confusion matrix, TP/TN/FP/FN, accuracy, ROC and PR curves are internally consistent. |
| Training | `tests/test_pipeline_smoke.py` | Full tabular training run writes metrics, confusion matrix, ROC/PR curves, model artifact and `meta.json`; resampling is marked `train_only`. |

## Threshold and leakage assertions

- The threshold optimiser is only called with validation probabilities in `app/ml/pipeline.py`.
- Test labels are not passed to the optimiser; they are used only after the threshold is frozen.
- `prepare_processed_frame` records the actual split counts, and the split test asserts they sum to the processed row count.
- GNN loss and evaluation mask transaction nodes only; entity nodes have no label.

## Manual verification checklist

Completed against the populated development database:

1. Demo admin login and all admin sidebar pages return 200.
2. Demo analyst login and all user sidebar pages return 200.
3. Preprocessing completed with real split counts and schema report.
4. Tabular, GraphSAGE and Hybrid training completed; metrics stored.
5. Separate test evaluations completed for all three experiments.
6. Fifteen single predictions created through the real JSON API across the three scenarios.
7. Prediction detail pages render explanation payloads; graph predictions open the vis-network explorer.
8. Batch CSV flow exercised through the API and download endpoints.
9. CSV template and dataset downloads return real CSV bytes.
10. Invalid/foreign prediction IDs return 403/404 rather than data.
