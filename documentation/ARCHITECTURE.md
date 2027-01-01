# Architecture

## Request flow

```text
Browser
  └─ Flask app factory (app/__init__.py)
       ├─ Public blueprint  (app/main.py)        landing, hub, docs, methodology
       ├─ Auth blueprint    (app/auth.py)        shared login / register / logout
       ├─ Admin blueprint   (app/admin.py)       role-guarded workspace
       ├─ User blueprint    (app/user.py)        authenticated analyst workspace
       └─ API blueprint     (app/api.py)         JSON, CSRF-protected writes
            └─ services.py                       uploads, jobs, analytics
                 └─ ml/                          preprocessing → training → evaluation
                      └─ SQLite via SQLAlchemy
```

## Identity and authorisation

- One `User` table backs both roles; `role` is `admin` or `user`.
- `app/decorators.py` provides `admin_required` and `login_required`; both run on the server before any view body.
- API requests that are unauthenticated receive `401 JSON`; HTML routes redirect to login.
- Ownership is re-checked per record in `app/user.py` and `app/api.py`; a foreign ID returns 403 and writes an audit entry.
- CSRF is enforced by Flask-WTF for form posts and by `X-CSRFToken` for JSON writes, via a `before_request` hook.

## Data lifecycle

1. **Upload** (`admin.upload` → `services.save_dataset`)
   - Validates extension, size, encoding, row count and required headers.
   - Stores the file under `uploads/`, creates a `Dataset`, records the validation report.
2. **Preprocessing** (`services.start_preprocessing` → `ml.preprocessing`)
   - Detects headers and aliases, engineers time/ratio features.
   - Fits the imputer, scaler and one-hot encoder on **training rows only**.
   - Splits train/validation/test, applies SMOTE-ENN to train only, writes a processed CSV and a joblib bundle.
   - Persists schema, split counts, missing counts, feature names, graph config and imbalance report in `report_json`.
3. **Training** (`services.start_training` → `ml.pipeline.run_training`)
   - Scenario `tabular`: engineered features → RF / GB / ANN.
   - Scenario `gnn`: builds a transaction–entity graph, trains the custom GraphSAGE model with a transaction-only mask.
   - Scenario `hybrid`: takes GraphSAGE embeddings, reduces them with PCA, concatenates with tabular features, trains RF / GB / ANN.
   - Chooses the threshold on validation predictions only, freezes it, then scores test rows.
   - Stores metrics, confusion matrix, ROC/PR curves, threshold frontier, loss history, graph schema and model artifacts on the `Experiment`.
4. **Testing** (`services.start_evaluation`)
   - Loads the stored artifact and re-scores the held-out test split, creating a separate `EvaluationRun` so training and test records are auditable independently.
5. **Prediction** (`api.predict` → `ml.inference.predict_single`)
   - Loads the active artifact, builds the same feature row, scores, applies the stored threshold, generates the scenario-appropriate explanation, stores `Prediction` and optional `graph_json`.

## Background jobs

Preprocessing, training, evaluation and batch scoring run in a daemon thread started by `services`. Each job owns a database row with `status`, `progress`, `logs_json`, `error`, and timestamps. The browser polls the matching status endpoint. A job never reports `Completed` unless the worker reached the end of the pipeline; failures are stored with the exception message.

## ML modules

| Module | Responsibility |
|---|---|
| `ml/schema.py` | Header detection, accepted aliases, feature engineering, validation |
| `ml/preprocessing.py` | Train-only fitting, splits, SMOTE-ENN, persisted bundle |
| `ml/evaluation.py` | Threshold search, metrics, confusion matrix, ROC/PR |
| `ml/graph_builder.py` | Transaction–entity graph, k-hop subgraph extraction |
| `ml/gnn.py` | Custom SAGEConv, training loop, embeddings |
| `ml/classifiers.py` | RF / GB / ANN factories and fit/predict wrappers |
| `ml/explain.py` | SHAP for trees, occlusion for ANN, graph evidence |
| `ml/pipeline.py` | Scenario orchestration and result schema |
| `ml/inference.py` | Single and batch scoring |

## UI system

- Jinja layouts: `layouts/public.html`, `layouts/auth.html`, `layouts/app.html`.
- Shared macros: `macros/ui.html` (icon, badges, empty state, pagination, demo notice).
- Nine colour editions are sets of CSS custom properties on `data-theme`; semantic tokens (`--bg`, `--surface`, `--ink`, `--accent`, …) are shared.
- `static/js/app.js` exposes `window.FS`: theme persistence, dropdowns, mobile sidebar, tabs, toasts, password tools, dropzones, CSRF-aware fetch helpers, Chart.js helpers, polling, dataset preview.
- Charts use the vendored Chart.js build; graphs use the vendored vis-network build. No CDN is required at runtime.

## Database tables

`users`, `roles`, `datasets`, `preprocessing_runs`, `experiments`, `evaluation_runs`, `predictions`, `batch_jobs`, `audit_logs`.

All Project 6 records are additive; shared identity lives in `users`.
