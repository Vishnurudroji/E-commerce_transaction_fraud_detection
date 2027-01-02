# FraudShield — Advanced GNN + ML Hybrid Fraud Detection

**Skip training** • Run `START_V3.bat`, sign in as the local demo administrator and open **Pretrained GraphSAGE**. Try transaction ID `3489068`. [Details](START_HERE.md#quick-start-without-training).

**IEEE-CIS experiment** • See [Windows setup and benchmark](START_HERE.md). Run `START_V3.bat` with Python 3.12, then open **IEEE-CIS comparison** as a local demo administrator. The tracked dataset is already in `data/IEEE_clean.zip`. Use the separate comparison page for this file.

**Project 6** of a unified Flask project shell, built as a real, working application rather than a visual mock-up. FraudShield scores e-commerce transactions with three experiment scenarios, stores the measured results, explains each decision, and exposes the stored transaction–entity graph through an interactive explorer.

> **Scope disclosure.** The workspace supplied for this task did not contain Projects 1–5 or a pre-existing unified six-project application. This repository therefore delivers **Project 6 only**, inside a new unified-style shell (shared auth, roles, database, navigation, themes, error pages, and API). The public project hub reserves the other five slots and labels them as external modules; no missing project was recreated or claimed as preserved.

---

## 1. What is implemented

### Three real experiment scenarios

| Scenario | Model | What it does |
|---|---|---|
| 1. Tabular ML | Random Forest, Gradient Boosting, or ANN | Trains on leakage-aware engineered tabular features only. |
| 2. GraphSAGE | Pure-PyTorch GraphSAGE with a supervised head | Builds a heterogeneous transaction–entity graph from actual rows, then classifies transaction nodes. |
| 3. Hybrid GNN + ML | GraphSAGE embeddings + PCA + Random Forest / Gradient Boosting / ANN | Fuses GNN embeddings with tabular features and trains a classifier on the fused matrix. |

### Honest ML controls

- SMOTE-ENN is applied **only to the training partition**.
- The decision threshold is selected **only on validation predictions** and frozen before test scoring.
- Test labels are used **only after** the threshold is frozen, for the reported metrics.
- Transaction-only masks are used for GNN loss, thresholding, and evaluation; entity nodes never receive a target.
- ANN explanations are occlusion-based local sensitivity and are labelled as **not SHAP**. Tree models use SHAP TreeExplainer. Graph models expose graph-neighbourhood evidence.
- Every metric shown in the UI is read from the database. Nothing is fabricated.

### Admin workspace

Admin Home, Upload Dataset, View Dataset, Preprocessing, Training Dataset, Testing Dataset, View Results, View Graphs, View User Data, View User History Data, View User Predicted Results, plus Model Registry, Audit Trail, and Logout.

- Real CSV upload, validation, searchable preview, dataset download, and CSV template download.
- Background preprocessing and training with persisted status, logs, and polling UI.
- Metric comparison, ROC/PR curves, confusion matrix, threshold frontier, and loss curves.
- Model activation, evaluation runs, cross-analyst history, user status controls, and audit trail.
- Real stored graph schema and per-prediction graph explorer.

### User workspace

User Home, Test / Predict Data, View Results, View Performance Results, View Graphs, and Logout.

- Single transaction scoring with stored probability, threshold, risk band, latency, explanation, and graph.
- Batch CSV scoring with progress polling and download of results/errors.
- Personal history filters and pagination.
- Personal **activity** metrics are shown, but personal accuracy is deliberately **not** invented: user predictions have no verified ground-truth labels. Model-level held-out test metrics are shown separately.

### UI and platform

- Editorial Science design system: Newsreader + Inter, nine colour editions, 268px desktop sidebar, responsive layouts.
- Shared Jinja macros, inline SVG icon sprite, accessible focus states, skip link, ARIA labels.
- Server-side RBAC on every Admin route and ownership checks on personal records.
- CSRF protection on state-changing requests, file type/size validation, security headers, audit logging.
- SQLite by default; optional `FRAUDSHIELD_DATABASE_URL`.

### Clearly labelled synthetic demo data

The seeded dataset is **deterministic synthetic data**, not Kaggle and not research evidence. The UI labels it as synthetic wherever it is used. Training is never auto-started; every run must be explicitly started by an administrator.

---

## 2. Technology

- Python 3.12, Flask 3.1, Flask-Login, Flask-SQLAlchemy, Flask-WTF
- SQLite (single-node default)
- scikit-learn, imbalanced-learn, pandas, NumPy
- PyTorch (CPU in this workspace) with a hand-written SAGEConv implementation
- SHAP for tree explanations
- Chart.js 4.4.7 and vis-network 9.1.9, vendored locally
- pytest

PyTorch Geometric is intentionally not required. The GraphSAGE layer is implemented directly in PyTorch so the project runs on a plain CPU environment; this is documented as an alternative to PyG, not as a reproduction of a specific paper.

---

## 3. Project structure

```text
FraudShield/
  app/
    __init__.py          app factory, nav, themes, filters, error handlers, CLI
    auth.py              shared login/register/logout
    admin.py             admin workspace routes
    user.py              analyst workspace routes
    api.py               JSON API, prediction, batch jobs
    services.py          uploads, background workers, analytics
    demo_data.py         deterministic synthetic demo generator
    decorators.py        role guards
    ml/
      schema.py          header detection and feature engineering
      preprocessing.py   train-only fitting, splits, SMOTE-ENN
      evaluation.py      threshold search, metrics, ROC/PR
      graph_builder.py   transaction–entity graph
      gnn.py             pure-PyTorch GraphSAGE
      classifiers.py     RF / GB / ANN
      explain.py         SHAP, occlusion sensitivity, graph evidence
      pipeline.py        three-scenario orchestration
      inference.py       single and batch inference
    templates/           public, auth, admin, user, partials, errors
    static/
      css/fraudshield.css
      js/app.js
      vendor/chart.umd.min.js
      vendor/vis-network.min.js
  config.py
  models.py
  extensions.py
  run.py
  requirements.txt
  pytest.ini
  tests/
  documentation/
  evidence/
  UML/
```

---

## 4. Setup

```powershell
cd C:\Users\gouse\OneDrive\Desktop\FraudShield
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create `.env` from `.env.example`. For local evaluation only:

```dotenv
FRAUDSHIELD_CONFIG=development
FRAUDSHIELD_SECRET_KEY=local-dev-only-change-me-6f4c1b2a9e8d
ENABLE_DEMO_ACCOUNTS=true
```

Demo accounts are opt-in. Production refuses to boot with the development secret or with demo accounts enabled.

### Demo credentials (only when `ENABLE_DEMO_ACCOUNTS=true`)

| Role | Email | Password |
|---|---|---|
| Administrator | `admin@fraudshield.demo` | `DemoAdmin@123` |
| Analyst / User | `user@fraudshield.demo` | `DemoUser@123` |

The login page only displays these credentials when the flag is enabled.

---

## 5. Run

```powershell
python run.py
```

Open <http://127.0.0.1:5000/project-6/fraudshield/>.

1. Sign in as the administrator.
2. Upload a CSV or use the seeded synthetic demo dataset.
3. Run **Preprocessing**.
4. Train one or more scenarios under **Training Dataset**.
5. Run **Testing Dataset** to create a separate evaluation record.
6. Inspect **View Results**, **View Graphs**, and the model registry.
7. Sign in as the analyst to score transactions and explore stored graphs.

### Seed only demo users and the synthetic dataset

```powershell
flask --app run.py seed-demo
```

### Create a non-demo administrator

```powershell
$env:FRAUDSHIELD_ADMIN_EMAIL="admin@yourorg.example"
$env:FRAUDSHIELD_ADMIN_PASSWORD="<strong-password>"
flask --app run.py create-admin
```

The current local database was populated by explicitly starting preprocessing, three training runs, three test evaluations, 15 single predictions, and one 25-row batch job. The resulting metrics are **measured on the synthetic demo split**, not on real transactions.

---

## 6. Routes

### Public

- `/` and `/project-6/fraudshield/` — landing page
- `/project-6/fraudshield/projects` — project hub
- `/project-6/fraudshield/docs` — documentation
- `/project-6/fraudshield/methodology` — methodology
- `/login`, `/register`

### Admin (role required)

`/project-6/fraudshield/admin` and sub-paths for `upload`, `datasets`, `preprocessing`, `training`, `testing`, `results`, `graphs`, `users`, `history`, `user-predictions`, `models`, `audit`, `predictions/<id>`, `predictions/<id>/graph`.

### User (login required)

`/project-6/fraudshield/user` and sub-paths for `predict`, `results`, `performance`, `graphs`, `predictions/<id>`, `predictions/<id>/graph`.

### API

Prefix `/api/project-6/fraudshield`: health, stats, experiments, datasets/preview, preprocess, train, test, metrics, thresholds, predict, predictions, graph, explain, batch, admin audit/users/predictions. State-changing calls require the `X-CSRFToken` header.

---

## 7. Tests

```powershell
python -m pytest -q
```

Recorded result: **29 passed**. Coverage includes public pages, custom 404, authentication, registration validation, role separation, cross-user ownership denial, disabled-account rejection, CSRF enforcement, dataset upload/validation/preview, CSV template download, schema detection, feature engineering, train/validation/test isolation, graph construction, threshold optimisation, non-negative metric bounds, metric consistency, and a real tabular training smoke test.

See `documentation/TESTING.md` and `evidence/` for the recorded run.

---

## 8. Known limitations

See `documentation/LIMITATIONS.md` for the full list. The most important:

1. **Projects 1–5 are not present** in the supplied workspace; only Project 6 is implemented.
2. **The demo dataset is synthetic**, so its metrics illustrate correctness of the pipeline, not real-world fraud performance.
3. The local sample is small (900 rows), which makes some splits and minority-class estimates unstable.
4. SQLite and Flask background threads are appropriate for a single-node evaluation, not a production deployment.
5. Graph edges are computed from shared entity values and optional PCA-space similarity; they are associative evidence, not proof of fraud.
6. User-level accuracy is not calculated because stored predictions have no verified outcomes.
7. The GraphSAGE implementation is a compact, custom PyTorch implementation, not PyTorch Geometric and not a paper reproduction.

---

## 9. Responsible use

FraudShield is decision support. A high probability is not proof of fraud, and a low probability is not a guarantee of legitimacy. Do not use the synthetic demo outputs to make decisions about real customers.
