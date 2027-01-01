# JSON API

Base prefix: `/api/project-6/fraudshield`

Responses use one envelope:

```json
{ "ok": true, "data": {} }
{ "ok": false, "error": "Human-readable reason" }
```

Every endpoint requires an authenticated session. Admin-only endpoints return `403` for analysts. State-changing calls require the CSRF token in the `X-CSRFToken` header; the token is rendered into the page as `<meta name="csrf-token">` and is read by `window.FS`.

## Shared

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and app version. |
| GET | `/stats` | Role-appropriate KPI summary. |
| GET | `/experiments` | Completed experiments visible to the caller. |
| GET | `/metrics/<experiment_id>` | Stored metrics, confusion matrix, curves and threshold report. |
| GET | `/thresholds/<experiment_id>` | Threshold frontier for charting. |
| GET | `/datasets/<dataset_id>/preview?page=&per_page=` | Paged dataset preview. |

## Prediction

| Method | Path | Body / notes |
|---|---|---|
| POST | `/predict` | Transaction fields plus optional `experiment_id`. Returns label, probability, threshold, risk, explanation, graph. |
| GET | `/predictions` | Caller's predictions; admin may filter by user. |
| GET | `/predictions/<id>` | One stored prediction; ownership enforced. |
| GET | `/predictions/<id>/graph` | Stored graph payload for the explorer. |
| GET | `/predictions/<id>/explain` | Stored explanation payload. |
| POST | `/batch` | Multipart CSV. Creates a `BatchJob`, starts background scoring. |
| GET | `/batch/<job_id>` | Progress, counts, error. |
| GET | `/batch/<job_id>/download` | Scored CSV. |

## Admin only

| Method | Path | Purpose |
|---|---|---|
| GET | `/admin/models` | All experiments with artifact and status detail. |
| POST | `/admin/train` | Queue a training run. Validates scenario/model/preprocessing. |
| POST | `/admin/test` | Queue a separate held-out evaluation. |
| POST | `/admin/preprocess` | Queue preprocessing for a dataset. |
| GET | `/admin/experiments/<id>/status` | Poll training status and log tail. |
| GET | `/admin/preprocessing/<id>/status` | Poll preprocessing status. |
| GET | `/admin/evaluations/<id>/status` | Poll evaluation status. |
| POST | `/admin/models/<id>/activate` | Make an experiment the active scorer. |
| GET | `/admin/users` | User directory. |
| GET | `/admin/predictions` | Cross-analyst prediction history. |
| GET | `/admin/audit` | Audit log. |

## Validation and security

- Uploads: extension `.csv`, size limit from `MAX_CONTENT_LENGTH`, row limit from `MAX_DATASET_ROWS`, required headers, encoding fallback.
- Prediction: server re-validates numeric ranges and required fields; the browser is never trusted.
- Training: scenario and model are allow-listed, and the preprocessing run must belong to the dataset.
- Every denied authorisation attempt is written to `audit_logs`.
- Error handlers return JSON for API paths and HTML for pages.
