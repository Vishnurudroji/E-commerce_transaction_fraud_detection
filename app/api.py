"""JSON API for FraudShield.

Every state-changing endpoint enforces the authenticated role on the server.
Admin-only routes are never protected by the frontend alone.
"""
from __future__ import annotations

import csv
import io
import json
import math
import threading
import time
import traceback
import uuid
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request, send_file
from flask_login import current_user
from sqlalchemy import or_

from extensions import db
from models import (
    AuditLog,
    BatchJob,
    Dataset,
    EvaluationRun,
    Experiment,
    Prediction,
    PreprocessingRun,
    User,
    record_audit,
)
from .decorators import admin_required, login_required
from .ml.explain import graph_evidence
from .ml.inference import predict_single
from .ml.schema import detect_schema, validate_dataframe
from .services import (
    allowed_file,
    dashboard_stats,
    safe_csv_read,
    start_evaluation,
    start_preprocessing,
    start_training,
    user_stats,
)

api_bp = Blueprint("api", __name__, url_prefix="/api/project-6/fraudshield")

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque] = defaultdict(deque)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (datetime,)):
        return value.isoformat(timespec="seconds") + "Z"
    return value


def ok(data=None, **extra):
    payload = {"ok": True}
    if data is not None:
        payload["data"] = _jsonable(data)
    payload.update(_jsonable(extra))
    return jsonify(payload)


def fail(message: str, status: int = 400, **extra):
    payload = {"ok": False, "error": message}
    payload.update(_jsonable(extra))
    return jsonify(payload), status


def _rate_limit(key: str, limit: int = 60, window: int = 60) -> bool:
    now = time.time()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[key]
        while bucket and bucket[0] < now - window:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(now)
    return True


def _experiment_payload(experiment: Experiment) -> dict:
    payload = experiment.to_dict()
    payload["dataset_rows"] = experiment.dataset.row_count if experiment.dataset else None
    payload["dataset_synthetic"] = bool(experiment.dataset.is_synthetic) if experiment.dataset else False
    return payload


@api_bp.get("/health")
def health():
    return ok(
        {
            "status": "healthy",
            "app": current_app.config.get("APP_NAME"),
            "version": current_app.config.get("APP_VERSION"),
            "database": "ok",
            "models": Experiment.query.filter_by(status="Completed").count(),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    )


@api_bp.get("/stats")
def stats():
    return ok(dashboard_stats())


@api_bp.get("/experiments")
@login_required
def experiments():
    rows = Experiment.query.order_by(Experiment.created_at.desc()).all()
    return ok([_experiment_payload(e) for e in rows])


@api_bp.get("/experiments/<int:experiment_id>")
@login_required
def experiment_detail(experiment_id: int):
    experiment = Experiment.query.get_or_404(experiment_id)
    return ok(_experiment_payload(experiment))


@api_bp.get("/datasets")
@login_required
def datasets():
    if not current_user.is_admin:
        return fail("Administrator access required.", 403)
    rows = Dataset.query.filter(Dataset.status != "Benchmark").order_by(Dataset.created_at.desc()).all()
    return ok([d.to_dict() for d in rows])


@api_bp.get("/datasets/<int:dataset_id>/preview")
@login_required
def dataset_preview(dataset_id: int):
    if not current_user.is_admin:
        return fail("Administrator access required.", 403)
    dataset = Dataset.query.get_or_404(dataset_id)
    page = max(1, request.args.get("page", 1, type=int))
    per_page = min(100, max(5, request.args.get("per_page", 20, type=int)))
    search = (request.args.get("search") or "").strip().lower()
    sort = request.args.get("sort") or ""
    direction = request.args.get("direction", "asc")
    try:
        frame = safe_csv_read(dataset.file_path)
    except Exception:
        return fail("The dataset file could not be read.", 500)
    if search:
        mask = frame.astype(str).apply(lambda col: col.str.lower().str.contains(search, na=False)).any(axis=1)
        frame = frame.loc[mask]
    if sort and sort in frame.columns:
        frame = frame.sort_values(sort, ascending=direction != "desc", kind="mergesort")
    total = len(frame)
    start = (page - 1) * per_page
    page_frame = frame.iloc[start : start + per_page]
    return ok(
        {
            "dataset": dataset.to_dict(),
            "columns": [str(c) for c in frame.columns],
            "rows": json.loads(page_frame.to_json(orient="records", date_format="iso")),
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": max(1, math.ceil(total / per_page)),
        }
    )


@api_bp.post("/admin/preprocess")
@admin_required
def preprocess_start():
    payload = request.get_json(silent=True) or request.form.to_dict()
    dataset = Dataset.query.get(int(payload.get("dataset_id", 0)))
    if not dataset or dataset.status == "Benchmark":
        return fail("Dataset not found.", 404)
    config = {
        "validation_size": float(payload.get("validation_size", 0.15)),
        "test_size": float(payload.get("test_size", 0.15)),
        "drop_duplicates": bool(payload.get("drop_duplicates", True)),
        "max_categories": int(payload.get("max_categories", 25)),
        "random_seed": int(payload.get("random_seed", 42)),
        "imbalance": {
            "method": payload.get("imbalance_method", "smote-enn"),
            "sampling_strategy": payload.get("sampling_strategy", "auto"),
        },
        "graph": {
            "knn_edges": bool(payload.get("knn_edges", True)),
            "knn_neighbors": int(payload.get("knn_neighbors", 10)),
            "neighbor_pca_dim": int(payload.get("neighbor_pca_dim", 16)),
            "embedding_dim": int(payload.get("embedding_dim", 32)),
            "seed": int(payload.get("random_seed", 42)),
        },
    }
    run = start_preprocessing(current_app._get_current_object(), dataset, config, current_user)
    return ok({"run_id": run.id, "status": run.status}), 202


@api_bp.get("/preprocessing/<int:run_id>")
@login_required
def preprocessing_status(run_id: int):
    run = PreprocessingRun.query.get_or_404(run_id)
    if not current_user.is_admin:
        return fail("Administrator access required.", 403)
    return ok(run.to_dict())


@api_bp.post("/admin/train")
@admin_required
def train_start():
    payload = request.get_json(silent=True) or request.form.to_dict()
    experiment = None
    try:
        dataset = Dataset.query.get(int(payload.get("dataset_id", 0)))
        prep = PreprocessingRun.query.get(int(payload.get("preprocessing_id", 0)))
        if not dataset or not prep:
            return fail("Dataset and preprocessing run are required.", 400)
        if prep.status != "Completed":
            return fail("The selected preprocessing run is incomplete.", 400)
        scenario = payload.get("scenario", "tabular")
        model_key = "graphsage" if scenario == "gnn" else payload.get("model", "random_forest")
        config = {
            "scenario": scenario,
            "model": model_key,
            "random_seed": int(payload.get("random_seed", 42)),
            "imbalance": {
                "method": payload.get("imbalance_method", "smote-enn"),
                "sampling_strategy": payload.get("sampling_strategy", "auto"),
            },
            "classifier": {
                k: payload.get(k)
                for k in ("n_estimators", "max_depth", "learning_rate", "max_iter", "hidden_layers")
                if payload.get(k) not in (None, "")
            },
            "gnn": {
                "hidden_dim": int(payload.get("hidden_dim", 64)),
                "embedding_dim": int(payload.get("embedding_dim", 32)),
                "dropout": float(payload.get("dropout", 0.2)),
                "learning_rate": float(payload.get("gnn_learning_rate", 0.005)),
                "epochs": int(payload.get("epochs", 80)),
                "patience": int(payload.get("patience", 12)),
                "random_seed": int(payload.get("random_seed", 42)),
            },
            "graph": {
                "knn_edges": bool(payload.get("knn_edges", True)),
                "knn_neighbors": int(payload.get("knn_neighbors", 10)),
                "neighbor_pca_dim": int(payload.get("neighbor_pca_dim", 16)),
                "embedding_dim": int(payload.get("embedding_dim", 32)),
                "pca_embedding_dim": int(payload.get("pca_embedding_dim", 8)),
                "seed": int(payload.get("random_seed", 42)),
            },
            "fusion": {"include_gnn_probability": bool(payload.get("include_gnn_probability", False))},
            "threshold_start": float(payload.get("threshold_start", 0.05)),
            "threshold_stop": float(payload.get("threshold_stop", 0.59)),
            "threshold_step": float(payload.get("threshold_step", 0.01)),
            "minimum_precision": float(payload.get("minimum_precision", 0.20)),
            "threshold_objective": payload.get("threshold_objective", "f1"),
        }
        experiment = start_training(
            current_app._get_current_object(),
            dataset,
            prep,
            config,
            current_user,
            payload.get("name", ""),
        )
        return ok({"experiment_id": experiment.id, "status": experiment.status}), 202
    except Exception as exc:
        current_app.logger.exception("train API failed")
        return fail(f"Could not start training: {type(exc).__name__}: {exc}", 400)


@api_bp.get("/admin/experiments")
@admin_required
def admin_experiments():
    rows = Experiment.query.order_by(Experiment.created_at.desc()).all()
    return ok([_experiment_payload(e) for e in rows])


@api_bp.get("/admin/models")
@admin_required
def admin_models():
    rows = Experiment.query.filter_by(status="Completed").filter(Experiment.artifact_path.isnot(None)).order_by(Experiment.completed_at.desc()).all()
    return ok([_experiment_payload(e) for e in rows])


@api_bp.get("/experiments/<int:experiment_id>/status")
@login_required
def experiment_status(experiment_id: int):
    experiment = Experiment.query.get_or_404(experiment_id)
    return ok(
        {
            "id": experiment.id,
            "status": experiment.status,
            "logs": experiment.log_text or "",
            "error": experiment.error,
            "metrics": experiment.metrics_json,
            "threshold": experiment.threshold,
            "model_version": experiment.model_version,
            "completed_at": experiment.completed_at.isoformat() if experiment.completed_at else None,
        }
    )


@api_bp.post("/admin/test")
@admin_required
def test_start():
    payload = request.get_json(silent=True) or request.form.to_dict()
    experiment = Experiment.query.get(int(payload.get("experiment_id", 0)))
    dataset = Dataset.query.get(int(payload.get("dataset_id", 0)))
    if not experiment or not dataset:
        return fail("Select a completed experiment and dataset.", 400)
    if experiment.status != "Completed" or not experiment.artifact_path:
        return fail("Only completed experiments can be evaluated.", 400)
    run = start_evaluation(
        current_app._get_current_object(), experiment, dataset, current_user, payload.get("split", "test")
    )
    return ok({"evaluation_id": run.id, "status": run.status}), 202


@api_bp.get("/evaluations/<int:evaluation_id>")
@login_required
def evaluation_status(evaluation_id: int):
    run = EvaluationRun.query.get_or_404(evaluation_id)
    if not current_user.is_admin:
        return fail("Administrator access required.", 403)
    return ok(run.to_dict())


@api_bp.get("/results/<int:experiment_id>")
@login_required
def results(experiment_id: int):
    experiment = Experiment.query.get_or_404(experiment_id)
    if experiment.status != "Completed":
        return fail("This experiment has not completed.", 409)
    return ok(_experiment_payload(experiment))


@api_bp.get("/metrics")
@admin_required
def metrics():
    rows = Experiment.query.filter_by(status="Completed").all()
    return ok(
        {
            "active": _experiment_payload(Experiment.query.filter_by(is_active=True).first())
            if Experiment.query.filter_by(is_active=True).first()
            else None,
            "experiments": [_experiment_payload(e) for e in rows],
        }
    )


@api_bp.get("/thresholds")
@admin_required
def thresholds():
    rows = Experiment.query.filter_by(status="Completed").all()
    return ok(
        [
            {
                "experiment_id": e.id,
                "scenario": e.scenario,
                "model": e.model_name,
                "threshold_key": "scenario2_gnn/GraphSAGE" if e.scenario == "gnn" else f"{e.scenario}/{e.model_name}",
                "threshold": e.threshold,
                "threshold_report": e.threshold_json or {},
            }
            for e in rows
        ]
    )


def _validate_predict_experiment(experiment_id: int) -> Experiment | None:
    experiment = Experiment.query.get(experiment_id)
    if not experiment or experiment.status != "Completed" or not experiment.artifact_path:
        return None
    return experiment


@api_bp.post("/predict")
@login_required
def predict():
    if not _rate_limit(f"predict:{current_user.id}", limit=60, window=60):
        return fail("Too many predictions. Please wait a minute and retry.", 429)
    payload = request.get_json(silent=True) or request.form.to_dict()
    experiment = _validate_predict_experiment(int(payload.get("experiment_id", 0) or 0))
    if not experiment:
        return fail("Select a completed model before predicting.", 400)
    if not experiment.artifact_path:
        return fail("The selected experiment has no usable artifact.", 409)
    amount = payload.get("amount")
    try:
        amount = float(amount)
        if amount < 0:
            raise ValueError
    except (TypeError, ValueError):
        return fail("Transaction amount must be a non-negative number.", 422)
    payload["amount"] = amount
    try:
        result = predict_single(experiment, payload)
    except Exception as exc:
        current_app.logger.exception("Prediction failed")
        return fail(f"Prediction failed: {type(exc).__name__}. Check the transaction fields.", 500)
    prediction = Prediction(
        user_id=current_user.id,
        transaction_id=str(result.get("transaction_id") or "")[:120],
        scenario=result["scenario"],
        model_name=result["model"],
        model_version=result["model_version"],
        experiment_id=experiment.id,
        threshold=result["threshold"],
        probability=result["probability"],
        predicted_label=result["predicted_label"],
        risk_level=result["risk_level"],
        source="single",
        latency_ms=result["latency_ms"],
        features_json=_jsonable(result["features"]),
        explanation_json=_jsonable(result["explanation"]),
        graph_json=_jsonable(result["graph"]),
    )
    db.session.add(prediction)
    record_audit("prediction.create", "experiment", experiment.id, f"probability={result['probability']}", user=current_user)
    db.session.commit()
    result["prediction_id"] = prediction.id
    result["prediction_ref"] = f"PRD-{prediction.id:06d}"
    return ok(_jsonable(result)), 201


@api_bp.get("/predictions")
@login_required
def predictions():
    query = Prediction.query
    if not current_user.is_admin:
        query = query.filter_by(user_id=current_user.id)
    if request.args.get("user_id"):
        query = query.filter_by(user_id=request.args.get("user_id", type=int))
    rows = query.order_by(Prediction.created_at.desc()).limit(500).all()
    return ok([p.to_dict() for p in rows])


@api_bp.get("/predictions/<int:prediction_id>")
@login_required
def prediction_detail(prediction_id: int):
    prediction = Prediction.query.get_or_404(prediction_id)
    if not current_user.is_admin and prediction.user_id != current_user.id:
        return fail("You cannot access another user's prediction.", 403)
    return ok(prediction.to_dict())


@api_bp.get("/graph/<int:prediction_id>")
@login_required
def graph(prediction_id: int):
    prediction = Prediction.query.get_or_404(prediction_id)
    if not current_user.is_admin and prediction.user_id != current_user.id:
        return fail("You cannot access another user's graph.", 403)
    if not prediction.graph_json:
        return fail("No graph data was stored for this prediction.", 404)
    return ok(
        {
            "prediction": prediction.to_dict(),
            "graph": prediction.graph_json,
            "evidence": graph_evidence(prediction.graph_json),
        }
    )


@api_bp.post("/explain")
@login_required
def explain():
    payload = request.get_json(silent=True) or request.form.to_dict()
    prediction_id = int(payload.get("prediction_id", 0) or 0)
    prediction = Prediction.query.get(prediction_id)
    if not prediction:
        return fail("Prediction not found.", 404)
    if not current_user.is_admin and prediction.user_id != current_user.id:
        return fail("You cannot access another user's explanation.", 403)
    return ok(
        {
            "prediction_id": prediction.id,
            "explanation": prediction.explanation_json or {},
            "graph_evidence": graph_evidence(prediction.graph_json or {}),
        }
    )


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------


def _batch_worker(app, batch_id: int) -> None:
    with app.app_context():
        job = db.session.get(BatchJob, batch_id)
        if not job:
            return
        job.status = "Running"
        db.session.commit()
        results: list[dict] = []
        errors: list[dict] = []
        try:
            frame = safe_csv_read(job.stored_filename)
            schema = detect_schema(frame)
            if not schema.get("amount"):
                raise ValueError("Batch CSV must contain a transaction amount column.")
            experiment = db.session.get(Experiment, job.experiment_id)
            if not experiment or experiment.status != "Completed":
                raise ValueError("The selected model is unavailable.")
            reference = None
            if experiment.preprocessing and experiment.preprocessing.processed_path:
                reference = pd.read_csv(experiment.preprocessing.processed_path)
            for index, row in frame.iterrows():
                payload = {}
                for key in (
                    "transaction_id",
                    "customer_id",
                    "amount",
                    "timestamp",
                    "payment_method",
                    "product_category",
                    "quantity",
                    "customer_age",
                    "customer_location",
                    "device",
                    "ip",
                    "shipping_address",
                    "billing_address",
                    "account_age",
                    "transaction_hour",
                ):
                    column = schema.get(key)
                    value = row[column] if column in frame.columns else None
                    if isinstance(value, float) and math.isnan(value):
                        value = None
                    payload[key] = value
                if payload.get("amount") is None:
                    errors.append({"row": int(index) + 2, "error": "Missing amount"})
                    continue
                try:
                    result = predict_single(experiment, payload, reference_frame=reference)
                    record = {
                        **{str(c): row[c] for c in frame.columns},
                        "fraud_probability": result["probability"],
                        "decision_threshold": result["threshold"],
                        "predicted_label": result["predicted_label"],
                        "risk_level": result["risk_level"],
                        "scenario": result["scenario"],
                        "model": result["model"],
                        "model_version": result["model_version"],
                        "prediction_timestamp": datetime.utcnow().isoformat() + "Z",
                    }
                    results.append(record)
                    prediction = Prediction(
                        user_id=job.user_id,
                        transaction_id=str(payload.get("transaction_id") or f"BATCH-{index}")[:120],
                        scenario=result["scenario"],
                        model_name=result["model"],
                        model_version=result["model_version"],
                        experiment_id=experiment.id,
                        threshold=result["threshold"],
                        probability=result["probability"],
                        predicted_label=result["predicted_label"],
                        risk_level=result["risk_level"],
                        source="batch",
                        latency_ms=result["latency_ms"],
                        features_json=_jsonable(result["features"]),
                        explanation_json=_jsonable(result["explanation"]),
                        graph_json=_jsonable(result["graph"]),
                    )
                    db.session.add(prediction)
                except Exception as exc:
                    errors.append({"row": int(index) + 2, "error": f"{type(exc).__name__}: {exc}"})
                job.processed_rows = len(results)
                job.failed_rows = len(errors)
                job.total_rows = len(frame)
                if (len(results) + len(errors)) % 10 == 0:
                    db.session.commit()
            folder = Path(current_app.config["BATCH_FOLDER"])
            folder.mkdir(parents=True, exist_ok=True)
            result_path = folder / f"batch_{job.id}_results.csv"
            error_path = folder / f"batch_{job.id}_errors.csv"
            pd.DataFrame(results).to_csv(result_path, index=False)
            pd.DataFrame(errors, columns=["row", "error"]).to_csv(error_path, index=False)
            job.results_path = str(result_path)
            job.errors_path = str(error_path)
            job.status = "Completed"
            job.completed_at = datetime.utcnow()
            record_audit("batch.complete", "batch", job.id, f"{len(results)} ok, {len(errors)} failed", user=job.user)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            job = db.session.get(BatchJob, batch_id)
            if job:
                job.status = "Failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.completed_at = datetime.utcnow()
                db.session.commit()


@api_bp.post("/batch")
@login_required
def batch():
    if not _rate_limit(f"batch:{current_user.id}", limit=10, window=60):
        return fail("Too many batch uploads. Please wait a minute.", 429)
    experiment = _validate_predict_experiment(int(request.form.get("experiment_id", 0) or 0))
    if not experiment:
        return fail("Select a completed model.", 400)
    file = request.files.get("file")
    if not file or not file.filename:
        return fail("Attach a CSV file.", 400)
    if not allowed_file(file.filename):
        return fail("Only .csv files are accepted.", 415)
    folder = Path(current_app.config["BATCH_FOLDER"])
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{uuid.uuid4().hex[:12]}_{Path(file.filename).name}"
    file.save(stored)
    try:
        frame = safe_csv_read(stored, nrows=int(current_app.config["MAX_BATCH_ROWS"]) + 1)
    except Exception:
        stored.unlink(missing_ok=True)
        return fail("The CSV could not be parsed.", 422)
    if len(frame) > int(current_app.config["MAX_BATCH_ROWS"]):
        stored.unlink(missing_ok=True)
        return fail(f"Batch exceeds the {current_app.config['MAX_BATCH_ROWS']:,} row limit.", 413)
    if not detect_schema(frame).get("amount"):
        stored.unlink(missing_ok=True)
        return fail("Batch CSV must contain a transaction amount column.", 422)
    job = BatchJob(
        user_id=current_user.id,
        experiment_id=experiment.id,
        original_filename=file.filename[:255],
        stored_filename=str(stored),
        status="Queued",
        total_rows=len(frame),
    )
    db.session.add(job)
    db.session.commit()
    thread = threading.Thread(
        target=_batch_worker,
        args=(current_app._get_current_object(), job.id),
        name=f"batch-{job.id}",
        daemon=True,
    )
    thread.start()
    return ok({"batch_id": job.id, "status": job.status, "total": job.total_rows}), 202


@api_bp.get("/batch/<int:batch_id>")
@login_required
def batch_status(batch_id: int):
    job = BatchJob.query.get_or_404(batch_id)
    if not current_user.is_admin and job.user_id != current_user.id:
        return fail("You cannot access another user's batch job.", 403)
    return ok(job.to_dict())


@api_bp.get("/batch/<int:batch_id>/download")
@login_required
def batch_download(batch_id: int):
    job = BatchJob.query.get_or_404(batch_id)
    if not current_user.is_admin and job.user_id != current_user.id:
        return fail("You cannot access another user's batch results.", 403)
    kind = request.args.get("kind", "results")
    path = job.errors_path if kind == "errors" else job.results_path
    if not path or not Path(path).exists():
        return fail("The requested file is not available.", 404)
    record_audit("batch.download", "batch", job.id, kind, user=current_user)
    db.session.commit()
    return send_file(
        path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=Path(path).name,
    )


# ---------------------------------------------------------------------------
# Admin data inspection
# ---------------------------------------------------------------------------


@api_bp.get("/admin/users")
@admin_required
def admin_users():
    rows = User.query.order_by(User.created_at.desc()).all()
    return ok([u.to_dict() for u in rows])


@api_bp.get("/admin/users/<int:user_id>/activity")
@admin_required
def user_activity(user_id: int):
    user = User.query.get_or_404(user_id)
    predictions = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).limit(100).all()
    audit = AuditLog.query.filter_by(user_id=user_id).order_by(AuditLog.created_at.desc()).limit(100).all()
    return ok(
        {
            "user": user.to_dict(),
            "predictions": [p.to_dict() for p in predictions],
            "audit": [a.to_dict() for a in audit],
        }
    )


@api_bp.get("/admin/predictions")
@admin_required
def admin_predictions():
    query = Prediction.query
    user_id = request.args.get("user_id", type=int)
    if user_id:
        query = query.filter_by(user_id=user_id)
    label = request.args.get("label")
    if label in {"Fraud", "Legitimate"}:
        query = query.filter_by(predicted_label=label)
    rows = query.order_by(Prediction.created_at.desc()).limit(1000).all()
    return ok([p.to_dict() for p in rows])


@api_bp.get("/admin/audit")
@admin_required
def admin_audit():
    rows = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(500).all()
    return ok([a.to_dict() for a in rows])


@api_bp.get("/user/graphs")
@login_required
def user_graphs():
    active = Experiment.query.filter_by(is_active=True, status="Completed").first()
    return ok(
        {
            "stats": user_stats(current_user.id),
            "active_model": _experiment_payload(active) if active else None,
            "personal_labelled_evaluation": None,
            "note": (
                "Personal accuracy/confusion matrix is not calculated because user predictions do not carry "
                "verified ground-truth labels. The model-level test evaluation is shown separately when available."
            ),
        }
    )


@api_bp.get("/admin/dashboard")
@admin_required
def admin_dashboard():
    return ok(dashboard_stats())
