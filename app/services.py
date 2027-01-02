"""Service layer for uploads, background jobs, analytics and graphs."""
from __future__ import annotations

import json
import os
import threading
import traceback
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import current_app
from werkzeug.utils import secure_filename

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
from .ml.classifiers import MODEL_NAMES
from .ml.evaluation import evaluate_predictions, optimize_threshold
from .ml.graph_builder import build_graph
from .ml.gnn import load_gnn_model, predict_bundle
from .ml.pipeline import run_training
from .ml.preprocessing import FeaturePipeline, prepare_processed_frame
from .ml.schema import class_distribution, detect_schema, validate_dataframe


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() == "csv"


def safe_csv_read(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(path, nrows=nrows, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, nrows=nrows, low_memory=False, encoding="latin-1")


def dataset_validation(path: str, max_rows: int) -> dict:
    frame = safe_csv_read(path)
    report = validate_dataframe(frame, max_rows=max_rows)
    return report


def create_dataset_record(
    *,
    stored_path: str,
    original_filename: str,
    name: str,
    description: str,
    category: str,
    user: User | None,
    is_synthetic: bool = False,
    max_rows: int = 200_000,
) -> Dataset:
    path = Path(stored_path)
    report = dataset_validation(str(path), max_rows)
    if not report["valid"]:
        raise ValueError(" ".join(report["errors"]))
    frame = safe_csv_read(path)
    status = "Validated" if not report["warnings"] else "Needs review"
    dataset = Dataset(
        name=name.strip()[:160] or Path(original_filename).stem[:160],
        description=(description or "").strip()[:2000],
        category=(category or "E-commerce transactions")[:80],
        original_filename=original_filename[:255],
        stored_filename=path.name,
        file_path=str(path),
        processed_path=None,
        file_size=path.stat().st_size,
        row_count=int(len(frame)),
        column_count=int(len(frame.columns)),
        status=status,
        is_synthetic=is_synthetic,
        schema_json=report["schema"],
        missing_json=report["missing"],
        dtypes_json=report["dtypes"],
        class_distribution_json=report["class_distribution"],
        validation_json=report,
        created_by_id=user.id if user else None,
    )
    db.session.add(dataset)
    db.session.flush()
    record_audit(
        "dataset.upload",
        "dataset",
        dataset.id,
        f"{dataset.name}: {dataset.row_count} rows, synthetic={is_synthetic}",
        user=user,
    )
    db.session.commit()
    return dataset


def save_uploaded_dataset(app, file_storage, name: str, description: str, category: str, user: User) -> Dataset:
    if not file_storage or not file_storage.filename:
        raise ValueError("Choose a CSV file to upload.")
    filename = secure_filename(file_storage.filename)
    if not filename or not allowed_file(filename):
        raise ValueError("Only .csv files are accepted.")
    folder = Path(app.config["DATASET_FOLDER"])
    folder.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex[:12]}_{filename}"
    path = folder / stored_name
    file_storage.save(path)
    if path.stat().st_size == 0:
        path.unlink(missing_ok=True)
        raise ValueError("The uploaded file is empty.")
    size_limit = app.config["MAX_CONTENT_LENGTH"]
    if path.stat().st_size > size_limit:
        path.unlink(missing_ok=True)
        raise ValueError(f"File exceeds the {size_limit // (1024 * 1024)} MB limit.")
    try:
        return create_dataset_record(
            stored_path=str(path),
            original_filename=filename,
            name=name,
            description=description,
            category=category,
            user=user,
            max_rows=int(app.config["MAX_DATASET_ROWS"]),
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise


def ensure_demo_dataset(app) -> Dataset | None:
    demo_path = Path(app.config["DATA_FOLDER"]) / "demo_ecommerce_fraud.csv"
    existing = Dataset.query.filter_by(is_synthetic=True).order_by(Dataset.id.asc()).first()
    if existing:
        return existing
    if not demo_path.exists():
        from .demo_data import write_demo_csv

        write_demo_csv(demo_path)
    admin = User.query.filter_by(role="admin").first()
    return create_dataset_record(
        stored_path=str(demo_path),
        original_filename="demo_ecommerce_fraud.csv",
        name="Synthetic e-commerce fraud demo (not Kaggle)",
        description=(
            "Deterministic synthetic demonstration data generated by the application. "
            "It is not the real Kaggle dataset and must not be cited as research evidence."
        ),
        category="Synthetic demonstration",
        user=admin,
        is_synthetic=True,
        max_rows=int(app.config["MAX_DATASET_ROWS"]),
    )


def processed_path_for(run_id: int, app) -> Path:
    return Path(app.config["DATASET_FOLDER"]) / f"processed_preprocessing_{run_id}.csv"


def artifact_path_for(run_id: int, app) -> Path:
    return Path(app.config["PREPROCESS_FOLDER"]) / f"preprocessing_{run_id}.joblib"


def start_preprocessing(app, dataset: Dataset, config: dict, user: User) -> PreprocessingRun:
    run = PreprocessingRun(
        dataset_id=dataset.id,
        status="Queued",
        config_json=config,
        created_by_id=user.id,
    )
    db.session.add(run)
    db.session.commit()
    thread = threading.Thread(
        target=_preprocess_worker,
        args=(app, run.id),
        name=f"preprocess-{run.id}",
        daemon=True,
    )
    thread.start()
    return run


def _preprocess_worker(app, run_id: int) -> None:
    with app.app_context():
        run = db.session.get(PreprocessingRun, run_id)
        if not run:
            return
        run.status = "Running"
        db.session.commit()
        try:
            dataset = db.session.get(Dataset, run.dataset_id)
            config = run.config_json or {}
            frame = safe_csv_read(dataset.file_path)
            processed, pipeline, report = prepare_processed_frame(frame, config)
            processed_path = processed_path_for(run.id, app)
            processed.to_csv(processed_path, index=False)
            artifact_path = artifact_path_for(run.id, app)
            pipeline.save(artifact_path)
            dataset.processed_path = str(processed_path)
            dataset.status = "Processed"
            run.processed_path = str(processed_path)
            run.artifact_path = str(artifact_path)
            run.report_json = report
            run.rows_before = report["rows_before"]
            run.rows_after = report["rows_after"]
            run.train_rows = report["split_distribution"]["train"]
            run.validation_rows = report["split_distribution"]["validation"]
            run.test_rows = report["split_distribution"]["test"]
            run.log_text = "\n".join(
                [
                    f"Validated schema: {', '.join(report['schema'].keys())}",
                    f"Rows before={report['rows_before']}, after={report['rows_after']}.",
                    f"Split: train={run.train_rows}, validation={run.validation_rows}, test={run.test_rows}.",
                    f"Feature matrix: {report['feature_count']} columns after train-only fit.",
                    "Resampling is deferred to training and is applied to the training partition only.",
                ]
            )
            run.status = "Completed"
            run.completed_at = datetime.utcnow()
            record_audit("preprocessing.complete", "preprocessing", run.id, f"dataset={dataset.id}", user=run.created_by)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            run = db.session.get(PreprocessingRun, run_id)
            if run:
                run.status = "Failed"
                run.error = f"{type(exc).__name__}: {exc}"
                run.completed_at = datetime.utcnow()
                db.session.commit()
            _append_log(app, f"preprocessing_{run_id}", traceback.format_exc())


def _append_log(app, name: str, text: str) -> None:
    try:
        folder = Path(app.config["LOG_FOLDER"])
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{name}.log").open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{datetime.utcnow().isoformat()}Z]\n{text}\n")
    except Exception:
        pass


def start_training(app, dataset: Dataset, preprocessing: PreprocessingRun, config: dict, user: User, name: str) -> Experiment:
    experiment = Experiment(
        name=name or f"{config.get('scenario')} experiment",
        scenario=config.get("scenario", "tabular"),
        model_name="GraphSAGE" if config.get("scenario") == "gnn" else MODEL_NAMES.get(config.get("model", "random_forest"), "Random Forest"),
        dataset_id=dataset.id,
        preprocessing_id=preprocessing.id,
        status="Queued",
        config_json=config,
        created_by_id=user.id,
    )
    db.session.add(experiment)
    db.session.commit()
    record_audit("experiment.start", "experiment", experiment.id, f"scenario={experiment.scenario}", user=user)
    db.session.commit()
    thread = threading.Thread(
        target=_training_worker,
        args=(app, experiment.id),
        name=f"training-{experiment.id}",
        daemon=True,
    )
    thread.start()
    return experiment


def _training_worker(app, experiment_id: int) -> None:
    with app.app_context():
        experiment = db.session.get(Experiment, experiment_id)
        if not experiment:
            return
        experiment.status = "Running"
        experiment.started_at = datetime.utcnow()
        db.session.commit()
        artifact_dir = Path(app.config["MODEL_FOLDER"]) / f"exp_{experiment.id}"
        logs: list[str] = []

        def log(line: str) -> None:
            logs.append(str(line))
            if len(logs) % 3 == 0:
                exp = db.session.get(Experiment, experiment_id)
                if exp:
                    exp.log_text = "\n".join(logs[-200:])
                    db.session.commit()

        try:
            preprocessing = db.session.get(PreprocessingRun, experiment.preprocessing_id)
            if not preprocessing or not preprocessing.processed_path or not preprocessing.artifact_path:
                raise ValueError("Preprocessing artifacts are incomplete.")
            config = experiment.config_json or {}
            result = run_training(
                preprocessing.processed_path,
                preprocessing.artifact_path,
                config,
                str(artifact_dir),
                log=log,
                experiment_id=experiment.id,
            )
            experiment = db.session.get(Experiment, experiment_id)
            experiment.status = "Completed"
            experiment.metrics_json = result["metrics"]
            experiment.classification_report_json = result["classification_report"]
            experiment.confusion_matrix_json = result["confusion_matrix"]
            experiment.roc_json = result["roc"]
            experiment.pr_json = result["pr"]
            experiment.loss_curve_json = result["loss_curve"]
            experiment.threshold_json = result["threshold"]
            experiment.threshold = float(result["threshold"]["threshold"])
            experiment.feature_schema_json = result["feature_schema"]
            experiment.graph_schema_json = result["graph_schema"]
            experiment.artifact_path = result["artifact_path"]
            experiment.model_version = result["model_version"]
            experiment.train_seconds = result["train_seconds"]
            experiment.inference_latency_ms = result["inference_latency_ms"]
            experiment.artifact_size = result["artifact_size"]
            experiment.log_text = "\n".join(logs[-400:])
            experiment.completed_at = datetime.utcnow()
            # First successful experiment becomes active unless another active
            # experiment already exists.
            if not Experiment.query.filter_by(is_active=True).first():
                experiment.is_active = True
            record_audit("experiment.complete", "experiment", experiment.id, f"accuracy={result['metrics'].get('accuracy')}", user=experiment.created_by)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            experiment = db.session.get(Experiment, experiment_id)
            if experiment:
                experiment.status = "Failed"
                experiment.error = f"{type(exc).__name__}: {exc}"
                experiment.log_text = "\n".join(logs[-400:])
                experiment.completed_at = datetime.utcnow()
                db.session.commit()
            _append_log(app, f"experiment_{experiment_id}", traceback.format_exc())


def experiment_metrics(experiment: Experiment | None) -> dict:
    if not experiment or experiment.status != "Completed":
        return {}
    return experiment.metrics_json or {}


def start_evaluation(app, experiment: Experiment, dataset: Dataset, user: User, split: str = "test") -> EvaluationRun:
    run = EvaluationRun(
        experiment_id=experiment.id,
        dataset_id=dataset.id,
        status="Queued",
        split=split,
        threshold=experiment.threshold,
        created_by_id=user.id,
    )
    db.session.add(run)
    db.session.commit()
    thread = threading.Thread(
        target=_evaluation_worker,
        args=(app, run.id),
        name=f"evaluation-{run.id}",
        daemon=True,
    )
    thread.start()
    return run


def _evaluation_worker(app, evaluation_id: int) -> None:
    with app.app_context():
        run = db.session.get(EvaluationRun, evaluation_id)
        if not run:
            return
        run.status = "Running"
        db.session.commit()
        try:
            experiment = db.session.get(Experiment, run.experiment_id)
            preprocessing = experiment.preprocessing
            if not preprocessing or not preprocessing.processed_path or not preprocessing.artifact_path:
                raise ValueError("The selected experiment has no preprocessing artifacts.")
            frame = pd.read_csv(preprocessing.processed_path)
            split = run.split if run.split in {"train", "validation", "test"} else "test"
            mask = frame["__split"].astype(str) == split
            if not mask.any():
                mask = frame["__split"].astype(str) == "validation"
                split = "validation"
            subset = frame.loc[mask].reset_index(drop=True)
            if subset.empty:
                raise ValueError("The selected split has no rows.")
            pipeline = FeaturePipeline.load(preprocessing.artifact_path)
            X = pipeline.transform(subset)
            y = subset["__target"].astype(int).to_numpy()
            meta_path = Path(experiment.artifact_path).parent / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            started = __import__("time").perf_counter()
            if meta["kind"] == "tabular":
                model = joblib.load(experiment.artifact_path)
                probs = model.predict_proba(X)[:, 1]
            elif meta["kind"] == "gnn":
                bundle = build_graph(subset, X, y, np.array([split] * len(subset)), meta.get("graph_schema", {}))
                model, _ = load_gnn_model(
                    Path(experiment.artifact_path).parent / "gnn.pt",
                    in_dim=bundle.node_features.shape[1],
                    with_head=True,
                )
                probs, _ = predict_bundle(model, bundle, with_head=True)
            else:
                payload = joblib.load(experiment.artifact_path)
                classifier = payload["classifier"]
                pca = payload["pca"]
                fusion = payload["fusion"]
                bundle = build_graph(subset, X, y, np.array([split] * len(subset)), meta.get("graph_schema", {}))
                gnn_model, _ = load_gnn_model(
                    Path(experiment.artifact_path).parent / "gnn.pt",
                    in_dim=bundle.node_features.shape[1],
                    with_head=True,
                )
                gnn_probs, embeddings = predict_bundle(gnn_model, bundle, with_head=True)
                reduced = pca.transform(embeddings)
                parts = [X, reduced.astype(np.float32)]
                if fusion.get("include_gnn_probability"):
                    parts.append(gnn_probs.reshape(-1, 1).astype(np.float32))
                fused = np.hstack(parts)
                probs = classifier.predict_proba(fused)[:, 1]
            duration = __import__("time").perf_counter() - started
            threshold = float(experiment.threshold or 0.5)
            evaluation = evaluate_predictions(y, probs, threshold)
            run.metrics_json = evaluation["metrics"]
            run.classification_report_json = evaluation["classification_report"]
            run.confusion_matrix_json = evaluation["confusion_matrix"]
            run.roc_json = evaluation["roc"]
            run.pr_json = evaluation["pr"]
            run.sample_count = int(len(y))
            run.correct_count = int(evaluation["metrics"]["true_positive"] + evaluation["metrics"]["true_negative"])
            run.incorrect_count = int(evaluation["metrics"]["false_positive"] + evaluation["metrics"]["false_negative"])
            run.fraud_predictions = int(evaluation["metrics"]["predicted_fraud"])
            run.legitimate_predictions = int(evaluation["metrics"]["predicted_legitimate"])
            run.duration_seconds = duration
            run.log_text = (
                f"Evaluated {len(y)} rows on the {split} split with frozen threshold {threshold}. "
                "The test partition was not used for threshold selection or model selection."
            )
            run.status = "Completed"
            run.completed_at = datetime.utcnow()
            record_audit("evaluation.complete", "evaluation", run.id, f"experiment={experiment.id}", user=run.created_by)
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            run = db.session.get(EvaluationRun, evaluation_id)
            if run:
                run.status = "Failed"
                run.error = f"{type(exc).__name__}: {exc}"
                run.completed_at = datetime.utcnow()
                db.session.commit()
            _append_log(app, f"evaluation_{evaluation_id}", traceback.format_exc())


def dashboard_stats() -> dict[str, Any]:
    latest_dataset = Dataset.query.order_by(Dataset.created_at.desc()).first()
    completed = Experiment.query.filter_by(status="Completed").all()
    active = Experiment.query.filter_by(is_active=True).first()
    total_users = User.query.filter_by(role="user").count()
    class_dist = (latest_dataset.class_distribution_json if latest_dataset else None) or {}
    total_tx = int(class_dist.get("total", latest_dataset.row_count if latest_dataset else 0))
    legit = int(class_dist.get("legitimate", 0))
    fraud = int(class_dist.get("fraud", 0))
    metrics = experiment_metrics(active)
    recent_predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(8).all()
    recent_predictions_count = Prediction.query.count()
    trend_start = datetime.utcnow() - timedelta(days=6)
    trend_rows = (
        db.session.query(db.func.date(Prediction.created_at), db.func.count(Prediction.id))
        .filter(Prediction.created_at >= trend_start)
        .group_by(db.func.date(Prediction.created_at))
        .all()
    )
    trend = [{"date": str(day), "count": int(count)} for day, count in trend_rows]
    model_comparison = [
        {
            "label": f"EXP-{exp.id:05d}",
            "model": exp.model_name,
            "scenario": exp.scenario,
            "accuracy": (exp.metrics_json or {}).get("accuracy"),
            "precision": (exp.metrics_json or {}).get("precision"),
            "recall": (exp.metrics_json or {}).get("recall"),
            "f1": (exp.metrics_json or {}).get("f1"),
        }
        for exp in completed[-10:]
    ]
    return {
        "kpi": {
            "total_transactions": total_tx,
            "legitimate_transactions": legit,
            "fraud_transactions": fraud,
            "fraud_detection_rate": metrics.get("recall"),
            "registered_users": total_users,
            "models_trained": len(completed),
            "active_model": f"EXP-{active.id:05d}" if active else None,
            "active_model_name": active.model_name if active else None,
            "active_accuracy": metrics.get("accuracy"),
            "latest_experiment": completed[-1].id if completed else None,
            "latest_experiment_label": f"EXP-{completed[-1].id:05d}" if completed else None,
            "predictions": recent_predictions_count,
        },
        "class_distribution": {"legitimate": legit, "fraud": fraud},
        "model_comparison": model_comparison,
        "prediction_trend": trend,
        "recent_predictions": [p.to_dict() for p in recent_predictions],
        "latest_dataset": latest_dataset.to_dict() if latest_dataset else None,
        "recent_datasets": [d.to_dict() for d in Dataset.query.order_by(Dataset.created_at.desc()).limit(5).all()],
        "recent_preprocessing": [r.to_dict() for r in PreprocessingRun.query.order_by(PreprocessingRun.created_at.desc()).limit(5).all()],
        "recent_experiments": [e.to_dict() for e in Experiment.query.order_by(Experiment.created_at.desc()).limit(5).all()],
        "recent_evaluations": [e.to_dict() for e in EvaluationRun.query.order_by(EvaluationRun.created_at.desc()).limit(5).all()],
        "recent_users": [u.to_dict() for u in User.query.order_by(User.created_at.desc()).limit(5).all()],
        "recent_audit": [a.to_dict() for a in AuditLog.query.order_by(AuditLog.created_at.desc()).limit(8).all()],
    }


def user_stats(user_id: int) -> dict[str, Any]:
    query = Prediction.query.filter_by(user_id=user_id)
    total = query.count()
    fraud = query.filter_by(predicted_label="Fraud").count()
    legit = query.filter_by(predicted_label="Legitimate").count()
    latest = query.order_by(Prediction.created_at.desc()).first()
    recent = query.order_by(Prediction.created_at.desc()).limit(10).all()
    model_rows = (
        db.session.query(Prediction.model_name, db.func.count(Prediction.id))
        .filter(Prediction.user_id == user_id)
        .group_by(Prediction.model_name)
        .all()
    )
    trend_start = datetime.utcnow() - timedelta(days=29)
    trend_rows = (
        db.session.query(db.func.date(Prediction.created_at), db.func.count(Prediction.id))
        .filter(Prediction.user_id == user_id, Prediction.created_at >= trend_start)
        .group_by(db.func.date(Prediction.created_at))
        .all()
    )
    return {
        "kpi": {
            "total": total,
            "fraud": fraud,
            "legitimate": legit,
            "review": query.filter_by(risk_level="Review").count(),
            "latest": latest.to_dict() if latest else None,
        },
        "recent": [p.to_dict() for p in recent],
        "models": [{"model": model or "Unknown", "count": int(count)} for model, count in model_rows],
        "trend": [{"date": str(day), "count": int(count)} for day, count in trend_rows],
    }


def active_models() -> list[Experiment]:
    return Experiment.query.filter_by(status="Completed").filter(Experiment.artifact_path.isnot(None)).order_by(Experiment.completed_at.desc()).all()


def graph_for_prediction(prediction: Prediction) -> dict | None:
    if prediction.graph_json:
        return prediction.graph_json
    return None


def delete_dataset(dataset: Dataset) -> None:
    if dataset.status == "Benchmark":
        raise ValueError("The bundled benchmark archive cannot be deleted.")
    for path in (dataset.file_path, dataset.processed_path):
        if path:
            Path(path).unlink(missing_ok=True)
    db.session.delete(dataset)
    db.session.commit()
