"""Database models for the unified FraudShield platform.

Project 6-specific records are additive. Shared authentication is represented by
``User`` and is the single source of identity for both Admin and User roles.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def iso(value: datetime | None) -> str | None:
    return value.isoformat(timespec="seconds") + "Z" if value else None


class Role(db.Model):
    __tablename__ = "roles"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(40), unique=True, nullable=False)
    description = db.Column(db.String(255))

    def __repr__(self) -> str:
        return f"<Role {self.name}>"


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="user")
    active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    last_login_at = db.Column(db.DateTime)
    last_activity_at = db.Column(db.DateTime, default=utcnow)

    predictions = db.relationship(
        "Prediction", backref="user", lazy="dynamic", cascade="all, delete-orphan"
    )

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def is_active(self) -> bool:  # Flask-Login contract
        return bool(self.active)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def initials(self) -> str:
        chunks = [c for c in (self.full_name or self.email).split() if c]
        return "".join(c[0] for c in chunks[:2]).upper() or "U"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.full_name,
            "email": self.email,
            "role": self.role,
            "status": "Active" if self.active else "Disabled",
            "created_at": iso(self.created_at),
            "last_login_at": iso(self.last_login_at),
            "last_activity_at": iso(self.last_activity_at),
            "predictions": self.predictions.count(),
        }

    def __repr__(self) -> str:
        return f"<User {self.email} ({self.role})>"


class Dataset(db.Model):
    __tablename__ = "datasets"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(160), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(80), default="E-commerce transactions")
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(600), nullable=False)
    processed_path = db.Column(db.String(600))
    file_size = db.Column(db.Integer, default=0)
    row_count = db.Column(db.Integer, default=0)
    column_count = db.Column(db.Integer, default=0)
    status = db.Column(db.String(32), default="Uploaded", nullable=False)
    is_synthetic = db.Column(db.Boolean, default=False)
    schema_json = db.Column(db.JSON)
    missing_json = db.Column(db.JSON)
    dtypes_json = db.Column(db.JSON)
    class_distribution_json = db.Column(db.JSON)
    validation_json = db.Column(db.JSON)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    owner = db.relationship("User", foreign_keys=[created_by_id])
    experiments = db.relationship("Experiment", backref="dataset", lazy="dynamic")
    preprocessing_runs = db.relationship("PreprocessingRun", backref="dataset", lazy="dynamic")

    def size_label(self) -> str:
        size = self.file_size or 0
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
            size /= 1024.0
        return f"{size:.1f} GB"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "filename": self.original_filename,
            "size": self.file_size,
            "size_label": self.size_label(),
            "rows": self.row_count,
            "columns": self.column_count,
            "status": self.status,
            "is_synthetic": self.is_synthetic,
            "created_at": iso(self.created_at),
            "schema": self.schema_json or {},
            "missing": self.missing_json or {},
            "dtypes": self.dtypes_json or {},
            "class_distribution": self.class_distribution_json or {},
            "has_processed": bool(self.processed_path),
        }


class PreprocessingRun(db.Model):
    __tablename__ = "preprocessing_runs"
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"), nullable=False)
    status = db.Column(db.String(32), default="Queued")
    config_json = db.Column(db.JSON)
    report_json = db.Column(db.JSON)
    log_text = db.Column(db.Text)
    processed_path = db.Column(db.String(600))
    artifact_path = db.Column(db.String(600))
    rows_before = db.Column(db.Integer, default=0)
    rows_after = db.Column(db.Integer, default=0)
    train_rows = db.Column(db.Integer, default=0)
    validation_rows = db.Column(db.Integer, default=0)
    test_rows = db.Column(db.Integer, default=0)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    completed_at = db.Column(db.DateTime)
    error = db.Column(db.Text)

    created_by = db.relationship("User", foreign_keys=[created_by_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "status": self.status,
            "config": self.config_json or {},
            "report": self.report_json or {},
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
            "test_rows": self.test_rows,
            "created_at": iso(self.created_at),
            "completed_at": iso(self.completed_at),
            "error": self.error,
        }


class Experiment(db.Model):
    __tablename__ = "experiments"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(180), nullable=False)
    scenario = db.Column(db.String(40), nullable=False)
    model_name = db.Column(db.String(60), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"), nullable=False)
    preprocessing_id = db.Column(db.Integer, db.ForeignKey("preprocessing_runs.id"))
    status = db.Column(db.String(32), default="Queued", nullable=False)
    config_json = db.Column(db.JSON)
    metrics_json = db.Column(db.JSON)
    classification_report_json = db.Column(db.JSON)
    confusion_matrix_json = db.Column(db.JSON)
    roc_json = db.Column(db.JSON)
    pr_json = db.Column(db.JSON)
    loss_curve_json = db.Column(db.JSON)
    threshold_json = db.Column(db.JSON)
    feature_schema_json = db.Column(db.JSON)
    graph_schema_json = db.Column(db.JSON)
    artifact_path = db.Column(db.String(600))
    model_version = db.Column(db.String(40))
    threshold = db.Column(db.Float)
    train_seconds = db.Column(db.Float)
    inference_latency_ms = db.Column(db.Float)
    artifact_size = db.Column(db.Integer)
    log_text = db.Column(db.Text)
    error = db.Column(db.Text)
    is_active = db.Column(db.Boolean, default=False)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)

    created_by = db.relationship("User", foreign_keys=[created_by_id])
    preprocessing = db.relationship("PreprocessingRun", foreign_keys=[preprocessing_id])

    def metrics(self) -> dict:
        return self.metrics_json or {}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "experiment_id": f"EXP-{self.id:05d}",
            "name": self.name,
            "scenario": self.scenario,
            "model": self.model_name,
            "dataset_id": self.dataset_id,
            "dataset": self.dataset.name if self.dataset else None,
            "dataset_synthetic": bool(self.dataset.is_synthetic) if self.dataset else False,
            "status": self.status,
            "metrics": self.metrics(),
            "threshold": self.threshold,
            "model_version": self.model_version,
            "train_seconds": self.train_seconds,
            "inference_latency_ms": self.inference_latency_ms,
            "artifact_size": self.artifact_size,
            "is_active": self.is_active,
            "created_at": iso(self.created_at),
            "completed_at": iso(self.completed_at),
            "error": self.error,
            "report": self.classification_report_json or {},
            "confusion_matrix": self.confusion_matrix_json or {},
            "roc": self.roc_json or {},
            "pr": self.pr_json or {},
            "loss_curve": self.loss_curve_json or [],
            "config": self.config_json or {},
            "feature_schema": self.feature_schema_json or {},
            "graph_schema": self.graph_schema_json or {},
        }


class EvaluationRun(db.Model):
    __tablename__ = "evaluation_runs"
    id = db.Column(db.Integer, primary_key=True)
    experiment_id = db.Column(db.Integer, db.ForeignKey("experiments.id"), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"), nullable=False)
    status = db.Column(db.String(32), default="Queued")
    split = db.Column(db.String(20), default="test")
    metrics_json = db.Column(db.JSON)
    classification_report_json = db.Column(db.JSON)
    confusion_matrix_json = db.Column(db.JSON)
    roc_json = db.Column(db.JSON)
    pr_json = db.Column(db.JSON)
    threshold = db.Column(db.Float)
    sample_count = db.Column(db.Integer, default=0)
    correct_count = db.Column(db.Integer, default=0)
    incorrect_count = db.Column(db.Integer, default=0)
    fraud_predictions = db.Column(db.Integer, default=0)
    legitimate_predictions = db.Column(db.Integer, default=0)
    duration_seconds = db.Column(db.Float)
    log_text = db.Column(db.Text)
    error = db.Column(db.Text)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    completed_at = db.Column(db.DateTime)

    experiment = db.relationship("Experiment", foreign_keys=[experiment_id])
    dataset = db.relationship("Dataset", foreign_keys=[dataset_id])
    created_by = db.relationship("User", foreign_keys=[created_by_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "evaluation_id": f"EVAL-{self.id:05d}",
            "experiment_id": self.experiment_id,
            "experiment": f"EXP-{self.experiment_id:05d}",
            "dataset_id": self.dataset_id,
            "status": self.status,
            "split": self.split,
            "metrics": self.metrics_json or {},
            "report": self.classification_report_json or {},
            "confusion_matrix": self.confusion_matrix_json or {},
            "roc": self.roc_json or {},
            "pr": self.pr_json or {},
            "threshold": self.threshold,
            "sample_count": self.sample_count,
            "correct_count": self.correct_count,
            "incorrect_count": self.incorrect_count,
            "fraud_predictions": self.fraud_predictions,
            "legitimate_predictions": self.legitimate_predictions,
            "duration_seconds": self.duration_seconds,
            "created_at": iso(self.created_at),
            "completed_at": iso(self.completed_at),
            "error": self.error,
        }


class Prediction(db.Model):
    __tablename__ = "predictions"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    transaction_id = db.Column(db.String(120))
    scenario = db.Column(db.String(40))
    model_name = db.Column(db.String(60))
    model_version = db.Column(db.String(40))
    experiment_id = db.Column(db.Integer, db.ForeignKey("experiments.id"))
    threshold = db.Column(db.Float)
    probability = db.Column(db.Float)
    predicted_label = db.Column(db.String(20))
    risk_level = db.Column(db.String(20))
    source = db.Column(db.String(20), default="single")
    latency_ms = db.Column(db.Float)
    features_json = db.Column(db.JSON)
    explanation_json = db.Column(db.JSON)
    graph_json = db.Column(db.JSON)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)

    experiment = db.relationship("Experiment", foreign_keys=[experiment_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prediction_id": f"PRD-{self.id:06d}",
            "user_id": self.user_id,
            "user": self.user.full_name if self.user else None,
            "transaction_id": self.transaction_id,
            "scenario": self.scenario,
            "model": self.model_name,
            "model_version": self.model_version,
            "experiment_id": self.experiment_id,
            "threshold": self.threshold,
            "probability": self.probability,
            "predicted_label": self.predicted_label,
            "risk_level": self.risk_level,
            "source": self.source,
            "latency_ms": self.latency_ms,
            "features": self.features_json or {},
            "explanation": self.explanation_json or {},
            "graph": self.graph_json or {},
            "created_at": iso(self.created_at),
        }


class BatchJob(db.Model):
    __tablename__ = "batch_jobs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    experiment_id = db.Column(db.Integer, db.ForeignKey("experiments.id"))
    original_filename = db.Column(db.String(255))
    stored_filename = db.Column(db.String(255))
    status = db.Column(db.String(32), default="Queued")
    total_rows = db.Column(db.Integer, default=0)
    processed_rows = db.Column(db.Integer, default=0)
    failed_rows = db.Column(db.Integer, default=0)
    results_path = db.Column(db.String(600))
    errors_path = db.Column(db.String(600))
    error = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    completed_at = db.Column(db.DateTime)

    user = db.relationship("User", foreign_keys=[user_id])
    experiment = db.relationship("Experiment", foreign_keys=[experiment_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "batch_id": f"BAT-{self.id:05d}",
            "filename": self.original_filename,
            "status": self.status,
            "total": self.total_rows,
            "processed": self.processed_rows,
            "failed": self.failed_rows,
            "results_available": bool(self.results_path),
            "errors_available": bool(self.errors_path),
            "created_at": iso(self.created_at),
            "completed_at": iso(self.completed_at),
            "error": self.error,
        }


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    action = db.Column(db.String(80), nullable=False)
    entity_type = db.Column(db.String(60))
    entity_id = db.Column(db.String(60))
    detail = db.Column(db.Text)
    ip_address = db.Column(db.String(60))
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)

    user = db.relationship("User", foreign_keys=[user_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user": self.user.full_name if self.user else "System",
            "action": self.action,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "detail": self.detail,
            "ip": self.ip_address,
            "created_at": iso(self.created_at),
        }


class AppSetting(db.Model):
    __tablename__ = "app_settings"
    key = db.Column(db.String(80), primary_key=True)
    value = db.Column(db.Text)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)


def record_audit(action: str, entity_type: str = "", entity_id: str | int = "", detail: str = "", user=None) -> None:
    """Persist an audit event. Caller controls commit."""
    from flask import request
    try:
        ip = request.remote_addr if request else None
    except RuntimeError:
        ip = None
    log = AuditLog(
        user_id=getattr(user, "id", None),
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else "",
        detail=detail[:4000] if detail else "",
        ip_address=ip,
    )
    db.session.add(log)


def json_default(value):
    if isinstance(value, datetime):
        return iso(value)
    return str(value)


def dumps(value) -> str:
    return json.dumps(value, default=json_default, ensure_ascii=False)


class IEEEImport(db.Model):
    """One atomic batch per set of IEEE-CIS experiment outputs."""
    __tablename__ = "ieee_imports"
    fingerprint = db.Column(db.String(64), primary_key=True)
    experiment_ids = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
