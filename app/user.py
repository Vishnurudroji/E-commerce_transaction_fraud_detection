"""User workspace for FraudShield Project 6."""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user
from sqlalchemy import or_

from extensions import db
from models import Dataset, Experiment, Prediction, User, record_audit
from .decorators import login_required
from .services import active_models, user_stats
from .ml.schema import INPUT_HINTS

user_bp = Blueprint("user", __name__, url_prefix="/project-6/fraudshield/user")


def _available_models():
    return active_models()


def _own_prediction(prediction_id: int) -> Prediction:
    prediction = Prediction.query.get_or_404(prediction_id)
    if prediction.user_id != current_user.id:
        record_audit("authz.denied", "prediction", prediction_id, "Attempted cross-user prediction access", user=current_user)
        db.session.commit()
        abort(403)
    return prediction


@user_bp.route("")
@user_bp.route("/")
@login_required
def home():
    stats = user_stats(current_user.id)
    models = _available_models()
    latest = stats["kpi"]["latest"]
    return render_template("user/home.html", stats=stats, models=models, latest=latest)


@user_bp.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    import ieee_live
    from .ieee_import import lookup_scores
    reports = Experiment.query.filter_by(status="Completed", artifact_path=None).order_by(Experiment.id.desc()).all()
    groups = {}
    for report in reports:
        config = report.config_json or {}
        if config.get("source") == "train_ieee.py" and config.get("import_sha256"):
            groups.setdefault(config["import_sha256"], []).insert(0, report)
    batches = list(groups.values())
    batch_id = (request.form if request.method == "POST" else request.args).get("batch", type=int)
    batch = next((g for g in batches if g[0].id == batch_id), None) if batch_id else next(iter(batches), None)
    live_rows, live_error, neighbor_count = [], None, 0
    if request.method == "POST":
        from .admin import _ieee_lock
        if not _ieee_lock.acquire(blocking=False):
            live_error = "IEEE scoring is busy. Try again shortly."
        else:
            try:
                from . import admin
                if admin._ieee_job and admin._ieee_job.poll() is None:
                    raise ValueError("Wait for IEEE training to finish.")
                if not batch or len(batch) != 3:
                    raise ValueError("Import all three IEEE reports first.")
                purchase = ieee_live.parse_purchase(request.form)
                live_rows, neighbor_count = _score_ieee(batch, purchase)
            except FileNotFoundError:
                live_error = "Missing model files. Ask the administrator to restore ieee_results/encoder.pt, Tabular.txt, Hybrid.txt, metrics.csv, scores.csv and data/IEEE_clean.zip or train all three models."
            except ValueError as exc:
                db.session.rollback()
                live_error = str(exc)
            except Exception:
                db.session.rollback()
                current_app.logger.exception("IEEE scoring failed")
                live_error = "Scoring failed. Check the server log, model files and installed dependencies."
            finally:
                _ieee_lock.release()
    transaction = request.args.get("transaction", "").strip()
    scores, error = [], None
    if "transaction" in request.args:
        if not batch or not transaction.isascii() or not transaction.isdecimal() or len(transaction) > 12:
            error = "Choose an available comparison and enter a numeric test transaction ID."
        else:
            try:
                scores = lookup_scores(Path(__file__).resolve().parents[1], batch, transaction)
                if not scores:
                    error = "Transaction ID not found in this test split."
            except (OSError, ValueError, KeyError):
                error = "Matching scores unavailable. Ask an administrator to restore this run’s metrics.csv and scores.csv in ieee_results."
    models = _available_models()
    selected = None
    if request.args.get("experiment_id"):
        selected = Experiment.query.filter_by(id=request.args.get("experiment_id", type=int), status="Completed").filter(Experiment.artifact_path.isnot(None)).first()
    if selected is None:
        selected = Experiment.query.filter_by(is_active=True, status="Completed").first() or (models[0] if models else None)
    schema = (selected.feature_schema_json or {}) if selected else {}
    return render_template(
        "user/predict.html",
        models=models,
        live_rows=live_rows, live_error=live_error, neighbor_count=neighbor_count,
        extra_fields=[c for c in ieee_live.CATEGORIES if c not in
                      ("card1","addr1","P_emaildomain","card4","card6","DeviceType","DeviceInfo")]
                      + ieee_live.COUNTS + ieee_live.OPTIONAL,
        batches=batches, batch=batch, transaction=transaction, scores=scores, lookup_error=error,
        selected=selected,
        input_metadata=schema.get("input_metadata", {}),
        hints=INPUT_HINTS,
    )


@user_bp.route("/results")
@login_required
def results():
    page = request.args.get("page", 1, type=int)
    query = Prediction.query.filter_by(user_id=current_user.id)
    search = (request.args.get("search") or "").strip()
    label = request.args.get("label")
    model = request.args.get("model")
    start = request.args.get("start")
    end = request.args.get("end")
    if search:
        query = query.filter(or_(Prediction.transaction_id.ilike(f"%{search}%"), Prediction.model_name.ilike(f"%{search}%")))
    if label in {"Fraud", "Legitimate"}:
        query = query.filter_by(predicted_label=label)
    if model:
        query = query.filter(Prediction.model_name == model)
    if start:
        try:
            query = query.filter(Prediction.created_at >= datetime.fromisoformat(start))
        except ValueError:
            pass
    if end:
        try:
            query = query.filter(Prediction.created_at <= datetime.fromisoformat(end + "T23:59:59"))
        except ValueError:
            pass
    pagination = query.order_by(Prediction.created_at.desc()).paginate(page=page, per_page=20, error_out=False)
    return render_template(
        "user/results.html",
        pagination=pagination,
        filters=request.args,
        models=_available_models(),
    )


@user_bp.route("/performance")
@login_required
def performance():
    stats = user_stats(current_user.id)
    active = Experiment.query.filter_by(is_active=True, status="Completed").first()
    return render_template("user/performance.html", stats=stats, active=active)


@user_bp.route("/graphs")
@login_required
def graphs():
    stats = user_stats(current_user.id)
    active = Experiment.query.filter_by(is_active=True, status="Completed").first()
    graph_predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .filter(Prediction.graph_json.isnot(None))
        .order_by(Prediction.created_at.desc())
        .limit(20)
        .all()
    )
    return render_template(
        "user/graphs.html",
        stats=stats,
        active=active,
        graph_predictions=graph_predictions,
        stats_json=json.dumps(stats),
        active_json=json.dumps(active.to_dict()) if active else "null",
    )


@user_bp.route("/predictions/<int:prediction_id>")
@login_required
def prediction_detail(prediction_id: int):
    prediction = _own_prediction(prediction_id)
    return render_template("user/prediction_detail.html", prediction=prediction)


@user_bp.route("/predictions/<int:prediction_id>/graph")
@login_required
def graph_explorer(prediction_id: int):
    prediction = _own_prediction(prediction_id)
    return render_template("user/graph_explorer.html", prediction=prediction)

def _score_ieee(batch, purchase):
    import time
    import uuid
    from ieee_live import score
    from .ieee_import import MODELS

    started = time.perf_counter()
    values, count = score(Path(__file__).resolve().parents[1],
                          batch[0].config_json["import_sha256"], purchase)
    elapsed = (time.perf_counter() - started) * 1000
    names = {scenario: key for key, (scenario, _) in MODELS.items()}
    tid = "IEEE-" + uuid.uuid4().hex[:16]
    rows = []
    for exp in batch:
        value = values[names[exp.scenario]]
        flagged = value >= exp.threshold
        row = Prediction(
            user_id=current_user.id, transaction_id=tid, experiment_id=exp.id,
            scenario=exp.scenario, model_name=exp.model_name, model_version=exp.model_version,
            source="ieee", threshold=exp.threshold, probability=value, latency_ms=elapsed,
            predicted_label="Fraud" if flagged else "Legitimate",
            risk_level="Review" if flagged else "Low",
            features_json={"amount": purchase["TransactionAmt"], "ProductCD": purchase["ProductCD"],
                           "seconds": purchase["seconds"]},
            explanation_json={"method_label": "IEEE-CIS model score",
                "note": f"Independent simulated checkout with {count} earlier graph links. "
                        "Tabular scoring uses no graph. Missing inputs can reduce reliability."})
        db.session.add(row)
        rows.append(row)
    db.session.commit()
    return rows, count
