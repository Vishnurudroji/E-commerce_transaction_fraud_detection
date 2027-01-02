"""Administrator workspace for FraudShield Project 6."""
from __future__ import annotations

import csv
import io
import json
from threading import Lock, Thread
from datetime import datetime
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user
from sqlalchemy import or_

from extensions import db
from models import (
    AuditLog,
    Dataset,
    EvaluationRun,
    Experiment,
    Prediction,
    PreprocessingRun,
    User,
    record_audit,
)
from .decorators import admin_required
from .ml.classifiers import MODEL_NAMES, SCENARIO_NAMES
from .services import (
    allowed_file,
    dashboard_stats,
    ensure_demo_dataset,
    save_uploaded_dataset,
    start_evaluation,
    start_preprocessing,
    start_training,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/project-6/fraudshield/admin")


def _datasets():
    return Dataset.query.filter(Dataset.status != "Benchmark").order_by(Dataset.created_at.desc()).all()


def _completed_experiments():
    return (
        Experiment.query.filter_by(status="Completed")
        .order_by(Experiment.completed_at.desc())
        .all()
    )


def _preprocessings():
    return PreprocessingRun.query.order_by(PreprocessingRun.created_at.desc()).all()


@admin_bp.route("")
@admin_bp.route("/")
@admin_required
def home():
    stats = dashboard_stats()
    return render_template("admin/home.html", stats=stats)


@admin_bp.route("/upload", methods=["GET", "POST"])
@admin_required
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        name = request.form.get("name", "").strip()
        description = request.form.get("description", "").strip()
        category = request.form.get("category", "E-commerce transactions").strip()
        try:
            dataset = save_uploaded_dataset(current_app, file, name, description, category, current_user)
            flash(
                f"Dataset '{dataset.name}' uploaded and validated: {dataset.row_count:,} rows, {dataset.column_count} columns.",
                "success",
            )
            return redirect(url_for("admin.datasets", dataset_id=dataset.id))
        except ValueError as exc:
            flash(str(exc), "error")
        except Exception as exc:
            current_app.logger.exception("Dataset upload failed")
            flash(f"Upload failed: {type(exc).__name__}. Check the file format and try again.", "error")
    return render_template("admin/upload.html", datasets=_datasets()[:10])


@admin_bp.route("/datasets")
@admin_required
def datasets():
    selected_id = request.args.get("dataset_id", type=int)
    all_rows = _datasets()
    selected = None
    if selected_id:
        selected = Dataset.query.get(selected_id)
    if selected is None and all_rows:
        selected = all_rows[0]
    return render_template("admin/datasets.html", datasets=all_rows, selected=selected)


@admin_bp.route("/datasets/template")
@admin_required
def dataset_template():
    """Download a one-row CSV template using the accepted column names."""
    headers = [
        "Transaction ID",
        "Customer ID",
        "Transaction Amount",
        "Transaction Date",
        "Payment Method",
        "Product Category",
        "Quantity",
        "Customer Age",
        "Customer Location",
        "Device Used",
        "IP Address",
        "Shipping Address",
        "Billing Address",
        "Account Age Days",
        "Transaction Hour",
        "Is Fraudulent",
    ]
    sample = [
        "TXN-100001",
        "CUST-00001",
        "249.99",
        "2025-04-18 14:32:00",
        "credit_card",
        "electronics",
        "1",
        "34",
        "London",
        "mobile",
        "203.0.113.24",
        "12 Market Street",
        "12 Market Street",
        "120",
        "14",
        "0",
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(headers)
    writer.writerow(sample)
    record_audit("dataset.template", "dataset", None, "CSV template downloaded", user=current_user)
    db.session.commit()
    payload = io.BytesIO(buffer.getvalue().encode("utf-8"))
    return send_file(
        payload,
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraudshield-template.csv",
    )


@admin_bp.route("/datasets/<int:dataset_id>/download")
@admin_required
def dataset_download(dataset_id: int):
    dataset = Dataset.query.get_or_404(dataset_id)
    record_audit("dataset.download", "dataset", dataset.id, dataset.name, user=current_user)
    db.session.commit()
    return send_file(
        dataset.file_path,
        mimetype="application/zip" if dataset.status == "Benchmark" else "text/csv",
        as_attachment=True,
        download_name=dataset.original_filename,
    )


@admin_bp.route("/preprocessing", methods=["GET", "POST"])
@admin_required
def preprocessing():
    if request.method == "POST":
        dataset = Dataset.query.get(request.form.get("dataset_id", type=int))
        if not dataset or dataset.status == "Benchmark":
            flash("Select a dataset first.", "error")
            return redirect(url_for("admin.preprocessing"))
        try:
            config = {
                "validation_size": float(request.form.get("validation_size", 0.15)),
                "test_size": float(request.form.get("test_size", 0.15)),
                "drop_duplicates": bool(request.form.get("drop_duplicates")),
                "max_categories": int(request.form.get("max_categories", 25)),
                "random_seed": int(request.form.get("random_seed", 42)),
                "imbalance": {
                    "method": request.form.get("imbalance_method", "smote-enn"),
                    "sampling_strategy": request.form.get("sampling_strategy", "auto"),
                },
                "graph": {
                    "knn_edges": bool(request.form.get("knn_edges")),
                    "knn_neighbors": int(request.form.get("knn_neighbors", 10)),
                    "neighbor_pca_dim": int(request.form.get("neighbor_pca_dim", 16)),
                    "embedding_dim": int(request.form.get("embedding_dim", 32)),
                    "seed": int(request.form.get("random_seed", 42)),
                },
            }
            run = start_preprocessing(current_app._get_current_object(), dataset, config, current_user)
            flash(f"Preprocessing run #{run.id} started. The page will update when it completes.", "info")
            return redirect(url_for("admin.preprocessing", run_id=run.id))
        except Exception as exc:
            current_app.logger.exception("Preprocessing start failed")
            flash(f"Could not start preprocessing: {type(exc).__name__}: {exc}", "error")
    runs = _preprocessings()
    selected_run = None
    if request.args.get("run_id"):
        selected_run = PreprocessingRun.query.get(request.args.get("run_id", type=int))
    if selected_run is None and runs:
        selected_run = runs[0]
    return render_template(
        "admin/preprocessing.html",
        datasets=_datasets(),
        runs=runs,
        selected_run=selected_run,
        runs_json=json.dumps([r.to_dict() for r in runs[:40]]),
    )


@admin_bp.route("/training", methods=["GET", "POST"])
@admin_required
def training():
    if request.method == "POST":
        dataset = Dataset.query.get(request.form.get("dataset_id", type=int))
        prep = PreprocessingRun.query.get(request.form.get("preprocessing_id", type=int))
        if not dataset or not prep:
            flash("Select a processed dataset before training.", "error")
            return redirect(url_for("admin.training"))
        if prep.status != "Completed":
            flash("The selected preprocessing run is not complete.", "error")
            return redirect(url_for("admin.training"))
        scenario = request.form.get("scenario", "tabular")
        model_key = request.form.get("model", "random_forest")
        if scenario == "gnn":
            model_key = "graphsage"
        if scenario in {"tabular", "hybrid"} and model_key not in MODEL_NAMES:
            flash("Select a supported classifier.", "error")
            return redirect(url_for("admin.training"))
        config = {
            "scenario": scenario,
            "model": model_key,
            "random_seed": int(request.form.get("random_seed", 42)),
            "validation_size": float(request.form.get("validation_size", 0.15)),
            "test_size": float(request.form.get("test_size", 0.15)),
            "imbalance": {
                "method": request.form.get("imbalance_method", "smote-enn"),
                "sampling_strategy": request.form.get("sampling_strategy", "auto"),
            },
            "classifier": {
                "n_estimators": request.form.get("n_estimators"),
                "max_depth": request.form.get("max_depth") or None,
                "learning_rate": request.form.get("learning_rate") or None,
                "max_iter": request.form.get("max_iter") or None,
                "hidden_layers": request.form.get("hidden_layers") or None,
            },
            "gnn": {
                "hidden_dim": int(request.form.get("hidden_dim", 64)),
                "embedding_dim": int(request.form.get("embedding_dim", 32)),
                "dropout": float(request.form.get("dropout", 0.2)),
                "learning_rate": float(request.form.get("gnn_learning_rate", 0.005)),
                "epochs": int(request.form.get("epochs", 80)),
                "patience": int(request.form.get("patience", 12)),
                "random_seed": int(request.form.get("random_seed", 42)),
            },
            "graph": {
                "knn_edges": bool(request.form.get("knn_edges")),
                "knn_neighbors": int(request.form.get("knn_neighbors", 10)),
                "neighbor_pca_dim": int(request.form.get("neighbor_pca_dim", 16)),
                "embedding_dim": int(request.form.get("embedding_dim", 32)),
                "pca_embedding_dim": int(request.form.get("pca_embedding_dim", 8)),
                "seed": int(request.form.get("random_seed", 42)),
            },
            "fusion": {"include_gnn_probability": bool(request.form.get("include_gnn_probability"))},
            "threshold_start": float(request.form.get("threshold_start", 0.05)),
            "threshold_stop": float(request.form.get("threshold_stop", 0.59)),
            "threshold_step": float(request.form.get("threshold_step", 0.01)),
            "minimum_precision": float(request.form.get("minimum_precision", 0.20)),
            "threshold_objective": request.form.get("threshold_objective", "f1"),
        }
        # Remove empty classifier parameters so the defaults stay authoritative.
        config["classifier"] = {k: v for k, v in config["classifier"].items() if v not in (None, "")}
        try:
            experiment = start_training(
                current_app._get_current_object(),
                dataset,
                prep,
                config,
                current_user,
                request.form.get("name", "").strip(),
            )
            flash(f"Experiment EXP-{experiment.id:05d} queued. Training runs in the background.", "info")
            return redirect(url_for("admin.training", experiment_id=experiment.id))
        except Exception as exc:
            current_app.logger.exception("Training start failed")
            flash(f"Could not start training: {type(exc).__name__}: {exc}", "error")
    experiments = Experiment.query.order_by(Experiment.created_at.desc()).all()
    selected = None
    if request.args.get("experiment_id"):
        selected = Experiment.query.get(request.args.get("experiment_id", type=int))
    if selected is None and experiments:
        selected = experiments[0]
    return render_template(
        "admin/training.html",
        datasets=_datasets(),
        preprocessings=[p for p in _preprocessings() if p.status == "Completed"],
        experiments=experiments,
        selected=selected,
        scenarios=SCENARIO_NAMES,
        models=MODEL_NAMES,
        selected_json=json.dumps(selected.to_dict()) if selected else "null",
    )


@admin_bp.route("/testing", methods=["GET", "POST"])
@admin_required
def testing():
    if request.method == "POST":
        experiment = Experiment.query.get(request.form.get("experiment_id", type=int))
        dataset = Dataset.query.get(request.form.get("dataset_id", type=int))
        if not experiment or not dataset:
            flash("Select a trained model and dataset.", "error")
            return redirect(url_for("admin.testing"))
        if experiment.status != "Completed" or not experiment.artifact_path:
            flash("Only completed experiments can be evaluated.", "error")
            return redirect(url_for("admin.testing"))
        try:
            run = start_evaluation(
                current_app._get_current_object(),
                experiment,
                dataset,
                current_user,
                split=request.form.get("split", "test"),
            )
            flash(f"Evaluation #{run.id} started on the {run.split} split.", "info")
            return redirect(url_for("admin.testing", evaluation_id=run.id))
        except Exception as exc:
            current_app.logger.exception("Evaluation start failed")
            flash(f"Could not start evaluation: {type(exc).__name__}: {exc}", "error")
    runs = EvaluationRun.query.order_by(EvaluationRun.created_at.desc()).all()
    selected = None
    if request.args.get("evaluation_id"):
        selected = EvaluationRun.query.get(request.args.get("evaluation_id", type=int))
    if selected is None and runs:
        selected = runs[0]
    return render_template(
        "admin/testing.html",
        experiments=[e for e in _completed_experiments() if e.artifact_path],
        datasets=_datasets(),
        runs=runs,
        selected=selected,
    )


@admin_bp.route("/results")
@admin_required
def results():
    experiments = Experiment.query.order_by(Experiment.created_at.desc()).all()
    selected = None
    if request.args.get("experiment_id"):
        selected = Experiment.query.get(request.args.get("experiment_id", type=int))
    if selected is None:
        selected = next((e for e in experiments if e.status == "Completed"), experiments[0] if experiments else None)
    return render_template("admin/results.html", experiments=experiments, selected=selected)


@admin_bp.route("/graphs")
@admin_required
def graphs():
    experiments = _completed_experiments()
    recent_predictions = (
        Prediction.query.filter(Prediction.graph_json.isnot(None))
        .order_by(Prediction.created_at.desc())
        .limit(12)
        .all()
    )
    return render_template(
        "admin/graphs.html",
        experiments=experiments,
        experiments_json=json.dumps([e.to_dict() for e in experiments]),
        recent_predictions=recent_predictions,
    )


def _filtered_predictions(query, argv):
    user_id = argv.get("user_id", type=int)
    label = argv.get("label")
    start = argv.get("start")
    end = argv.get("end")
    search = (argv.get("search") or "").strip()
    if user_id:
        query = query.filter(Prediction.user_id == user_id)
    if label in {"Fraud", "Legitimate"}:
        query = query.filter(Prediction.predicted_label == label)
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
    if search:
        query = query.filter(
            or_(
                Prediction.transaction_id.ilike(f"%{search}%"),
                Prediction.model_name.ilike(f"%{search}%"),
            )
        )
    return query


@admin_bp.route("/users")
@admin_required
def users():
    search = (request.args.get("search") or "").strip()
    status_filter = request.args.get("status")
    query = User.query
    if search:
        query = query.filter(or_(User.full_name.ilike(f"%{search}%"), User.email.ilike(f"%{search}%")))
    if status_filter == "active":
        query = query.filter_by(active=True)
    elif status_filter == "disabled":
        query = query.filter_by(active=False)
    users = query.order_by(User.created_at.desc()).all()
    selected = None
    if request.args.get("user_id"):
        selected = User.query.get(request.args.get("user_id", type=int))
    recent_predictions = []
    user_audit = []
    if selected:
        recent_predictions = (
            Prediction.query.filter_by(user_id=selected.id)
            .order_by(Prediction.created_at.desc())
            .limit(10)
            .all()
        )
        user_audit = (
            AuditLog.query.filter_by(user_id=selected.id)
            .order_by(AuditLog.created_at.desc())
            .limit(8)
            .all()
        )
    return render_template(
        "admin/users.html",
        users=users,
        selected=selected,
        recent_predictions=recent_predictions,
        user_audit=user_audit,
    )


@admin_bp.route("/users/<int:user_id>/status", methods=["POST"])
@admin_required
def user_status(user_id: int):
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash("You cannot disable your own account.", "error")
        return redirect(url_for("admin.users", user_id=user_id))
    user.active = not user.active
    record_audit("user.status", "user", user.id, f"active={user.active}", user=current_user)
    db.session.commit()
    flash(f"{user.full_name} is now {'active' if user.active else 'disabled'}.", "success")
    return redirect(url_for("admin.users", user_id=user_id))


@admin_bp.route("/history")
@admin_required
def history():
    page = request.args.get("page", 1, type=int)
    per_page = 20
    query = _filtered_predictions(Prediction.query, request.args)
    pagination = query.order_by(Prediction.created_at.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return render_template(
        "admin/history.html",
        pagination=pagination,
        users=User.query.order_by(User.full_name).all(),
        filters=request.args,
    )


@admin_bp.route("/user-predictions")
@admin_required
def user_predictions():
    page = request.args.get("page", 1, type=int)
    query = _filtered_predictions(Prediction.query, request.args)
    pagination = query.order_by(Prediction.created_at.desc()).paginate(page=page, per_page=20, error_out=False)
    return render_template(
        "admin/user_predictions.html",
        pagination=pagination,
        users=User.query.order_by(User.full_name).all(),
        filters=request.args,
    )


@admin_bp.route("/predictions/<int:prediction_id>")
@admin_required
def prediction_detail(prediction_id: int):
    prediction = Prediction.query.get_or_404(prediction_id)
    record_audit("prediction.inspect", "prediction", prediction.id, "", user=current_user)
    db.session.commit()
    return render_template("admin/prediction_detail.html", prediction=prediction)


@admin_bp.route("/graph/<int:prediction_id>")
@admin_required
def graph_explorer(prediction_id: int):
    prediction = Prediction.query.get_or_404(prediction_id)
    return render_template("admin/graph_explorer.html", prediction=prediction)


@admin_bp.route("/models")
@admin_required
def models():
    experiments = Experiment.query.order_by(Experiment.created_at.desc()).all()
    return render_template("admin/models.html", experiments=experiments)


@admin_bp.route("/models/<int:experiment_id>/activate", methods=["POST"])
@admin_required
def activate_model(experiment_id: int):
    experiment = Experiment.query.get_or_404(experiment_id)
    if experiment.status != "Completed" or not experiment.artifact_path:
        flash("Only completed models can be activated.", "error")
        return redirect(url_for("admin.models"))
    Experiment.query.update({Experiment.is_active: False})
    experiment.is_active = True
    record_audit("model.activate", "experiment", experiment.id, experiment.model_version or "", user=current_user)
    db.session.commit()
    flash(f"EXP-{experiment.id:05d} is now the active model.", "success")
    return redirect(url_for("admin.models"))


@admin_bp.route("/audit")
@admin_required
def audit():
    logs = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(300).all()
    return render_template("admin/audit.html", logs=logs)


@admin_bp.route("/seed-demo", methods=["POST"])
@admin_required
def seed_demo():
    try:
        dataset = ensure_demo_dataset(current_app)
        flash(
            f"Synthetic demonstration dataset is available as dataset #{dataset.id}. It is clearly labelled synthetic.",
            "success",
        )
    except Exception as exc:
        flash(f"Could not create the synthetic demo dataset: {type(exc).__name__}: {exc}", "error")
    return redirect(url_for("admin.datasets"))


@admin_bp.route("/experiments/<int:experiment_id>/report.csv")
@admin_required
def download_report(experiment_id: int):
    experiment = Experiment.query.get_or_404(experiment_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Metric", "Value"])
    if (experiment.config_json or {}).get("source") == "train_ieee.py":
        writer.writerow(["Source", "IEEE-CIS chronological import"])
        writer.writerow(["Input fingerprint", experiment.config_json["import_sha256"]])
        writer.writerow(["Policy", "balanced"])
    for key, value in (experiment.metrics_json or {}).items():
        writer.writerow([key, value])
    writer.writerow([])
    writer.writerow(["Class", "Precision", "Recall", "F1-score", "Support"])
    report = experiment.classification_report_json or {}
    for key, value in report.items():
        if isinstance(value, dict):
            writer.writerow([key, value.get("precision"), value.get("recall"), value.get("f1-score"), value.get("support")])
    record_audit("report.download", "experiment", experiment.id, "", user=current_user)
    db.session.commit()
    buffer = io.BytesIO(output.getvalue().encode("utf-8"))
    return send_file(
        buffer,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"fraudshield_experiment_{experiment.id}_report.csv",
    )

# Separate benchmark workspace. Never replace an active production model.
class _Comparison(Thread):
    """Keep the comparison busy until its three reports commit together."""
    def __init__(self, process, app, root, user_id):
        super().__init__(daemon=True)
        self.process, self.app, self.root = process, app, root
        self.user_id = user_id
        self.ids = []
        self.status = None
        self.import_failed = False

    def poll(self):
        return self.status

    def run(self):
        from .ieee_import import import_results
        try:
            code = self.process.wait()
            if code != 0:
                self.status = code
                return
            with self.app.app_context():
                user = db.session.get(User, self.user_id)
                if not user or not user.is_admin or not user.is_active:
                    raise ValueError("Training administrator is no longer active.")
                self.ids, _ = import_results(self.root, user)
            self.status = 0
        except Exception:
            self.app.logger.exception("Automatic IEEE report import failed")
            self.import_failed = True
            self.status = 1


_ieee_lock = Lock()
_ieee_job = None

@admin_bp.route("/ieee", methods=["GET", "POST"])
@admin_required
def ieee():
    import subprocess
    import sys
    global _ieee_job
    root = Path(__file__).resolve().parents[1]
    folder = root / "ieee_results"
    folder.mkdir(exist_ok=True)
    ready = (root / "data" / "IEEE_clean.zip").is_file()
    with _ieee_lock:
        job = _ieee_job
        state = job.poll() if job else 0
        if request.method == "POST":
            if not ready:
                abort(400)
            if state is None:
                flash("A comparison is already running.", "warning")
            else:
                with (folder / "training.log").open("wb") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-u", str(root / "train_ieee.py")],
                        cwd=root, stdout=log, stderr=subprocess.STDOUT)
                _ieee_job = _Comparison(process, current_app._get_current_object(), root, current_user.id)
                _ieee_job.start()
            return redirect(url_for("admin.ieee"))
    path = folder / "metrics.csv"
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    # Choose before reading test scores. Keep all models visible for comparison.
    recommended = max(
        (row for row in rows if row["split"] == "validation" and row["mode"] == "balanced"),
        key=lambda row: float(row["F1"]),
        default=None,
    )
    example = None
    selection = request.args.get("transaction", "").strip()
    scores = folder / "scores.csv"
    if rows and scores.exists() and state is not None:
        with scores.open(encoding="utf-8") as stream:
            for record in csv.DictReader(stream):
                if selection and record["TransactionID"] != selection:
                    continue
                if not selection and record["isFraud"] != "1":
                    continue
                example = record
                break
    log = folder / "training.log"
    progress = log.read_text(errors="replace").splitlines()[-8:] if log.exists() else []
    return render_template("admin/ieee.html", rows=rows, recommended=recommended, example=example, selection=selection, ready=ready, running=state is None,
                           failed=bool(state), progress=progress,
                           import_failed=job and job.import_failed,
                           saved_ids=job.ids if job and state == 0 else [])

@admin_bp.get("/ieee/metrics")
@admin_required
def ieee_metrics():
    path = Path(__file__).resolve().parents[1] / "ieee_results" / "metrics.csv"
    if not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True, download_name="IEEE_comparison.csv")


@admin_bp.get("/ieee/pretrained")
@admin_required
def ieee_pretrained():
    from sage_inference import BUNDLE, predict

    value = request.args.get("transaction", "3488959").strip()
    result = predict(int(value)) if value.isascii() and value.isdecimal() and len(value)<=12 else None
    with (BUNDLE / "metrics.csv").open(encoding="utf-8") as f:
        metrics = next(csv.DictReader(f))
    return render_template("admin/pretrained.html", result=result, value=value, metrics=metrics)


@admin_bp.post("/ieee/import")
@admin_required
def import_ieee():
    from .ieee_import import import_results

    with _ieee_lock:
        if _ieee_job is not None and _ieee_job.poll() is None:
            flash("Wait for IEEE training to finish before importing.", "warning")
            return redirect(url_for("admin.ieee"))
        try:
            ids, created = import_results(Path(__file__).resolve().parents[1], current_user)
        except FileNotFoundError:
            flash("Keep data/IEEE_clean.zip and both metrics.csv and scores.csv in ieee_results before importing.", "error")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            db.session.rollback()
            flash(f"Import cancelled. Check the IEEE files. {exc}", "error")
        except Exception:
            db.session.rollback()
            current_app.logger.exception("IEEE results import failed")
            flash("Import failed. Check the server log.", "error")
        else:
            message = "Imported" if created else "Already imported"
            flash(message + " " + ", ".join(f"EXP-{i:05d}" for i in ids), "success")
            return redirect(url_for("admin.results", experiment_id=ids[-1]))
    return redirect(url_for("admin.results"))
