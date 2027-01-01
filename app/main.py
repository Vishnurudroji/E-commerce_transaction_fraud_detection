"""Public landing, documentation and project-hub routes."""
from __future__ import annotations

from flask import Blueprint, current_app, redirect, render_template, url_for
from flask_login import current_user

from models import Dataset, Experiment, Prediction, User

main_bp = Blueprint("main", __name__)

PUBLIC_PROJECTS = [
    {
        "number": 1,
        "name": "Power Transformer Fault Detection",
        "domain": "Energy diagnostics",
        "status": "External module",
        "note": "This deployment ships Project 6 only. The shared shell reserves the upstream module slot.",
    },
    {
        "number": 2,
        "name": "Vaccine Demand Forecasting",
        "domain": "Healthcare operations",
        "status": "External module",
        "note": "Reserved for the unified deployment; not modified by FraudShield.",
    },
    {
        "number": 3,
        "name": "EV Charging Intrusion Detection",
        "domain": "Cybersecurity",
        "status": "External module",
        "note": "Reserved for the unified deployment; not modified by FraudShield.",
    },
    {
        "number": 4,
        "name": "Smart Health Intrusion Detection",
        "domain": "Healthcare security",
        "status": "External module",
        "note": "Reserved for the unified deployment; not modified by FraudShield.",
    },
    {
        "number": 5,
        "name": "Multimodal Transport Prediction",
        "domain": "Mobility analytics",
        "status": "External module",
        "note": "Reserved for the unified deployment; not modified by FraudShield.",
    },
    {
        "number": 6,
        "name": "FraudShield — GNN + ML Hybrid Fraud Detection",
        "domain": "Financial security",
        "status": "Active module",
        "note": "Fully implemented in this workspace.",
    },
]


@main_bp.route("/")
@main_bp.route("/project-6/")
@main_bp.route("/project-6/fraudshield/")
def index():
    stats = {
        "datasets": Dataset.query.count(),
        "experiments": Experiment.query.filter_by(status="Completed").count(),
        "predictions": Prediction.query.count(),
        "users": User.query.count(),
    }
    featured = (
        Experiment.query.filter_by(status="Completed")
        .order_by(Experiment.completed_at.desc())
        .first()
    )
    latest_dataset = Dataset.query.order_by(Dataset.created_at.desc()).first()
    return render_template(
        "public/index.html",
        stats=stats,
        featured=featured,
        latest_dataset=latest_dataset,
    )


@main_bp.route("/project-6/fraudshield/projects")
def projects():
    return render_template("public/projects.html", projects=PUBLIC_PROJECTS)


@main_bp.route("/project-6/fraudshield/docs")
def docs():
    return render_template("public/docs.html")


@main_bp.route("/project-6/fraudshield/methodology")
def methodology():
    return render_template("public/methodology.html")


@main_bp.route("/project-6/fraudshield/access")
def access():
    if current_user.is_authenticated:
        return redirect(url_for("auth.dashboard_redirect"))
    return redirect(url_for("auth.login"))
