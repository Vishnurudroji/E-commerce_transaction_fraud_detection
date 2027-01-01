"""Rebuild the demo evidence set from scratch.

Deletes only Project 6 result rows (experiments, evaluations, predictions and
batch jobs), keeps the uploaded dataset and its completed
preprocessing run, then trains all three scenarios, runs separate test
evaluations, scores a set of transactions through the real API, and exercises
the batch CSV flow.

This is a development utility, not part of the request path.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from app import create_app  # noqa: E402
from app.demo_data import generate_frame  # noqa: E402
from app.services import start_evaluation, start_training  # noqa: E402
from extensions import db  # noqa: E402
from models import (  # noqa: E402
    BatchJob,
    Dataset,
    EvaluationRun,
    Experiment,
    Prediction,
    PreprocessingRun,
    User,
)

SCENARIOS = [
    ("tabular", "random_forest", "Tabular ML - Random Forest baseline"),
    ("gnn", "graphsage", "GraphSAGE transaction graph"),
    ("hybrid", "random_forest", "Hybrid GNN embeddings + Random Forest"),
]


def wait_for(app, model, row_id, timeout=900, interval=2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with app.app_context():
            row = db.session.get(model, row_id)
            status, error = row.status, row.error
            db.session.remove()
        if status in ("Completed", "Failed"):
            return status, error
        time.sleep(interval)
    return "Timeout", "Timed out waiting for the background worker"


def main() -> int:
    app = create_app("development")
    app.config["WTF_CSRF_ENABLED"] = False

    with app.app_context():
        print("Clearing previous result rows...")
        for model in (BatchJob, Prediction, EvaluationRun, Experiment):
            deleted = model.query.delete()
            print(f"  {model.__name__}: {deleted}")
        db.session.commit()

        dataset = Dataset.query.order_by(Dataset.id).first()
        prep = (
            PreprocessingRun.query.filter_by(dataset_id=dataset.id, status="Completed")
            .order_by(PreprocessingRun.id.desc())
            .first()
        )
        admin = User.query.filter_by(role="admin").first()
        assert dataset and prep and admin, "Run seed-demo and preprocessing first"
        dataset_id, prep_id, admin_id = dataset.id, prep.id, admin.id
        print(f"Dataset {dataset_id}, preprocessing {prep_id}, admin {admin.email}")

    # ---------------------------------------------------------------- training
    experiment_ids = {}
    for scenario, model, name in SCENARIOS:
        with app.app_context():
            dataset = db.session.get(Dataset, dataset_id)
            prep = db.session.get(PreprocessingRun, prep_id)
            admin = db.session.get(User, admin_id)
            config = {
                "scenario": scenario,
                "model": model,
                "random_seed": 42,
                "imbalance": {"method": "smote-enn", "sampling_strategy": "auto"},
                "classifier": {},
                "gnn": {
                    "hidden_dim": 64,
                    "embedding_dim": 32,
                    "dropout": 0.2,
                    "learning_rate": 0.005,
                    "epochs": 60,
                    "patience": 10,
                    "random_seed": 42,
                },
                "graph": {
                    "knn_edges": True,
                    "knn_neighbors": 10,
                    "neighbor_pca_dim": 16,
                    "embedding_dim": 32,
                    "pca_embedding_dim": 8,
                    "seed": 42,
                },
                "fusion": {"include_gnn_probability": False},
                "threshold_start": 0.05,
                "threshold_stop": 0.59,
                "threshold_step": 0.01,
                "minimum_precision": 0.20,
                "threshold_objective": "f1",
            }
            exp = start_training(app, dataset, prep, config, admin, name)
            experiment_ids[scenario] = exp.id
            print(f"Training {scenario} -> experiment {exp.id}")
            db.session.remove()

        status, error = wait_for(app, Experiment, exp.id)
        with app.app_context():
            exp = db.session.get(Experiment, exp.id)
            m = exp.metrics_json or {}
            print(
                f"  {status} error={error} f1={m.get('f1')} roc={m.get('roc_auc')} "
                f"pr={m.get('pr_auc')} threshold={exp.threshold}"
            )
            if status != "Completed":
                return 1
            db.session.remove()

    # -------------------------------------------------------------- evaluation
    evaluation_ids = []
    for scenario, exp_id in experiment_ids.items():
        with app.app_context():
            exp = db.session.get(Experiment, exp_id)
            dataset = db.session.get(Dataset, dataset_id)
            admin = db.session.get(User, admin_id)
            run = start_evaluation(app, exp, dataset, admin, "test")
            evaluation_ids.append(run.id)
            print(f"Evaluating experiment {exp_id} -> run {run.id}")
            db.session.remove()
        status, error = wait_for(app, EvaluationRun, run.id)
        with app.app_context():
            run = db.session.get(EvaluationRun, run.id)
            m = run.metrics_json or {}
            print(f"  {status} error={error} f1={m.get('f1')} accuracy={m.get('accuracy')}")
            db.session.remove()

    # -------------------------------------------------------------- predictions
    client = app.test_client()
    with app.app_context():
        user_email = User.query.filter_by(role="user").first().email
    client.post("/login", data={"email": user_email, "password": "DemoUser@123"}, follow_redirects=True)

    payloads = [
        {"amount": 42.50, "transaction_hour": 14, "payment_method": "credit_card", "product_category": "books", "device": "desktop", "customer_age": 36, "account_age_days": 420, "customer_location": "London", "shipping_address": "12 Market Street", "billing_address": "12 Market Street", "ip": "203.0.113.24"},
        {"amount": 899.00, "transaction_hour": 2, "payment_method": "paypal", "product_category": "electronics", "device": "mobile", "customer_age": 22, "account_age_days": 5, "customer_location": "Glasgow", "shipping_address": "7 Station Road", "billing_address": "90 Market Street", "ip": "203.0.113.99"},
        {"amount": 240.75, "transaction_hour": 23, "payment_method": "debit_card", "product_category": "electronics", "device": "mobile", "customer_age": 41, "account_age_days": 30, "customer_location": "Leeds", "shipping_address": "4 Station Road", "billing_address": "4 Station Road", "ip": "203.0.113.41"},
        {"amount": 15.99, "transaction_hour": 11, "payment_method": "apple_pay", "product_category": "beauty", "device": "tablet", "customer_age": 29, "account_age_days": 900, "customer_location": "Bristol", "shipping_address": "22 Market Street", "billing_address": "22 Market Street", "ip": "203.0.113.17"},
        {"amount": 520.00, "transaction_hour": 4, "payment_method": "bank_transfer", "product_category": "sports", "device": "desktop", "customer_age": 55, "account_age_days": 12, "customer_location": "Manchester", "shipping_address": "18 Station Road", "billing_address": "2 Market Street", "ip": "203.0.113.66"},
    ]
    created = 0
    for scenario, exp_id in experiment_ids.items():
        for index, payload in enumerate(payloads, start=1):
            body = dict(payload)
            body["experiment_id"] = exp_id
            body["transaction_id"] = f"TXN-DEMO-{scenario.upper()}-{index:02d}"
            response = client.post("/api/project-6/fraudshield/predict", json=body)
            data = response.get_json() or {}
            if response.status_code >= 400 or not data.get("ok"):
                print(f"  prediction failed: {response.status_code} {data.get('error')}")
                continue
            created += 1
    print(f"Predictions created: {created}")

    # ------------------------------------------------------------------- batch
    frame = generate_frame(rows=25, seed=99)
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    buffer.seek(0)
    response = client.post(
        "/api/project-6/fraudshield/batch",
        data={"experiment_id": str(experiment_ids["hybrid"]), "file": (buffer, "batch_demo.csv")},
        content_type="multipart/form-data",
    )
    payload = response.get_json() or {}
    if response.status_code >= 400 or not payload.get("ok"):
        print(f"Batch start failed: {response.status_code} {payload.get('error')}")
        return 1
    batch_id = payload["data"]["batch_id"]
    print(f"Batch job {batch_id} queued with {payload['data']['total']} rows")
    wait_for(app, BatchJob, batch_id, timeout=300, interval=1)
    with app.app_context():
        job = db.session.get(BatchJob, batch_id)
        print(f"  batch {job.status}: {job.processed_rows}/{job.total_rows} rows, {job.failed_rows} failed")
        db.session.remove()

    download = client.get(f"/api/project-6/fraudshield/batch/{batch_id}/download")
    print(f"Batch download: {download.status_code} {download.mimetype} {len(download.data)} bytes")

    client.post("/logout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
