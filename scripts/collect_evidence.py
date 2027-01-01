"""Collect a verified evidence snapshot from the development database.

Run from the project root:

    python scripts/collect_evidence.py

The script never invents values. It reads only rows that were produced by real
preprocessing, training, evaluation and prediction runs, and writes the same
numbers to ``evidence/evidence.json`` and ``evidence/RESULTS.md``.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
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


def normalise_pr(value):
    """Older rows stored PR curves as {x, y}; expose {recall, precision}."""
    if isinstance(value, dict) and "x" in value and "y" in value and "recall" not in value:
        return {"recall": value.get("x", []), "precision": value.get("y", [])}
    return value


def main() -> int:
    app = create_app("development")
    with app.app_context():
        # Repair the curve payload shape so the UI can always render it.
        repaired = 0
        for model in (Experiment, EvaluationRun):
            for row in model.query.all():
                fixed = normalise_pr(row.pr_json)
                if fixed != row.pr_json:
                    row.pr_json = fixed
                    repaired += 1
        db.session.commit()

        dataset_rows = []
        for dataset in Dataset.query.order_by(Dataset.id).all():
            prep = (
                PreprocessingRun.query.filter_by(dataset_id=dataset.id, status="Completed")
                .order_by(PreprocessingRun.id.desc())
                .first()
            )
            dataset_rows.append(
                {
                    "id": dataset.id,
                    "name": dataset.name,
                    "description": dataset.description,
                    "category": dataset.category,
                    "rows": dataset.row_count,
                    "columns": dataset.column_count,
                    "is_synthetic": bool(dataset.is_synthetic),
                    "status": dataset.status,
                    "class_distribution": dataset.class_distribution_json,
                    "validation": dataset.validation_json,
                    "preprocessing": None
                    if prep is None
                    else {
                        "id": prep.id,
                        "rows_before": prep.rows_before,
                        "rows_after": prep.rows_after,
                        "train_rows": prep.train_rows,
                        "validation_rows": prep.validation_rows,
                        "test_rows": prep.test_rows,
                        "report": prep.report_json,
                        "completed_at": prep.completed_at.isoformat() if prep.completed_at else None,
                    },
                }
            )

        experiments = []
        for exp in Experiment.query.order_by(Experiment.id).all():
            experiments.append(
                {
                    "id": exp.id,
                    "name": exp.name,
                    "scenario": exp.scenario,
                    "model_name": exp.model_name,
                    "model_version": exp.model_version,
                    "status": exp.status,
                    "is_active": bool(exp.is_active),
                    "threshold": exp.threshold,
                    "train_seconds": exp.train_seconds,
                    "inference_latency_ms": exp.inference_latency_ms,
                    "artifact_path": exp.artifact_path,
                    "artifact_size": exp.artifact_size,
                    "metrics": exp.metrics_json,
                    "confusion_matrix": exp.confusion_matrix_json,
                    "threshold_report": exp.threshold_json,
                    "has_roc": bool((exp.roc_json or {}).get("x")),
                    "has_pr": bool((exp.pr_json or {}).get("recall")),
                    "graph_schema": exp.graph_schema_json,
                    "loss_curve_points": len((exp.loss_curve_json or {}).get("epoch", []))
                    if isinstance(exp.loss_curve_json, dict)
                    else 0,
                    "error": exp.error,
                }
            )

        evaluations = []
        for run in EvaluationRun.query.order_by(EvaluationRun.id).all():
            evaluations.append(
                {
                    "id": run.id,
                    "experiment_id": run.experiment_id,
                    "split": run.split,
                    "status": run.status,
                    "threshold": run.threshold,
                    "sample_count": run.sample_count,
                    "correct_count": run.correct_count,
                    "incorrect_count": run.incorrect_count,
                    "fraud_predictions": run.fraud_predictions,
                    "legitimate_predictions": run.legitimate_predictions,
                    "duration_seconds": run.duration_seconds,
                    "metrics": run.metrics_json,
                    "error": run.error,
                }
            )

        predictions = Prediction.query.order_by(Prediction.id).all()
        prediction_rows = []
        for p in predictions:
            explanation = p.explanation_json or {}
            graph = p.graph_json or {}
            prediction_rows.append(
                {
                    "id": p.id,
                    "transaction_id": p.transaction_id,
                    "scenario": p.scenario,
                    "model_name": p.model_name,
                    "model_version": p.model_version,
                    "threshold": p.threshold,
                    "probability": p.probability,
                    "predicted_label": p.predicted_label,
                    "risk_level": p.risk_level,
                    "source": p.source,
                    "latency_ms": p.latency_ms,
                    "explanation_method": explanation.get("method"),
                    "explanation_terms": len(explanation.get("contributions") or explanation.get("neighbours") or []),
                    "graph_nodes": len(graph.get("nodes") or []),
                    "graph_edges": len(graph.get("edges") or []),
                    "created_at": p.created_at.isoformat() if p.created_at else None,
                }
            )

        batch_jobs = [
            {
                "id": b.id,
                "status": b.status,
                "total_rows": b.total_rows,
                "processed_rows": b.processed_rows,
                "failed_rows": b.failed_rows,
                "has_results": bool(b.results_path),
                "error": b.error,
            }
            for b in BatchJob.query.order_by(BatchJob.id).all()
        ]

        snapshot = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "database": app.config.get("SQLALCHEMY_DATABASE_URI"),
            "demo_accounts": [
                {"email": u.email, "role": u.role, "active": bool(u.active)}
                for u in User.query.order_by(User.id).all()
            ],
            "repaired_curve_rows": repaired,
            "datasets": dataset_rows,
            "experiments": experiments,
            "evaluations": evaluations,
            "predictions": prediction_rows,
            "batch_jobs": batch_jobs,
        }

    evidence_dir = ROOT / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "evidence.json").write_text(
        json.dumps(snapshot, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Recorded Evidence",
        "",
        f"Generated: {snapshot['generated_at']}",
        "",
        "Every value below was read from the development SQLite database after real",
        "preprocessing, training, evaluation and prediction runs. The dataset is the",
        "deterministic **synthetic demo dataset**, so these numbers demonstrate that the",
        "pipeline works; they are not real-world fraud performance estimates.",
        "",
        "## Datasets",
        "",
        "| ID | Name | Rows | Columns | Synthetic | Status |",
        "|---|---|---|---|---|---|",
    ]
    for d in dataset_rows:
        lines.append(
            f"| {d['id']} | {d['name']} | {d['rows']} | {d['columns']} | {'yes' if d['is_synthetic'] else 'no'} | {d['status']} |"
        )

    lines += ["", "## Preprocessing", ""]
    for d in dataset_rows:
        prep = d["preprocessing"]
        if not prep:
            lines.append(f"- Dataset {d['id']}: no completed preprocessing run.")
            continue
        dist = (prep.get("report") or {}).get("split_distribution") or {}
        lines.append(
            f"- Dataset {d['id']}: {prep['rows_before']} rows in, {prep['rows_after']} rows kept; "
            f"train {prep['train_rows']}, validation {prep['validation_rows']}, test {prep['test_rows']}; "
            f"split report {dist}."
        )

    lines += [
        "",
        "## Experiments (held-out test metrics after validation-only thresholding)",
        "",
        "| ID | Scenario | Model | Status | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in experiments:
        m = e["metrics"] or {}
        lines.append(
            "| {id} | {scenario} | {model} | {status} | {thr} | {acc} | {prec} | {rec} | {f1} | {roc} | {pr} |".format(
                id=e["id"],
                scenario=e["scenario"],
                model=e["model_name"],
                status=e["status"],
                thr=e["threshold"],
                acc=m.get("accuracy"),
                prec=m.get("precision"),
                rec=m.get("recall"),
                f1=m.get("f1"),
                roc=m.get("roc_auc"),
                pr=m.get("pr_auc"),
            )
        )

    lines += [
        "",
        "## Separate test evaluations",
        "",
        "| ID | Experiment | Split | Status | Samples | Threshold | F1 | Accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in evaluations:
        m = run["metrics"] or {}
        lines.append(
            f"| {run['id']} | {run['experiment_id']} | {run['split']} | {run['status']} | "
            f"{run['sample_count']} | {run['threshold']} | {m.get('f1')} | {m.get('accuracy')} |"
        )

    lines += [
        "",
        "## Stored predictions",
        "",
        f"Total stored predictions: **{len(prediction_rows)}**.",
        "",
        "| ID | Transaction | Scenario | Probability | Label | Risk | Explanation | Graph nodes | Graph edges |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in prediction_rows:
        lines.append(
            f"| {p['id']} | {p['transaction_id']} | {p['scenario']} | {p['probability']} | "
            f"{p['predicted_label']} | {p['risk_level']} | {p['explanation_method']} | "
            f"{p['graph_nodes']} | {p['graph_edges']} |"
        )

    lines += ["", "## Batch jobs", ""]
    if batch_jobs:
        for b in batch_jobs:
            lines.append(
                f"- Job {b['id']}: {b['status']}, {b['processed_rows']}/{b['total_rows']} rows, "
                f"{b['failed_rows']} failed, results stored: {'yes' if b['has_results'] else 'no'}."
            )
    else:
        lines.append("- No batch job rows are stored in this database snapshot.")

    lines += ["", "Machine-readable copy: `evidence/evidence.json`.", ""]
    (evidence_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {evidence_dir / 'evidence.json'}")
    print(f"Wrote {evidence_dir / 'RESULTS.md'}")
    print(f"Datasets: {len(dataset_rows)} | Experiments: {len(experiments)} | "
          f"Evaluations: {len(evaluations)} | Predictions: {len(prediction_rows)} | "
          f"Batch jobs: {len(batch_jobs)} | Repaired curve rows: {repaired}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
