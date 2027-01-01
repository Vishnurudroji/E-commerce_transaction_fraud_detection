"""Threshold optimisation and evaluation metrics.

Threshold selection is always performed on validation predictions. The test
partition is only used after the threshold has been frozen.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

THRESHOLD_KEY_SCENARIO_2 = "scenario2_gnn/GraphSAGE"


def optimize_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    start: float = 0.05,
    stop: float = 0.59,
    step: float = 0.01,
    minimum_precision: float = 0.20,
    objective: str = "f1",
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.size == 0 or probabilities.size != y_true.size:
        raise ValueError("Validation labels and probabilities must be non-empty and aligned.")
    start = max(0.0, min(0.999, float(start)))
    stop = max(start, min(0.999, float(stop)))
    step = max(0.001, float(step))
    thresholds = np.arange(start, stop + step / 2, step)
    candidates: list[dict[str, Any]] = []
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        candidates.append(
            {
                "threshold": round(float(threshold), 4),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "predicted_fraud": int(pred.sum()),
            }
        )
    feasible = [c for c in candidates if c["precision"] >= minimum_precision]
    constraint_met = bool(feasible)
    pool = feasible or candidates
    if objective == "recall":
        best = max(pool, key=lambda c: (c["recall"], c["f1"], c["precision"]))
    elif objective == "precision":
        best = max(pool, key=lambda c: (c["precision"], c["f1"], c["recall"]))
    else:
        best = max(pool, key=lambda c: (c["f1"], c["precision"], c["recall"]))
    # Keep a compact frontier for charts.
    frontier = candidates[:: max(1, len(candidates) // 60)]
    return {
        **best,
        "constraint_met": constraint_met,
        "minimum_precision": minimum_precision,
        "objective": objective,
        "start": start,
        "stop": stop,
        "step": step,
        "fallback_policy": None
        if constraint_met
        else "No threshold met the precision constraint; the best unconstrained F1 threshold is reported.",
        "frontier": frontier,
    }


def _downsample(x: list[float] | np.ndarray, y: list[float] | np.ndarray, limit: int = 80) -> dict[str, list[float]]:
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    if xs.size > limit:
        idx = np.linspace(0, xs.size - 1, limit).astype(int)
        xs, ys = xs[idx], ys[idx]
    return {"x": [round(float(v), 6) for v in xs], "y": [round(float(v), 6) for v in ys]}


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    training_seconds: float | None = None,
    inference_latency_ms: float | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    pred = (probabilities >= float(threshold)).astype(int)
    labels = [0, 1]
    cm = confusion_matrix(y_true, pred, labels=labels)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    report = classification_report(
        y_true, pred, labels=labels, target_names=["Legitimate", "Fraud"], output_dict=True, zero_division=0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    accuracy = float(accuracy_score(y_true, pred))
    precision = float(precision_score(y_true, pred, zero_division=0))
    recall = float(recall_score(y_true, pred, zero_division=0))
    f1 = float(f1_score(y_true, pred, zero_division=0))
    roc_auc = None
    pr_auc = None
    roc = {"fpr": [], "tpr": []}
    pr = {"recall": [], "precision": []}
    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, probabilities))
        fpr_curve, tpr_curve, _ = roc_curve(y_true, probabilities)
        roc = _downsample(fpr_curve, tpr_curve)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, probabilities)
        pr_points = _downsample(rec_curve, prec_curve)
        pr = {"recall": pr_points["x"], "precision": pr_points["y"]}
        pr_auc = float(average_precision_score(y_true, probabilities))
    support = int(len(y_true))
    metrics = {
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "support": support,
        "fraud_support": int(y_true.sum()),
        "legitimate_support": int((y_true == 0).sum()),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "predicted_fraud": int(pred.sum()),
        "predicted_legitimate": int((pred == 0).sum()),
        "training_seconds": round(float(training_seconds), 3) if training_seconds is not None else None,
        "inference_latency_ms": round(float(inference_latency_ms), 4) if inference_latency_ms is not None else None,
        "threshold": round(float(threshold), 4),
        "evaluation_type": "held_out_test" if support else "empty",
    }
    return {
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["Legitimate", "Fraud"],
            "matrix": cm.tolist(),
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },
        "classification_report": report,
        "roc": roc,
        "pr": pr,
    }


def model_version(scenario: str, model: str, experiment_id: int) -> str:
    prefix = {"tabular": "TAB", "gnn": "GNN", "hybrid": "HYB"}.get(scenario, "MDL")
    return f"{prefix}-v{experiment_id}"
