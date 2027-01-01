"""Per-prediction explanation helpers.

Tree models use SHAP TreeExplainer. The ANN uses occlusion-based local
sensitivity, which is explicitly labelled as not being SHAP.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _top_contributions(names: list[str], values: np.ndarray, limit: int = 8) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(np.abs(values))[::-1][:limit]
    output = []
    for index in order:
        value = float(values[index])
        output.append(
            {
                "feature": names[index] if index < len(names) else f"feature_{index}",
                "contribution": round(value, 6),
                "direction": "increases fraud risk" if value > 0 else "decreases fraud risk",
            }
        )
    return output


def explain_tree(model, names: list[str], row: np.ndarray) -> dict[str, Any]:
    try:
        import shap
    except ImportError:
        return {
            "method": "unavailable",
            "method_label": "SHAP unavailable",
            "note": "The shap package is not installed; no per-feature explanation is shown.",
            "contributions": [],
        }
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(row.reshape(1, -1))
        base = explainer.expected_value
        if isinstance(values, list):
            selected = np.asarray(values[1] if len(values) > 1 else values[0])
            if isinstance(base, (list, np.ndarray)):
                base = base[1] if len(base) > 1 else base[0]
        else:
            array = np.asarray(values)
            if array.ndim == 3:
                selected = array[0, :, 1] if array.shape[2] > 1 else array[0, :, 0]
                if isinstance(base, (list, np.ndarray)) and np.asarray(base).size > 1:
                    base = np.asarray(base).reshape(-1)[1]
            elif array.ndim == 2:
                selected = array[0]
            else:
                selected = array
        selected = np.asarray(selected).reshape(-1)
        contributions = _top_contributions(names, selected)
        return {
            "method": "shap_tree",
            "method_label": "SHAP TreeExplainer",
            "note": "Signed SHAP values for the fraud class. Positive values push the prediction toward fraud.",
            "base_value": round(float(np.asarray(base).reshape(-1)[0]), 6) if base is not None else None,
            "contributions": contributions,
        }
    except Exception as exc:
        return {
            "method": "unavailable",
            "method_label": "SHAP explanation unavailable",
            "note": f"The tree explainer could not run for this row: {type(exc).__name__}.",
            "contributions": [],
        }


def explain_occlusion(model, names: list[str], row: np.ndarray, background: np.ndarray) -> dict[str, Any]:
    baseline = np.asarray(background, dtype=float).reshape(-1)
    if baseline.size != row.size:
        baseline = np.zeros_like(row)
    current = float(model.predict_proba(row.reshape(1, -1))[0, 1])
    contributions = []
    for index in range(row.size):
        perturbed = row.copy()
        perturbed[index] = baseline[index]
        prob = float(model.predict_proba(perturbed.reshape(1, -1))[0, 1])
        contributions.append(float(current - prob))
    values = np.asarray(contributions)
    return {
        "method": "occlusion_sensitivity",
        "method_label": "Occlusion-based local sensitivity",
        "note": (
            "For the ANN, each transformed input is replaced by its training median and the probability change is "
            "reported. This is a model-agnostic local sensitivity check, not SHAP and not a causal explanation."
        ),
        "base_value": None,
        "contributions": _top_contributions(names, values),
    }


def explain_model(model, model_name: str, names: list[str], row: np.ndarray, background: np.ndarray) -> dict[str, Any]:
    if model_name in {"random_forest", "gradient_boosting"}:
        return explain_tree(model, names, row)
    return explain_occlusion(model, names, row, background)


def graph_evidence(graph_json: dict[str, Any]) -> dict[str, Any]:
    nodes = graph_json.get("nodes", []) if graph_json else []
    edges = graph_json.get("edges", []) if graph_json else []
    entities: dict[str, list[str]] = {}
    for node in nodes:
        if node.get("type") != "transaction":
            entities.setdefault(node.get("type", "entity"), []).append(str(node.get("label", "")))
    similar = sum(1 for edge in edges if edge.get("title") == "similar transaction")
    return {
        "method": "graph_neighbourhood",
        "method_label": "Graph neighbourhood evidence",
        "note": (
            "Neighbourhoods come from the stored dataset graph. They are associative evidence, not proof of fraud."
        ),
        "entities": {k: v[:6] for k, v in entities.items()},
        "similar_transaction_edges": similar,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }
