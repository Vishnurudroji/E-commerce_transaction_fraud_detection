"""Single and batch inference with artifact-consistent feature fusion."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .explain import explain_model, graph_evidence
from .graph_builder import build_inference_graph
from .preprocessing import FeaturePipeline
from .schema import engineer_features


def _canonical_row(payload: dict[str, Any]) -> pd.DataFrame:
    fields = {
        "transaction_id": payload.get("transaction_id") or payload.get("Transaction ID") or "",
        "customer_id": payload.get("customer_id") or payload.get("Customer ID") or "",
        "amount": payload.get("amount", payload.get("transaction_amount", 0)),
        "timestamp": payload.get("timestamp") or payload.get("transaction_date") or "",
        "payment_method": payload.get("payment_method", "unknown"),
        "product_category": payload.get("product_category", "unknown"),
        "quantity": payload.get("quantity", 1),
        "customer_age": payload.get("customer_age"),
        "customer_location": payload.get("customer_location", "unknown"),
        "device": payload.get("device", "unknown"),
        "ip": payload.get("ip", "unknown"),
        "shipping_address": payload.get("shipping_address", "unknown"),
        "billing_address": payload.get("billing_address", "unknown"),
        "account_age": payload.get("account_age_days", payload.get("account_age")),
        "transaction_hour": payload.get("transaction_hour"),
    }
    return pd.DataFrame([fields])


def _input_schema() -> dict[str, str]:
    keys = [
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
    ]
    return {key: key for key in keys}


def _risk(probability: float, threshold: float) -> tuple[str, str]:
    if probability >= threshold:
        return "Fraud", "High"
    if probability >= max(0.30, threshold * 0.65):
        return "Legitimate", "Review"
    return "Legitimate", "Low"


def _artifact_meta(experiment) -> dict[str, Any]:
    if not experiment.artifact_path:
        raise ValueError("This experiment has no saved model artifact.")
    meta_path = Path(experiment.artifact_path).parent / "meta.json"
    if not meta_path.exists():
        raise ValueError("The experiment artifact manifest is missing.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def predict_single(experiment, payload: dict[str, Any], reference_frame: pd.DataFrame | None = None) -> dict[str, Any]:
    meta = _artifact_meta(experiment)
    preprocessing = experiment.preprocessing
    if preprocessing is None or not preprocessing.processed_path or not preprocessing.artifact_path:
        raise ValueError("The experiment is missing its preprocessing artifacts.")
    pipeline: FeaturePipeline = FeaturePipeline.load(preprocessing.artifact_path)
    raw = _canonical_row(payload)
    engineered = engineer_features(raw, _input_schema())
    started = time.perf_counter()
    kind = meta["kind"]
    graph_payload = None
    target_node = None
    inference_bundle = None
    gnn_probability = None
    embeddings = None

    if kind == "tabular":
        model = joblib.load(experiment.artifact_path)
        X = pipeline.transform(engineered)
        probability = float(model.predict_proba(X)[0, 1])
        threshold = float(experiment.threshold or 0.5)
        background = np.load(Path(experiment.artifact_path).parent / "background.npy")
        explanation = explain_model(model, meta.get("classifier"), pipeline.feature_names, X[0], background)
        explanation["feature_values"] = engineered.iloc[0].to_dict()
    else:
        if reference_frame is None:
            reference_frame = pd.read_csv(preprocessing.processed_path)
        graph_config = {
            **(meta.get("graph_schema", {})),
            "seed": 42,
            "knn_edges": meta.get("graph_schema", {}).get("knn", {}).get("enabled", True),
            "knn_neighbors": meta.get("graph_schema", {}).get("knn", {}).get("k", 10),
            "neighbor_pca_dim": meta.get("graph_schema", {}).get("knn", {}).get("pca_dim", 16),
        }
        # The target row has no label; give it a neutral placeholder for graph construction.
        target_row = engineered.copy()
        target_row["__target"] = 0
        target_row["__split"] = "inference"
        inference_bundle, target_node = build_inference_graph(
            reference_frame, pipeline, target_row, graph_config
        )
        gnn_meta = meta.get("gnn_config", {})
        from .gnn import load_gnn_model, predict_bundle

        gnn_model, gnn_config = load_gnn_model(
            Path(experiment.artifact_path).parent / "gnn.pt",
            in_dim=inference_bundle.node_features.shape[1],
            with_head=True,
        )
        probs, embs = predict_bundle(gnn_model, inference_bundle, with_head=True)
        target_offset = target_node - int(inference_bundle.entity_schema.get("transaction_nodes", 0))
        # target_node is the transaction index in the combined frame.
        txn_nodes = inference_bundle.transaction_nodes
        target_position = int(np.where(txn_nodes == target_node)[0][0]) if target_node in txn_nodes else len(txn_nodes) - 1
        gnn_probability = float(probs[target_position])
        embeddings = embs[target_position]

        if kind == "gnn":
            probability = gnn_probability
            threshold = float(experiment.threshold or 0.5)
            explanation = graph_evidence(inference_bundle.subgraph(target_node))
            explanation["method"] = "graph_neighbourhood"
            explanation["method_label"] = "Graph neighbourhood evidence"
        else:
            payload_model = joblib.load(experiment.artifact_path)
            classifier = payload_model["classifier"]
            pca = payload_model["pca"]
            fusion = payload_model["fusion"]
            X = pipeline.transform(engineered)
            reduced = pca.transform(np.asarray(embeddings).reshape(1, -1))
            parts = [X, reduced.astype(np.float32)]
            if fusion.get("include_gnn_probability"):
                parts.append(np.asarray([[gnn_probability]], dtype=np.float32))
            fused = np.hstack(parts)
            probability = float(classifier.predict_proba(fused)[0, 1])
            threshold = float(experiment.threshold or 0.5)
            background = np.load(Path(experiment.artifact_path).parent / "background.npy")
            explanation = explain_model(
                classifier,
                meta.get("classifier"),
                pipeline.feature_names + [f"gnn_pca_{i}" for i in range(reduced.shape[1])]
                + (["gnn_probability"] if fusion.get("include_gnn_probability") else []),
                fused[0],
                background,
            )
            explanation["graph_evidence"] = graph_evidence(inference_bundle.subgraph(target_node))
        graph_payload = inference_bundle.subgraph(target_node)

    latency = (time.perf_counter() - started) * 1000
    label, risk = _risk(probability, threshold)
    return {
        "probability": round(probability, 6),
        "threshold": round(threshold, 4),
        "predicted_label": label,
        "risk_level": risk,
        "scenario": experiment.scenario,
        "model": experiment.model_name,
        "model_version": experiment.model_version,
        "experiment_id": experiment.id,
        "transaction_id": str(payload.get("transaction_id") or raw.iloc[0]["transaction_id"]),
        "latency_ms": round(latency, 3),
        "explanation": explanation,
        "graph": graph_payload,
        "features": {
            key: (None if pd.isna(value) else value)
            for key, value in engineered.iloc[0].to_dict().items()
            if not str(key).startswith("__")
        },
        "gnn_probability": round(gnn_probability, 6) if gnn_probability is not None else None,
    }
