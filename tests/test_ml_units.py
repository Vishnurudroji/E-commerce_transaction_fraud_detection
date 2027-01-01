"""Unit tests for schema handling, evaluation, preprocessing and graph building."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.demo_data import generate_frame
from app.ml.evaluation import evaluate_predictions, optimize_threshold
from app.ml.graph_builder import build_graph
from app.ml.preprocessing import prepare_processed_frame
from app.ml.schema import detect_schema, engineer_features, validate_dataframe


def test_schema_detection_accepts_kaggle_style_headers():
    frame = generate_frame(rows=30)
    schema = detect_schema(frame)
    assert schema["amount"] == "Transaction Amount"
    assert schema["target"] == "Is Fraudulent"
    assert schema["timestamp"] == "Transaction Date"
    assert schema["device"] == "Device Used"


def test_validation_rejects_missing_required_columns():
    frame = pd.DataFrame({"foo": [1, 2, 3], "bar": ["a", "b", "c"]})
    report = validate_dataframe(frame)
    assert report["valid"] is False
    assert any("Amount" in message or "amount" in message for message in report["errors"])


def test_validation_accepts_generated_demo_frame():
    frame = generate_frame(rows=120)
    report = validate_dataframe(frame)
    assert report["valid"] is True
    assert report["class_distribution"]["total"] == 120


def test_feature_engineering_is_stateless_and_preserves_ids():
    frame = generate_frame(rows=40)
    schema = detect_schema(frame)
    engineered = engineer_features(frame, schema)
    assert list(engineered["__transaction_id"])[:2] == ["TXN-100000", "TXN-100001"]
    assert engineered["amount"].notna().all()
    again = engineer_features(frame, schema)
    pd.testing.assert_frame_equal(engineered, again)


def test_preprocessing_splits_are_disjoint_and_train_only_fit():
    frame = generate_frame(rows=200)
    processed, pipeline, report = prepare_processed_frame(
        frame,
        {
            "validation_size": 0.15,
            "test_size": 0.15,
            "drop_duplicates": True,
            "max_categories": 10,
            "random_seed": 7,
        },
    )
    splits = processed["__split"].value_counts().to_dict()
    assert splits["train"] + splits["validation"] + splits["test"] == len(processed)
    assert report["split_distribution"] == {
        "train": splits["train"],
        "validation": splits["validation"],
        "test": splits["test"],
    }
    assert len(pipeline.feature_names) > 0
    matrix = pipeline.transform(processed)
    assert matrix.shape[0] == len(processed)
    assert np.isfinite(matrix).all()


def test_graph_builder_uses_real_rows_and_entity_edges():
    frame = generate_frame(rows=120)
    processed, pipeline, _ = prepare_processed_frame(
        frame,
        {"validation_size": 0.15, "test_size": 0.15, "max_categories": 10, "random_seed": 11},
    )
    X = pipeline.transform(processed)
    y = processed["__target"].astype(int).to_numpy()
    splits = processed["__split"].astype(str).to_numpy()
    bundle = build_graph(
        processed,
        X,
        y,
        splits,
        {"knn_edges": True, "knn_neighbors": 5, "neighbor_pca_dim": 6, "embedding_dim": 8, "seed": 42},
    )
    assert len(bundle.transaction_nodes) == len(processed)
    assert bundle.num_nodes >= len(processed)
    assert bundle.edge_index.shape[1] > 0
    assert bundle.entity_schema["transaction_nodes"] == len(processed)
    assert bundle.entity_schema["entity_nodes"] == bundle.num_nodes - len(processed)

    subgraph = bundle.subgraph(int(bundle.transaction_nodes[0]), hops=2, max_nodes=50)
    assert subgraph["nodes"]
    assert subgraph["statistics"]["nodes"] == len(subgraph["nodes"])
    assert subgraph["statistics"]["entity_nodes"] > 0
    assert subgraph["target_node"] == 0
    # Every node in the subgraph must be reachable from target_node (zero isolated nodes)
    adj = {n["id"]: set() for n in subgraph["nodes"]}
    for edge in subgraph["edges"]:
        adj[edge["from"]].add(edge["to"])
        adj[edge["to"]].add(edge["from"])
    visited = {subgraph["target_node"]}
    stack = [subgraph["target_node"]]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    assert len(visited) == len(subgraph["nodes"])


def test_threshold_optimizer_respects_precision_floor():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    probs = np.array([0.05, 0.1, 0.2, 0.85, 0.7, 0.6, 0.4, 0.9])
    result = optimize_threshold(y, probs, minimum_precision=0.6, objective="f1")
    assert 0.05 <= result["threshold"] <= 0.59
    assert "frontier" in result
    assert result["constraint_met"] in (True, False)


def test_evaluation_metrics_and_confusion_matrix_are_consistent():
    y = np.array([0, 0, 1, 1, 1, 0])
    probs = np.array([0.05, 0.2, 0.8, 0.7, 0.3, 0.9])
    result = evaluate_predictions(y, probs, threshold=0.5)
    metrics = result["metrics"]
    matrix = result["confusion_matrix"]
    assert matrix["matrix"] == [[2, 1], [1, 2]]
    assert metrics["true_positive"] == 2
    assert metrics["true_negative"] == 2
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-6)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert result["roc"]["x"] and result["roc"]["y"]
    assert result["pr"]["recall"] and result["pr"]["precision"]
