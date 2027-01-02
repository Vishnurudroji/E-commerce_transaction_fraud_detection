"""End-to-end smoke test of the training orchestration on a small sample."""
from __future__ import annotations

import json
import pytest
from app.ml.pipeline import score_saved_split, evaluate_predictions
from pathlib import Path

from app.demo_data import generate_frame
from app.ml.pipeline import run_training
from app.ml.preprocessing import prepare_processed_frame


@pytest.mark.parametrize("scenario,include_prob", [("tabular", False), ("gnn", False), ("hybrid", False), ("hybrid", True)])
def test_saved_model_replays_training_metrics(tmp_path: Path, scenario, include_prob):
    frame = generate_frame(rows=220, seed=5)
    processed, pipeline, report = prepare_processed_frame(
        frame,
        {
            "validation_size": 0.15,
            "test_size": 0.15,
            "drop_duplicates": True,
            "max_categories": 12,
            "random_seed": 42,
        },
    )
    processed_path = tmp_path / "processed.csv"
    processed.to_csv(processed_path, index=False)
    artifact_path = tmp_path / "preprocessing.joblib"
    pipeline.save(artifact_path)

    config = {
        "scenario": scenario,
        "graph": {"knn_edges": False},
        "gnn": {"epochs": 3},
        "fusion": {"include_gnn_probability": include_prob},
        "model": "random_forest",
        "random_seed": 42,
        "imbalance": {"method": "none"},
        "classifier": {"n_estimators": 12, "max_depth": 6},
        "threshold_start": 0.05,
        "threshold_stop": 0.6,
        "threshold_step": 0.05,
        "minimum_precision": 0.2,
        "threshold_objective": "f1",
    }
    logs: list[str] = []
    result = run_training(
        str(processed_path),
        str(artifact_path),
        config,
        str(tmp_path / "model"),
        log=logs.append,
        experiment_id=1,
    )

    labels, scores = score_saved_split(str(processed_path), str(artifact_path), result["artifact_path"], "test")
    replay = evaluate_predictions(labels, scores, result["threshold"]["threshold"])
    assert replay["confusion_matrix"]["matrix"] == result["confusion_matrix"]["matrix"]
    for key in ("roc_auc", "pr_auc", "f1"):
        assert replay["metrics"][key] == pytest.approx(result["metrics"][key])
    assert result["scenario"] == scenario
    if scenario != "tabular":
        return
    assert result["model_name"] == "Random Forest"
    metrics = result["metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "support"):
        assert key in metrics
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= result["threshold"]["threshold"] <= 1
    assert result["graph_schema"] == {}
    assert result["confusion_matrix"]["matrix"]
    assert result["roc"]["x"] and result["roc"]["y"]
    assert result["pr"]["recall"] and result["pr"]["precision"]
    assert result["artifact_path"] and Path(result["artifact_path"]).exists()
    assert Path(result["artifact_path"]).parent.joinpath("meta.json").exists()

    meta = json.loads(Path(result["artifact_path"]).parent.joinpath("meta.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "tabular"
    assert meta["resampling"]["applied_to"] == "train_only"
    assert logs, "training log should not be empty"
    assert report["feature_count"] > 0
