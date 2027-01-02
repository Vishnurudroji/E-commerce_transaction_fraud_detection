"""Experiment orchestration for the three FraudShield scenarios."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .classifiers import MODEL_NAMES, SCENARIO_NAMES, predict_probability, train_classifier
from .evaluation import evaluate_predictions, model_version, optimize_threshold
from .gnn import load_gnn_model, predict_bundle, save_gnn_state, train_gnn
from .graph_builder import build_graph
from .preprocessing import FeaturePipeline, apply_resampling

LogFn = Callable[[str], None]

THRESHOLD_KEYS = (
    "threshold_start",
    "threshold_stop",
    "threshold_step",
    "minimum_precision",
    "threshold_objective",
)


def _noop(_: str) -> None:
    return None


def _threshold_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "start": float(config.get("threshold_start", 0.05)),
        "stop": float(config.get("threshold_stop", 0.59)),
        "step": float(config.get("threshold_step", 0.01)),
        "minimum_precision": float(config.get("minimum_precision", 0.20)),
        "objective": str(config.get("threshold_objective", "f1")),
    }


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _load_frames(processed_path: str, artifact_path: str):
    frame = pd.read_csv(processed_path)
    if "__target" not in frame.columns or "__split" not in frame.columns:
        raise ValueError("Processed dataset is missing __target or __split.")
    pipeline: FeaturePipeline = FeaturePipeline.load(artifact_path)
    X = pipeline.transform(frame)
    y = frame["__target"].astype(int).to_numpy()
    splits = frame["__split"].astype(str).to_numpy()
    return frame, pipeline, X, y, splits


def run_training(
    processed_path: str,
    preprocessing_artifact_path: str,
    config: dict[str, Any],
    artifact_dir: str,
    log: LogFn | None = None,
    experiment_id: int = 0,
) -> dict[str, Any]:
    log = log or _noop
    scenario = str(config.get("scenario", "tabular"))
    model_key = str(config.get("model", "random_forest"))
    if scenario not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario: {scenario}")
    if scenario in {"tabular", "hybrid"} and model_key not in MODEL_NAMES:
        raise ValueError(f"Unknown classifier: {model_key}")
    if scenario == "gnn":
        model_key = "graphsage"
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    frame, pipeline, X, y, splits = _load_frames(processed_path, preprocessing_artifact_path)
    train_mask = splits == "train"
    val_mask = splits == "validation"
    test_mask = splits == "test"
    if train_mask.sum() == 0:
        raise ValueError("No training rows are available in the processed dataset.")
    if test_mask.sum() == 0:
        log("No test split was found; evaluation will fall back to the validation partition.")
        test_mask = val_mask if val_mask.sum() else train_mask
    log(f"Loaded processed dataset with {len(frame):,} rows and {X.shape[1]} transformed features.")
    log(f"Scenario: {SCENARIO_NAMES[scenario]}; classifier: {MODEL_NAMES.get(model_key, 'GraphSAGE')}.")
    log(f"Split sizes: train={int(train_mask.sum())}, validation={int(val_mask.sum())}, test={int(test_mask.sum())}.")

    result: dict[str, Any] = {
        "scenario": scenario,
        "model_key": model_key,
        "model_name": MODEL_NAMES.get(model_key, "GraphSAGE"),
        "config": _jsonable(config),
        "logs": [],
    }

    if scenario == "tabular":
        imbalance = config.get("imbalance", {"method": "smote-enn"})
        resampled = apply_resampling(
            X[train_mask],
            y[train_mask],
            method=str(imbalance.get("method", "smote-enn")),
            seed=int(config.get("random_seed", 42)),
            sampling_strategy=imbalance.get("sampling_strategy", "auto"),
        )
        for line in resampled.log:
            log(line)
            result["logs"].append(line)
        model, params, train_seconds = train_classifier(
            resampled.X, resampled.y, model_key, config.get("classifier", {})
        )
        log(f"Fitted {MODEL_NAMES[model_key]} in {train_seconds:.2f}s.")
        val_probs = predict_probability(model, X[val_mask]) if val_mask.sum() else predict_probability(model, X[train_mask])
        threshold_true = y[val_mask] if val_mask.sum() else y[train_mask]
        threshold_info = optimize_threshold(
            threshold_true, val_probs, **_threshold_kwargs(config)
        )
        log(f"Validation threshold selected: {threshold_info['threshold']}.")
        test_probs = predict_probability(model, X[test_mask])
        started = time.perf_counter()
        for _ in range(min(50, int(test_mask.sum()))):
            predict_probability(model, X[test_mask][:1])
        latency = (time.perf_counter() - started) / max(1, min(50, int(test_mask.sum()))) * 1000
        evaluation = evaluate_predictions(y[test_mask], test_probs, threshold_info["threshold"], train_seconds, latency)
        joblib.dump(model, artifact_dir / "model.joblib")
        np.save(artifact_dir / "background.npy", np.median(X[train_mask], axis=0))
        artifact_path = str(artifact_dir / "model.joblib")
        meta = {
            "kind": "tabular",
            "classifier": model_key,
            "model_params": _jsonable(params),
            "threshold": threshold_info,
            "feature_pipeline": preprocessing_artifact_path,
            "feature_names": pipeline.feature_names,
            "resampling": {
                "method": imbalance.get("method", "smote-enn"),
                "before": resampled.original_distribution,
                "after": resampled.resampled_distribution,
                "applied_to": "train_only",
            },
        }
        (artifact_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
        result.update(
            {
                "metrics": evaluation["metrics"],
                "confusion_matrix": evaluation["confusion_matrix"],
                "classification_report": evaluation["classification_report"],
                "roc": evaluation["roc"],
                "pr": evaluation["pr"],
                "threshold": threshold_info,
                "train_seconds": train_seconds,
                "inference_latency_ms": latency,
                "artifact_path": artifact_path,
                "artifact_size": (artifact_dir / "model.joblib").stat().st_size,
                "loss_curve": [],
                "feature_schema": {
                    "feature_names": pipeline.feature_names,
                    "input_metadata": pipeline.input_metadata,
                    "source": "processed_dataset",
                },
                "graph_schema": {},
                "model_version": model_version(scenario, model_key, experiment_id),
                "resampling": meta["resampling"],
            }
        )
        return _jsonable(result)

    # Scenario 2 and 3 share the GraphSAGE graph training step.
    graph_config = dict(config.get("graph", {}))
    graph_config.setdefault("seed", int(config.get("random_seed", 42)))
    gnn_config = dict(config.get("gnn", {}))
    for key in THRESHOLD_KEYS:
        if key in config:
            gnn_config[key] = config[key]
    gnn_config.setdefault("random_seed", int(config.get("random_seed", 42)))
    log("Building heterogeneous transaction/entity graph from actual rows.")
    bundle = build_graph(frame, X, y, splits, graph_config)
    log(
        f"Graph built: {bundle.num_nodes:,} nodes ({len(bundle.transaction_nodes):,} transactions), "
        f"{bundle.edge_index.shape[1]:,} directed edges."
    )
    gnn_result = train_gnn(bundle, gnn_config, with_head=True)
    for line in gnn_result.logs:
        log(line)
        result["logs"].append(line)
    save_gnn_state(gnn_result.model, artifact_dir / "gnn.pt", gnn_result.config)
    np.save(artifact_dir / "background.npy", np.median(X[train_mask], axis=0))

    if scenario == "gnn":
        threshold_info = gnn_result.threshold
        test_probs = gnn_result.probabilities[test_mask]
        eval_result = evaluate_predictions(
            y[test_mask],
            test_probs,
            float(threshold_info["threshold"]),
            gnn_result.train_seconds,
            None,
        )
        started = time.perf_counter()
        predict_bundle(gnn_result.model, bundle, with_head=True)
        latency = (time.perf_counter() - started) * 1000 / max(1, bundle.num_transactions if hasattr(bundle, "num_transactions") else len(bundle.transaction_nodes))
        meta = {
            "kind": "gnn",
            "gnn_config": gnn_result.config,
            "threshold": threshold_info,
            "threshold_key": "scenario2_gnn/GraphSAGE",
            "feature_pipeline": preprocessing_artifact_path,
            "feature_names": pipeline.feature_names,
            "graph_schema": bundle.entity_schema,
            "loss_curve": gnn_result.history,
        }
        (artifact_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
        result.update(
            {
                "metrics": eval_result["metrics"],
                "confusion_matrix": eval_result["confusion_matrix"],
                "classification_report": eval_result["classification_report"],
                "roc": eval_result["roc"],
                "pr": eval_result["pr"],
                "threshold": threshold_info,
                "train_seconds": gnn_result.train_seconds,
                "inference_latency_ms": latency,
                "artifact_path": str(artifact_dir / "gnn.pt"),
                "artifact_size": (artifact_dir / "gnn.pt").stat().st_size,
                "loss_curve": gnn_result.history,
                "feature_schema": {
                    "feature_names": pipeline.feature_names,
                    "input_metadata": pipeline.input_metadata,
                    "source": "processed_dataset",
                },
                "graph_schema": bundle.entity_schema,
                "model_version": model_version(scenario, "graphsage", experiment_id),
                "resampling": {"method": "class_weight_pos_weight", "applied_to": "train_only"},
            }
        )
        return _jsonable(result)

    # Scenario 3: fuse GraphSAGE embeddings with tabular features.
    log("Extracting GraphSAGE transaction embeddings for feature fusion.")
    embeddings = gnn_result.embeddings
    train_embeddings = embeddings[train_mask]
    pca_dim = int(graph_config.get("pca_embedding_dim", 8))
    pca_dim = max(1, min(pca_dim, train_embeddings.shape[1], train_embeddings.shape[0] - 1))
    pca = PCA(n_components=pca_dim, random_state=int(config.get("random_seed", 42)))
    pca.fit(train_embeddings)
    reduced = pca.transform(embeddings)
    include_gnn_prob = bool(config.get("fusion", {}).get("include_gnn_probability", False))
    components = [X, reduced.astype(np.float32)]
    if include_gnn_prob:
        components.append(gnn_result.probabilities.reshape(-1, 1).astype(np.float32))
    fused = np.hstack(components)
    log(f"Fused feature matrix: {fused.shape[1]} columns (tabular {X.shape[1]} + PCA {pca_dim}" + (" + GNN probability)." if include_gnn_prob else ")."))
    imbalance = config.get("imbalance", {"method": "smote-enn"})
    resampled = apply_resampling(
        fused[train_mask],
        y[train_mask],
        method=str(imbalance.get("method", "smote-enn")),
        seed=int(config.get("random_seed", 42)),
        sampling_strategy=imbalance.get("sampling_strategy", "auto"),
    )
    for line in resampled.log:
        log(line)
        result["logs"].append(line)
    model, params, train_seconds = train_classifier(
        resampled.X, resampled.y, model_key, config.get("classifier", {})
    )
    log(f"Fitted hybrid {MODEL_NAMES[model_key]} on fused features in {train_seconds:.2f}s.")
    val_probs = predict_probability(model, fused[val_mask]) if val_mask.sum() else predict_probability(model, fused[train_mask])
    threshold_true = y[val_mask] if val_mask.sum() else y[train_mask]
    threshold_info = optimize_threshold(
        threshold_true, val_probs, **_threshold_kwargs(config)
    )
    log(f"Validation threshold selected: {threshold_info['threshold']}.")
    test_probs = predict_probability(model, fused[test_mask])
    started = time.perf_counter()
    for _ in range(min(25, int(test_mask.sum()))):
        predict_probability(model, fused[test_mask][:1])
    latency = (time.perf_counter() - started) / max(1, min(25, int(test_mask.sum()))) * 1000
    evaluation = evaluate_predictions(y[test_mask], test_probs, threshold_info["threshold"], train_seconds + gnn_result.train_seconds, latency)
    joblib.dump(
        {
            "classifier": model,
            "pca": pca,
            "fusion": {
                "include_gnn_probability": include_gnn_prob,
                "pca_dim": pca_dim,
                "tabular_dim": X.shape[1],
                "fused_dim": fused.shape[1],
                "pca_components": pca.components_.tolist(),
                "pca_mean": pca.mean_.tolist(),
            },
            "classifier_name": model_key,
        },
        artifact_dir / "model.joblib",
    )
    np.save(artifact_dir / "background.npy", np.median(fused[train_mask], axis=0))
    meta = {
        "kind": "hybrid",
        "classifier": model_key,
        "model_params": _jsonable(params),
        "gnn_config": gnn_result.config,
        "threshold": threshold_info,
        "fusion": {
            "include_gnn_probability": include_gnn_prob,
            "pca_dim": pca_dim,
            "tabular_dim": X.shape[1],
            "fused_dim": fused.shape[1],
            "pca_components": pca.components_.tolist(),
            "pca_mean": pca.mean_.tolist(),
        },
        "feature_pipeline": preprocessing_artifact_path,
        "feature_names": pipeline.feature_names,
        "graph_schema": bundle.entity_schema,
        "loss_curve": gnn_result.history,
        "resampling": {
            "method": imbalance.get("method", "smote-enn"),
            "before": resampled.original_distribution,
            "after": resampled.resampled_distribution,
            "applied_to": "train_only",
        },
    }
    (artifact_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
    result.update(
        {
            "metrics": evaluation["metrics"],
            "confusion_matrix": evaluation["confusion_matrix"],
            "classification_report": evaluation["classification_report"],
            "roc": evaluation["roc"],
            "pr": evaluation["pr"],
            "threshold": threshold_info,
            "train_seconds": train_seconds + gnn_result.train_seconds,
            "inference_latency_ms": latency,
            "artifact_path": str(artifact_dir / "model.joblib"),
            "artifact_size": (artifact_dir / "model.joblib").stat().st_size,
            "loss_curve": gnn_result.history,
            "feature_schema": {
                "feature_names": pipeline.feature_names,
                "input_metadata": pipeline.input_metadata,
                "fusion": meta["fusion"],
                "source": "processed_dataset",
            },
            "graph_schema": bundle.entity_schema,
            "model_version": model_version(scenario, model_key, experiment_id),
            "resampling": meta["resampling"],
            "logs": result["logs"],
        }
    )
    return _jsonable(result)


def load_experiment_bundle(artifact_path: str, meta_path: str) -> dict[str, Any]:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    kind = meta.get("kind")
    bundle: dict[str, Any] = {"meta": meta, "kind": kind}
    if kind == "tabular":
        bundle["model"] = joblib.load(artifact_path)
    elif kind == "hybrid":
        payload = joblib.load(artifact_path)
        bundle.update(payload)
        gnn_path = str(Path(artifact_path).parent / "gnn.pt")
        model, config = load_gnn_model(gnn_path, in_dim=meta["graph_schema"]["node_feature_dim"], with_head=True)
        bundle["gnn_model"] = model
        bundle["gnn_config"] = config
    elif kind == "gnn":
        model, config = load_gnn_model(artifact_path, in_dim=meta["graph_schema"]["node_feature_dim"], with_head=True)
        bundle.update({"gnn_model": model, "gnn_config": config})
    return bundle


def score_saved_split(processed_path, preprocessing_path, artifact_path, split):
    """Replay training's feature and graph context, scoring only requested rows."""
    frame, _, X, y, splits = _load_frames(processed_path, preprocessing_path)
    mask = splits == split
    if split not in {"train", "validation", "test"} or not mask.any():
        raise ValueError("Requested split is invalid or empty.")
    saved = load_experiment_bundle(artifact_path, str(Path(artifact_path).with_name("meta.json")))
    if saved["kind"] == "tabular":
        return y[mask], predict_probability(saved["model"], X[mask])

    schema = saved["meta"]["graph_schema"]
    knn = schema["knn"]
    config = dict(seed=schema["seed"], embedding_dim=schema["embedding_dim"],
                  knn_edges=knn["enabled"], knn_neighbors=knn["k"],
                  neighbor_pca_dim=knn["pca_dim"])
    # The original model is transductive. Labels aren't needed for inference.
    graph = build_graph(frame, X, np.zeros_like(y), splits, config)
    for key in ("transaction_nodes", "entity_nodes", "edge_count", "node_feature_dim"):
        if graph.entity_schema[key] != schema[key]:
            raise ValueError(f"Rebuilt graph differs from training ({key}). Check preprocessing files.")
    del frame
    probs, embeddings = predict_bundle(saved["gnn_model"], graph, with_head=True)
    del graph
    if saved["kind"] == "gnn":
        return y[mask], probs[mask]
    reduced = saved["pca"].transform(embeddings)
    parts = [X[mask], reduced[mask].astype(np.float32)]
    if saved["fusion"]["include_gnn_probability"]:
        parts.append(probs[mask].reshape(-1, 1).astype(np.float32))
    return y[mask], predict_probability(saved["classifier"], np.hstack(parts))
