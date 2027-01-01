"""Conventional tabular classifiers used by Scenario 1 and Scenario 3."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "ann": "ANN / MLP",
}

SCENARIO_NAMES = {
    "tabular": "Scenario 1 — Tabular ML",
    "gnn": "Scenario 2 — GraphSAGE",
    "hybrid": "Scenario 3 — Hybrid GNN + ML",
}

DEFAULT_CONFIGS = {
    "random_forest": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 6,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": 42,
        "n_jobs": 2,
    },
    "gradient_boosting": {
        "n_estimators": 500,
        "learning_rate": 0.037,
        "max_depth": 7,
        "min_samples_split": 3,
        "min_samples_leaf": 5,
        "subsample": 0.688,
        "random_state": 42,
    },
    "ann": {
        "hidden_layer_sizes": (32, 32),
        "alpha": 0.0363,
        "learning_rate_init": 0.0097,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "max_iter": 600,
        "random_state": 42,
    },
}


def _clean_config(model_name: str, user_config: dict[str, Any] | None) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIGS[model_name])
    for key, value in (user_config or {}).items():
        if key in config and value not in (None, ""):
            config[key] = value
    if model_name in {"random_forest", "gradient_boosting"}:
        for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "n_jobs"):
            if config.get(key) not in (None, ""):
                config[key] = int(config[key])
        for key in ("learning_rate", "subsample"):
            if key in config and config[key] is not None:
                config[key] = float(config[key])
    if model_name == "ann":
        hidden = config.get("hidden_layer_sizes", (32, 32))
        if isinstance(hidden, str):
            hidden = tuple(int(x.strip()) for x in hidden.split(",") if x.strip())
        config["hidden_layer_sizes"] = hidden
        for key in ("alpha", "learning_rate_init", "validation_fraction"):
            if key in config:
                config[key] = float(config[key])
        config["max_iter"] = int(config.get("max_iter", 600))
    return config


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    config: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], float]:
    if model_name not in DEFAULT_CONFIGS:
        raise ValueError(f"Unknown classifier: {model_name}")
    params = _clean_config(model_name, config)
    if model_name == "random_forest":
        model = RandomForestClassifier(**params)
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(**params)
    elif model_name == "ann":
        model = MLPClassifier(**params)
    else:  # pragma: no cover
        raise ValueError(model_name)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - started
    return model, params, seconds


def predict_probability(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.ndim == 2 and probabilities.shape[1] == 2:
            return probabilities[:, 1].astype(float)
        return probabilities.reshape(-1).astype(float)
    decision = model.decision_function(X)
    return (1.0 / (1.0 + np.exp(-decision))).astype(float)
