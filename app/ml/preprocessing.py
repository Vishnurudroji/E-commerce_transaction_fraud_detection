"""Leakage-aware preprocessing and resampling utilities."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .schema import (
    FEATURE_COLUMNS,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    _coerce_target,
    class_distribution,
    detect_schema,
    engineer_features,
)


@dataclass
class FeaturePipeline:
    """A fitted preprocessing bundle. Only ever fitted on training rows."""

    max_categories: int = 25
    random_seed: int = 42
    preprocessor: Pipeline | None = None
    feature_names: list[str] = field(default_factory=list)
    input_metadata: dict[str, Any] = field(default_factory=dict)

    def _make(self) -> Pipeline:
        numeric = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler()),
            ]
        )
        categorical = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        max_categories=self.max_categories,
                        min_frequency=2,
                    ),
                ),
            ]
        )
        return Pipeline(
            steps=[
                (
                    "columns",
                    ColumnTransformer(
                        transformers=[
                            ("num", numeric, MODEL_NUMERIC_FEATURES),
                            ("cat", categorical, MODEL_CATEGORICAL_FEATURES),
                        ],
                        remainder="drop",
                        verbose_feature_names_out=False,
                    ),
                )
            ]
        )

    def fit(self, frame: pd.DataFrame) -> "FeaturePipeline":
        missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"Engineered frame is missing required feature columns: {missing}")
        self.preprocessor = self._make()
        self.preprocessor.fit(frame[FEATURE_COLUMNS])
        try:
            names = list(self.preprocessor.named_steps["columns"].get_feature_names_out())
        except Exception:
            names = [f"f{i}" for i in range(self.transform(frame).shape[1])]
        self.feature_names = [str(n) for n in names]
        self.input_metadata = describe_inputs(frame)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is None:
            raise RuntimeError("FeaturePipeline has not been fitted.")
        matrix = self.preprocessor.transform(frame[FEATURE_COLUMNS])
        return np.asarray(matrix, dtype=np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "FeaturePipeline":
        return joblib.load(path)


def describe_inputs(frame: pd.DataFrame) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for column in MODEL_NUMERIC_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce")
        meta[column] = {
            "kind": "numeric",
            "min": float(series.min()) if series.notna().any() else None,
            "max": float(series.max()) if series.notna().any() else None,
            "median": float(series.median()) if series.notna().any() else None,
        }
    for column in MODEL_CATEGORICAL_FEATURES:
        values = frame[column].astype(str).value_counts().head(40)
        meta[column] = {"kind": "categorical", "choices": [str(i) for i in values.index]}
    return meta


def split_frame(
    frame: pd.DataFrame, target: pd.Series, validation_size: float, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    if not 0 < test_size < 0.6 or not 0 <= validation_size < 0.6:
        raise ValueError("Validation and test sizes must be between 0 and 0.6.")
    holdout = validation_size + test_size
    if not 0 < holdout < 0.8:
        raise ValueError("Validation + test size must leave a meaningful training set.")
    stratify = target if target.value_counts().min() >= 2 else None
    train_idx, rest_idx = train_test_split(
        np.arange(len(frame)), test_size=holdout, random_state=seed, stratify=stratify
    )
    rest_y = target.iloc[rest_idx]
    rest_strat = rest_y if rest_y.value_counts().min() >= 2 and validation_size > 0 and test_size > 0 else None
    if validation_size > 0 and test_size > 0:
        relative_test = test_size / holdout
        val_idx, test_idx = train_test_split(
            rest_idx, test_size=relative_test, random_state=seed, stratify=rest_strat
        )
    elif test_size > 0:
        val_idx, test_idx = np.array([], dtype=int), rest_idx
    else:
        val_idx, test_idx = rest_idx, np.array([], dtype=int)
    return (
        frame.iloc[train_idx].copy(),
        frame.iloc[val_idx].copy(),
        frame.iloc[test_idx].copy(),
        target.iloc[train_idx].copy(),
        target.iloc[val_idx].copy(),
        target.iloc[test_idx].copy(),
    )


def prepare_processed_frame(
    raw: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, FeaturePipeline, dict[str, Any]]:
    """Validate, engineer, split, fit train-only preprocessing, and return a processed frame.

    The returned frame contains engineered features plus ``__target`` and
    ``__split`` so a later experiment can reuse the exact split.
    """
    seed = int(config.get("random_seed", 42))
    validation_size = float(config.get("validation_size", 0.15))
    test_size = float(config.get("test_size", 0.15))
    drop_duplicates = bool(config.get("drop_duplicates", True))
    schema = detect_schema(raw)
    if not schema.get("target") or not schema.get("amount"):
        raise ValueError("Dataset schema is missing a target or amount column.")

    work = raw.copy()
    duplicates = int(work.duplicated().sum())
    if drop_duplicates and duplicates:
        work = work.drop_duplicates().reset_index(drop=True)

    target, warning = _coerce_target(work[schema["target"]])
    valid_mask = target.notna()
    dropped_unlabelled = int((~valid_mask).sum())
    work = work.loc[valid_mask].reset_index(drop=True)
    target = target.loc[valid_mask].reset_index(drop=True).astype(int)
    if len(work) < 20:
        raise ValueError("At least 20 labelled rows are required to run a supervised experiment.")
    if target.nunique() < 2:
        raise ValueError("The target must contain both legitimate and fraud examples.")

    engineered = engineer_features(work, schema)
    train_frame, val_frame, test_frame, y_train, y_val, y_test = split_frame(
        engineered, target, validation_size, test_size, seed
    )
    pipeline = FeaturePipeline(random_seed=seed, max_categories=int(config.get("max_categories", 25)))
    pipeline.fit(train_frame)

    processed = engineered.copy()
    processed["__target"] = target.astype(int).values
    split_labels = np.array(["train"] * len(processed), dtype=object)
    split_labels[val_frame.index.to_numpy()] = "validation"
    split_labels[test_frame.index.to_numpy()] = "test"
    # Validation/test can be empty when configured that way.
    if len(val_frame) == 0:
        split_labels[split_labels == "validation"] = "train"
    if len(test_frame) == 0:
        split_labels[split_labels == "test"] = "train"
    processed["__split"] = split_labels

    report = {
        "schema": {k: v for k, v in schema.items() if v},
        "rows_before_dedup": int(len(raw)),
        "duplicates_removed": duplicates if drop_duplicates else 0,
        "rows_before": int(len(raw)),
        "rows_after": int(len(processed)),
        "unlabelled_rows_removed": dropped_unlabelled,
        "target_warning": warning,
        "class_distribution": class_distribution(target),
        "split_distribution": {
            "train": int((processed["__split"] == "train").sum()),
            "validation": int((processed["__split"] == "validation").sum()),
            "test": int((processed["__split"] == "test").sum()),
        },
        "missing_before": {
            str(k): int(v) for k, v in raw.isna().sum().items() if int(v) > 0
        },
        "missing_after": {
            str(k): int(v) for k, v in processed.drop(columns=["__target", "__split"]).isna().sum().items() if int(v) > 0
        },
        "feature_count": len(pipeline.feature_names),
        "feature_names": pipeline.feature_names,
        "input_metadata": pipeline.input_metadata,
        "numeric_features": MODEL_NUMERIC_FEATURES,
        "categorical_features": MODEL_CATEGORICAL_FEATURES,
        "graph_config": config.get("graph", {}),
        "imbalance": config.get("imbalance", {"method": "smote-enn"}),
        "resampling_applied_to": ["train"],
        "preview_before": json.loads(raw.head(5).to_json(orient="records", date_format="iso")),
        "preview_after": json.loads(
            processed.drop(columns=["__target", "__split"]).head(5).to_json(
                orient="records", date_format="iso"
            )
        ),
    }
    return processed, pipeline, report


@dataclass
class ResampleResult:
    X: np.ndarray
    y: np.ndarray
    log: list[str]
    original_distribution: dict[str, int]
    resampled_distribution: dict[str, int]


def apply_resampling(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    seed: int = 42,
    sampling_strategy: str | float = "auto",
) -> ResampleResult:
    """Apply imbalance handling to the training partition only."""
    y = np.asarray(y).astype(int)
    original = {"legitimate": int((y == 0).sum()), "fraud": int((y == 1).sum())}
    logs = [f"Training class distribution before resampling: {original}"]
    if method in (None, "", "none"):
        logs.append("Resampling disabled by configuration.")
        return ResampleResult(X, y, logs, original, original)
    minority = int((y == 1).sum())
    if minority < 2:
        logs.append("Resampling skipped: fewer than two minority-class examples.")
        return ResampleResult(X, y, logs, original, original)
    if method != "smote-enn":
        raise ValueError(f"Unsupported imbalance method: {method}")
    try:
        from imblearn.combine import SMOTEENN
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "imbalanced-learn is required for SMOTE-ENN. Install it or select 'none'."
        ) from exc
    k_neighbors = max(1, min(5, minority - 1))
    strategy: str | float
    if sampling_strategy in (None, "", "auto"):
        strategy = "auto"
    else:
        try:
            strategy = float(sampling_strategy)
        except (TypeError, ValueError):
            strategy = "auto"
    sampler = SMOTEENN(
        smote=SMOTE(
            sampling_strategy=strategy,
            random_state=seed,
            k_neighbors=k_neighbors,
        ),
        random_state=seed,
    )
    try:
        X_res, y_res = sampler.fit_resample(X, y)
    except ValueError as exc:
        logs.append(f"SMOTE-ENN failed safely; continuing without resampling: {exc}")
        return ResampleResult(X, y, logs, original, original)
    resampled = {"legitimate": int((y_res == 0).sum()), "fraud": int((y_res == 1).sum())}
    logs.append(f"SMOTE-ENN applied to training partition only. After: {resampled}")
    return ResampleResult(X_res.astype(np.float32), np.asarray(y_res).astype(int), logs, original, resampled)
