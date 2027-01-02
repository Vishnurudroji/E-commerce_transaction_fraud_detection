"""Import measured local train_ieee.py reports without loading model binaries."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.exc import IntegrityError

from extensions import db
from models import Dataset, Experiment, IEEEImport, record_audit

from .ml.evaluation import evaluate_predictions

MODELS = {
    "Tabular": ("tabular", "LightGBM"),
    "GraphSAGE": ("gnn", "GraphSAGE"),
    "Hybrid": ("hybrid", "LightGBM"),
}
FIELDS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "F1": "f1",
    "ROC_AUC": "roc_auc",
    "AP": "pr_auc",
    "TN": "true_negative",
    "FP": "false_positive",
    "FN": "false_negative",
    "TP": "true_positive",
}


def _threshold(folder, name, cut, validation):
    info = {
        "objective": "f1",
        "minimum_precision": 0.0,
        "constraint_met": True,
        "threshold": cut,
    }
    path = folder / f"{name}_frontier.csv"
    if not path.exists():
        return info
    frame = pd.read_csv(
        path,
        usecols=["threshold", "precision", "recall", "F1"],
        float_precision="round_trip",
    )
    if frame.empty or not frame.ge(0).all().all() or not frame.le(1).all().all():
        raise ValueError(f"Invalid {name} validation frontier.")
    best = frame.F1.idxmax()
    if not np.allclose(
        frame.loc[best, ["threshold", "precision", "recall", "F1"]].to_numpy(),
        [cut, validation["precision"], validation["recall"], validation["F1"]],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError(f"{name} frontier and metrics are from different runs.")
    frame.loc[best, "threshold"] = cut
    keep = np.unique(np.r_[np.linspace(0, len(frame) - 1, 100, dtype=int), best])
    info["frontier"] = frame.iloc[keep].rename(columns={"F1": "f1"}).to_dict("records")
    return info


def _validate(root, folder, raw, scores_raw):
    rows = pd.read_csv(io.BytesIO(raw), float_precision="round_trip")
    scores = pd.read_csv(io.BytesIO(scores_raw), float_precision="round_trip")
    source = root / "data" / "IEEE_clean.zip"
    data = pd.read_csv(
        source, usecols=["TransactionID", "isFraud", "split", "TransactionDT"]
    )
    if (
        len(data) != 590540
        or not data.TransactionID.is_unique
        or not data.TransactionDT.is_monotonic_increasing
        or not data.isFraud.isin([0, 1]).all()
        or not np.array_equal(
            data.split,
            np.repeat(["train", "validation", "test"], [413378, 88581, 88581]),
        )
    ):
        raise ValueError("Invalid IEEE-CIS archive or chronological split.")
    test = data[data.split == "test"]
    if not np.array_equal(
        test[["TransactionID", "isFraud"]].values,
        scores[["TransactionID", "isFraud"]].values,
    ):
        raise ValueError("Test transaction IDs or labels do not match IEEE_clean.zip.")
    if set(rows.model) != set(MODELS) or set(rows.split) != {"test", "validation"}:
        raise ValueError(
            "Expected Tabular, GraphSAGE and Hybrid validation and test results."
        )
    if rows.duplicated(["model", "split", "mode"]).any():
        raise ValueError("Duplicate metric rows in metrics.csv.")
    reports = []
    for name in MODELS:
        subset = rows[rows.model == name]

        def get(split, mode, subset=subset, name=name):
            found = subset[(subset.split == split) & (subset["mode"] == mode)]
            if len(found) != 1:
                raise ValueError(f"Missing {name} {split} {mode} results.")
            return found.iloc[0].to_dict()

        probabilities = scores[name].to_numpy(dtype=float)
        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError(f"Invalid {name} scores.")
        # The standalone CSV stores float32 GraphSAGE probabilities in short decimal form.
        if name == "GraphSAGE":
            probabilities = probabilities.astype("float32")
        policies = {}
        for mode in subset["mode"].unique():
            if mode not in {"balanced", "precision75"}:
                raise ValueError("Unknown threshold policy.")
            val, held = get("validation", mode), get("test", mode)
            cut = val["threshold"]
            if not 0 <= cut <= 1 or cut != held["threshold"]:
                raise ValueError(f"{name} threshold changed after validation.")
            if not all(0 <= val[c] <= 1 for c in list(FIELDS)[:6]) or not all(
                np.isfinite(val[c]) for c in FIELDS
            ):
                raise ValueError("Invalid validation metrics.")
            tn, fp, fn, tp = (val[key] for key in ("TN", "FP", "FN", "TP"))
            validation_data = data[data.split == "validation"]
            if (
                min(tn, fp, fn, tp) < 0
                or tp + fn != validation_data.isFraud.sum()
                or tn + fp + fn + tp != len(validation_data)
                or not np.allclose(
                    [val["accuracy"], val["precision"], val["recall"], val["F1"]],
                    [
                        (tp + tn) / len(validation_data),
                        tp / max(tp + fp, 1),
                        tp / (tp + fn),
                        2 * tp / (2 * tp + fp + fn),
                    ],
                    atol=1e-6,
                    rtol=0,
                )
            ):
                raise ValueError(f"Inconsistent {name} validation report.")
            result = evaluate_predictions(test.isFraud.to_numpy(), probabilities, cut)
            for field, key in FIELDS.items():
                if not np.isclose(
                    held[field], result["metrics"][key], atol=1e-6, rtol=0
                ):
                    raise ValueError(f"{name} {field} disagrees with scores.csv.")
            result["metrics"]["threshold"] = cut
            policies[mode] = {"validation": val, "test": held}
            if mode == "balanced":
                reports.append(
                    (name, result, _threshold(folder, name, cut, val), policies)
                )
        if "balanced" not in policies:
            raise ValueError(f"No balanced result for {name}.")
    return reports, source, len(data), int(data.isFraud.sum())


def import_results(root: Path, user):
    folder = root / "ieee_results"
    raw = (folder / "metrics.csv").read_bytes()
    scores_raw = (folder / "scores.csv").read_bytes()
    fingerprint = hashlib.sha256(raw + b"\0" + scores_raw).hexdigest()
    prior = db.session.get(IEEEImport, fingerprint)
    if prior:
        _archive(root, fingerprint, raw + b"\0" + scores_raw)
        return prior.experiment_ids, False
    reports, source, total, fraud = _validate(root, folder, raw, scores_raw)
    _archive(root, fingerprint, raw + b"\0" + scores_raw)
    ids = []
    try:
        batch = IEEEImport(fingerprint=fingerprint, experiment_ids=[])
        db.session.add(batch)
        db.session.flush()
        dataset = Dataset.query.filter_by(
            status="Benchmark", stored_filename=source.name
        ).first()
        if dataset is None:
            dataset = Dataset(
                name="IEEE-CIS · chronological benchmark",
                status="Benchmark",
                original_filename=source.name,
                stored_filename=source.name,
                file_path=str(source),
                row_count=total,
                column_count=len(pd.read_csv(source, nrows=0).columns),
                file_size=source.stat().st_size,
                created_by_id=user.id,
                class_distribution_json={"0": total - fraud, "1": fraud},
            )
            db.session.add(dataset)
            db.session.flush()
        for name, result, threshold, policies in reports:
            scenario, model = MODELS[name]
            config = {
                "source": "train_ieee.py",
                "import_sha256": fingerprint,
                "split": "chronological",
                "policies": policies,
                "protocol_note": "Repository defaults. The CSV files do not record custom hyperparameters.",
                "random_seed": 42,
                "imbalance": {"method": "class weights"},
                "encoder_rows": 103343 if scenario != "tabular" else 0,
                "booster_rows": 310035 if scenario != "gnn" else 0,
            }
            if scenario != "tabular":
                config["gnn"] = {
                    "hidden_dim": 64,
                    "embedding_dim": 32,
                    "dropout": 0.3,
                    "learning_rate": 0.002,
                    "epochs": 10,
                }
            if scenario != "gnn":
                config["classifier"] = {
                    "num_leaves": 63,
                    "learning_rate": 0.055,
                    "num_boost_round": 1000,
                    "early_stopping": 60,
                }
            recorded = policies["balanced"]["test"].get("run_config")
            if recorded:
                saved = json.loads(recorded)
                if not isinstance(saved, dict):
                    raise ValueError("Invalid recorded configuration.")
                config["protocol_note"] = "Configuration recorded by train_ieee.py."
                for field in (
                    "gnn",
                    "classifier",
                    "best_iteration",
                    "encoder_rows",
                    "booster_rows",
                    "random_seed",
                ):
                    if field in saved:
                        config[field] = saved[field]
                for policy in policies.values():
                    for row in policy.values():
                        row.pop("run_config", None)
            exp = Experiment(
                name=f"IEEE-CIS · {name} · Imported",
                scenario=scenario,
                model_name=model,
                dataset_id=dataset.id,
                status="Completed",
                created_by_id=user.id,
                is_active=False,
                config_json=config,
                metrics_json=result["metrics"],
                classification_report_json=result["classification_report"],
                confusion_matrix_json=result["confusion_matrix"],
                roc_json=result["roc"],
                pr_json=result["pr"],
                threshold=threshold["threshold"],
                threshold_json=threshold,
                model_version=f"IEEE-{name}-{fingerprint[:10]}",
                log_text="Imported held-out measurements. No prediction artifact registered.",
            )
            db.session.add(exp)
            db.session.flush()
            ids.append(exp.id)
            record_audit(
                "experiment.import", "experiment", exp.id, fingerprint, user=user
            )
        batch.experiment_ids = ids
        db.session.commit()
        return ids, True
    except IntegrityError:
        db.session.rollback()
        prior = db.session.get(IEEEImport, fingerprint)
        if prior:
            return prior.experiment_ids, False
        raise
    except Exception:
        db.session.rollback()
        raise


def _archive(root, fingerprint, payload):
    """Preserve the exact verified CSV pair across later training runs."""
    from tempfile import NamedTemporaryFile
    directory = root / "instance" / "ieee_scores"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(directory / fingerprint)


def lookup_scores(root, reports, transaction):
    import csv
    fingerprint = reports[0].config_json["import_sha256"]
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("Invalid report fingerprint.")
    path = root / "instance" / "ieee_scores" / fingerprint
    if path.exists():
        payload = path.read_bytes()
    else:
        # Reports imported before score archival was introduced.
        folder = root / "ieee_results"
        payload = (folder / "metrics.csv").read_bytes() + b"\0" + (folder / "scores.csv").read_bytes()
    if hashlib.sha256(payload).hexdigest() != fingerprint:
        raise ValueError("Different IEEE training run.")
    if not path.exists():
        _archive(root, fingerprint, payload)
    scores = io.BytesIO(payload.split(b"\0", 1)[1])
    names = {scenario: name for name, (scenario, _) in MODELS.items()}
    with io.TextIOWrapper(scores, encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["TransactionID"] != transaction:
                continue
            results = []
            for report in reports:
                name = names[report.scenario]
                value = float(row[name])
                if name == "GraphSAGE":
                    value = float(np.float32(value))
                results.append((report, value, value >= report.threshold))
            return results
    return []
