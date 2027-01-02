import csv
from pathlib import Path

import pytest

URL = "/project-6/fraudshield/admin/ieee"


def test_signed_out(client):
    assert client.get(URL).status_code == 302
    assert client.post(URL).status_code == 302


def test_protected(user_client):
    assert user_client.get(URL).status_code in (302, 403)
    assert user_client.post(URL).status_code in (302, 403)
    assert user_client.get(URL + "/metrics").status_code in (302, 403)


def test_comparison(admin_client):
    response = admin_client.get(URL)
    assert response.status_code == 200
    assert b"Does graph context help?" in response.data
    if Path("ieee_results/metrics.csv").exists():
        assert b"Max F1" in response.data
        assert admin_client.get(URL + "/metrics").status_code == 200


def test_results_consistent():
    path = Path("ieee_results/metrics.csv")
    if not path.exists():
        pytest.skip("Run train_ieee.py to audit generated results")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["model"] for r in rows} == {"Tabular", "GraphSAGE", "Hybrid"}
    for r in rows:
        assert sum(int(r[c]) for c in ["TN", "TP", "FP", "FN"]) == 88581
        if r["split"] == "test":
            assert int(r["TP"]) + int(r["FN"]) == 3083
            assert any(
                v["split"] == "validation"
                and all(v[c] == r[c] for c in ["threshold", "mode", "model"])
                for v in rows
            )


def test_replay(admin_client):
    path = Path("ieee_results/scores.csv")
    if not path.exists() or not Path("ieee_results/metrics.csv").exists():
        pytest.skip("Run train_ieee.py to enable replay")
    else:
        with path.open() as f:
            transaction = next(csv.DictReader(f))["TransactionID"]
        page = admin_client.get(URL, query_string={"transaction": transaction})
        assert page.status_code == 200 and b"Recorded outcome" in page.data
        assert (
            b"No matching test record"
            in admin_client.get(URL + "?transaction=notanid").data
        )


def test_single_worker(admin_client, tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock

    from app import admin

    monkeypatch.setattr(admin, "__file__", str(tmp_path / "app" / "admin.py"))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "IEEE_clean.zip").touch()
    monkeypatch.setattr(admin, "_ieee_job", None)
    monkeypatch.setattr(admin._Comparison, "start", lambda self: None)
    launcher = Mock()
    launcher.return_value.poll.return_value = None
    monkeypatch.setattr(subprocess, "Popen", launcher)
    for _ in range(2):
        assert admin_client.post(URL).status_code == 302
    assert launcher.call_count == 1


def test_recalculate_test_metrics():
    """Audit the reported metrics from the original labels and exported scores."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

    folder = Path("ieee_results")
    if not (folder / "metrics.csv").exists():
        pytest.skip("Run train_ieee.py to export scores")
    results = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
    scores = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    original = pd.read_csv(
        "data/IEEE_clean.zip", usecols=["TransactionID", "isFraud", "split"]
    )
    expected = original.loc[original.split == "test", ["TransactionID", "isFraud"]]
    np.testing.assert_array_equal(expected.values, scores[expected.columns].values)
    for row in results.query("split == 'test'").itertuples():
        values = scores[row.model]
        flags = values >= row.threshold
        actual = scores.isFraud
        tn, fp, fn, tp = confusion_matrix(actual, flags).ravel()
        assert (tn, fp, fn, tp) == (row.TN, row.FP, row.FN, row.TP)
        assert row.F1 == pytest.approx(2 * tp / (2 * tp + fp + fn))
        assert row.AP == pytest.approx(average_precision_score(actual, values))
        assert row.ROC_AUC == pytest.approx(roc_auc_score(actual, values))


def test_auto_import_after_training(app, admin_client, monkeypatch, tmp_path):
    from unittest.mock import Mock
    from app import admin, ieee_import
    from models import User

    with app.app_context():
        uid = User.query.filter_by(role="admin").first().id
    process = Mock()
    save = Mock(return_value=([31, 32, 33], True))
    monkeypatch.setattr(ieee_import, "import_results", save)
    for code in (1, 0):
        process.wait.return_value = code
        job = admin._Comparison(process, app, tmp_path, uid)
        assert job.poll() is None
        job.run()
        assert job.poll() == code
        if code:
            save.assert_not_called()
    save.assert_called_once()
    monkeypatch.setattr(admin, "_ieee_job", job)
    assert b"EXP-00033" in admin_client.get(URL).data
    save.side_effect = ValueError("bad scores")
    job.run()
    assert job.import_failed and job.poll() == 1
