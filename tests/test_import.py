from pathlib import Path

import pytest

from extensions import db
from models import Experiment, IEEEImport

BASE = "/project-6/fraudshield/admin"
URL = BASE + "/ieee/import"


def test_admin_required(user_client):
    assert user_client.post(URL).status_code == 403


def test_import_real_exports(app, admin_client):
    if not Path("ieee_results/metrics.csv").exists():
        pytest.skip("Run train_ieee.py to test importing actual reports")
    with app.app_context():
        before = Experiment.query.count()
        active = [e.id for e in Experiment.query.filter_by(is_active=True)]
    for i in range(2):
        response = admin_client.post(URL, follow_redirects=True)
        assert response.status_code == 200
        assert b"Imported report" in response.data, response.get_data(as_text=True)[
            0:800
        ]
    with app.app_context():
        assert Experiment.query.count() == before + 3
        ids = IEEEImport.query.one().experiment_ids
        assert len(ids) == 3
        for pk in ids:
            row = db.session.get(Experiment, pk)
            assert row.roc_json and row.pr_json and row.classification_report_json
            assert row.metrics_json["support"] == 88581
            assert row.artifact_path is None
    for pk in ids:
        assert (
            admin_client.get(BASE + f"/experiments/{pk}/report.csv").status_code == 200
        )
        assert (
            admin_client.get(BASE + f"/results?experiment_id={pk}").status_code == 200
        )
        admin_client.post(BASE + f"/models/{pk}/activate")
    with app.app_context():
        assert active == [e.id for e in Experiment.query.filter_by(is_active=True)]
    for page in ("", "/training", "/graphs", "/testing", "/models", "/ieee"):
        assert admin_client.get(BASE + page).status_code == 200


def test_missing_export(app, admin_client, monkeypatch, tmp_path):
    from app import admin

    monkeypatch.setattr(admin, "__file__", str(tmp_path / "app" / "admin.py"))
    result = admin_client.post(URL, follow_redirects=True)
    assert b"scores.csv" in result.data
    with app.app_context():
        assert IEEEImport.query.count() == 0


def test_invalid_scores_and_rollback(tmp_path, app, monkeypatch):
    import shutil

    import pandas as pd

    from app import ieee_import
    from models import User

    src = Path("ieee_results")
    if not (src / "metrics.csv").exists():
        pytest.skip("Requires local training exports")
    (tmp_path / "data").mkdir()
    shutil.copy("data/IEEE_clean.zip", tmp_path / "data")
    folder = tmp_path / "ieee_results"
    folder.mkdir()
    shutil.copy(src / "metrics.csv", folder)
    scores = pd.read_csv(src / "scores.csv", float_precision="round_trip")
    scores.loc[0, "Hybrid"] = 2
    scores.to_csv(folder / "scores.csv", index=False)
    with app.app_context():
        user = User.query.filter_by(role="admin").first()
        count = Experiment.query.count()
        with pytest.raises(ValueError, match="Invalid Hybrid scores"):
            ieee_import.import_results(tmp_path, user)
        assert Experiment.query.count() == count
        shutil.copy(src / "scores.csv", folder)

        def fail(*args, **kwargs):
            raise RuntimeError("Simulated failure after flush")

        monkeypatch.setattr(ieee_import, "record_audit", fail)
        with pytest.raises(RuntimeError):
            ieee_import.import_results(tmp_path, user)
        assert Experiment.query.count() == count
        assert IEEEImport.query.count() == 0


def test_user_lookup_archived_scores(app, user_client, tmp_path, monkeypatch):
    from app import user, ieee_import
    from models import User
    import shutil
    if not Path("ieee_results/metrics.csv").exists():
        pytest.skip("Local exports required")
    for folder in ("data", "ieee_results"):
        (tmp_path / folder).mkdir()
    for name in ("metrics.csv", "scores.csv"):
        shutil.copy(Path("ieee_results") / name, tmp_path / "ieee_results")
    shutil.copy("data/IEEE_clean.zip", tmp_path / "data")
    monkeypatch.setattr(user, "__file__", str(tmp_path / "app/user.py"))
    with app.app_context():
        ids, _ = ieee_import.import_results(tmp_path, User.query.filter_by(role="admin").first())
    url = "/project-6/fraudshield/user/predict?transaction="
    import csv
    with (tmp_path / "ieee_results/scores.csv").open() as stream:
        first = next(csv.DictReader(stream))
    expected = f"{float(first['GraphSAGE']):.6f}"
    archive = next((tmp_path / "instance/ieee_scores").iterdir())
    archive.unlink()
    assert expected in user_client.get(url + first["TransactionID"]).get_data(as_text=True)
    (tmp_path / "ieee_results/scores.csv").write_text("different run")
    html = user_client.get(url + first["TransactionID"]).get_data(as_text=True)
    assert expected in html and "Saved decisions" in html
    for pk in ids:
        assert f"EXP-{pk:05d}" in html
    assert b"not found" in user_client.get(url + "1").data
    for path in (tmp_path / "instance/ieee_scores").iterdir():
        path.unlink()
    assert b"Matching scores unavailable" in user_client.get(url + first["TransactionID"]).data
