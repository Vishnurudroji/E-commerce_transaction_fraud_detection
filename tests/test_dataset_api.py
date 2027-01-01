"""Dataset upload, validation and preview through the real service layer."""
from __future__ import annotations

import io

from app.demo_data import generate_frame


def test_dataset_upload_and_preview(admin_client, app, tmp_path):
    app.config["DATASET_FOLDER"] = str(tmp_path / "datasets")
    app.config["MAX_DATASET_ROWS"] = 10_0000

    frame = generate_frame(rows=80, seed=9)
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    buffer.seek(0)

    response = admin_client.post(
        "/project-6/fraudshield/admin/upload",
        data={
            "name": "Pytest upload",
            "description": "Uploaded by the automated test suite",
            "category": "Test",
            "file": (buffer, "pytest.csv"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Pytest upload" in response.data

    with app.app_context():
        from models import Dataset

        dataset = Dataset.query.filter_by(name="Pytest upload").first()
        assert dataset is not None
        assert dataset.row_count == 80
        assert dataset.validation_json["valid"] is True
        dataset_id = dataset.id

    preview = admin_client.get(
        f"/api/project-6/fraudshield/datasets/{dataset_id}/preview?per_page=5"
    )
    assert preview.status_code == 200
    payload = preview.get_json()
    assert payload["ok"] is True
    assert payload["data"]["total"] == 80
    assert len(payload["data"]["rows"]) == 5
    assert "Transaction Amount" in payload["data"]["columns"]


def test_upload_rejects_non_csv(admin_client, app, tmp_path):
    app.config["DATASET_FOLDER"] = str(tmp_path / "datasets")
    response = admin_client.post(
        "/project-6/fraudshield/admin/upload",
        data={
            "name": "Bad file",
            "file": (io.BytesIO(b"not,a,dataset"), "notes.txt"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Only .csv" in response.data or b"csv" in response.data.lower()


def test_dataset_template_download(admin_client):
    response = admin_client.get("/project-6/fraudshield/admin/datasets/template")
    assert response.status_code == 200
    assert response.mimetype == "text/csv"
    body = response.data.decode("utf-8")
    assert "Transaction Amount" in body
    assert "Is Fraudulent" in body
