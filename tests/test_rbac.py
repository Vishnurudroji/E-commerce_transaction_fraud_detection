"""Role separation and ownership checks on HTML routes and JSON endpoints."""
from __future__ import annotations

import pytest

from conftest import login

ADMIN_PATHS = [
    "/project-6/fraudshield/admin",
    "/project-6/fraudshield/admin/upload",
    "/project-6/fraudshield/admin/datasets",
    "/project-6/fraudshield/admin/preprocessing",
    "/project-6/fraudshield/admin/training",
    "/project-6/fraudshield/admin/testing",
    "/project-6/fraudshield/admin/results",
    "/project-6/fraudshield/admin/graphs",
    "/project-6/fraudshield/admin/users",
    "/project-6/fraudshield/admin/history",
    "/project-6/fraudshield/admin/user-predictions",
    "/project-6/fraudshield/admin/models",
    "/project-6/fraudshield/admin/audit",
]

USER_PATHS = [
    "/project-6/fraudshield/user",
    "/project-6/fraudshield/user/predict",
    "/project-6/fraudshield/user/results",
    "/project-6/fraudshield/user/performance",
    "/project-6/fraudshield/user/graphs",
]


def test_admin_routes_render_for_admin(admin_client):
    for path in ADMIN_PATHS:
        response = admin_client.get(path)
        assert response.status_code == 200, path


def test_user_routes_render_for_user(user_client):
    for path in USER_PATHS:
        response = user_client.get(path)
        assert response.status_code == 200, path


def test_user_cannot_open_admin_routes(user_client):
    for path in ADMIN_PATHS:
        response = user_client.get(path)
        assert response.status_code == 403, path


def test_admin_can_open_user_routes(admin_client):
    response = admin_client.get("/project-6/fraudshield/user")
    assert response.status_code == 200


def test_api_requires_authentication(client):
    response = client.get("/api/project-6/fraudshield/experiments")
    assert response.status_code == 401
    response = client.post("/api/project-6/fraudshield/predict", json={"amount": 10})
    assert response.status_code == 401


def test_admin_only_api_rejects_user(user_client):
    response = user_client.get("/api/project-6/fraudshield/admin/models")
    assert response.status_code == 403
    response = user_client.post(
        "/api/project-6/fraudshield/admin/train", json={"scenario": "tabular"}
    )
    assert response.status_code == 403


def test_cross_user_prediction_access_is_denied(user_client, app):
    with app.app_context():
        from extensions import db
        from models import Prediction, User

        admin = User.query.filter_by(role="admin").first()
        prediction = Prediction(
            user_id=admin.id,
            scenario="tabular",
            model_name="Test model",
            model_version="test",
            threshold=0.5,
            probability=0.9,
            predicted_label="Fraud",
            risk_level="High",
            source="test",
        )
        db.session.add(prediction)
        db.session.commit()
        prediction_id = prediction.id

    response = user_client.get(
        f"/project-6/fraudshield/user/predictions/{prediction_id}"
    )
    assert response.status_code == 403
    response = user_client.get(
        f"/api/project-6/fraudshield/predictions/{prediction_id}"
    )
    assert response.status_code == 403


def test_admin_can_view_any_prediction(admin_client, app):
    with app.app_context():
        from extensions import db
        from models import Prediction, User

        user = User.query.filter_by(role="user").first()
        prediction = Prediction(
            user_id=user.id,
            scenario="tabular",
            model_name="Test model",
            model_version="test",
            threshold=0.5,
            probability=0.2,
            predicted_label="Legitimate",
            risk_level="Low",
            source="test",
        )
        db.session.add(prediction)
        db.session.commit()
        prediction_id = prediction.id

    response = admin_client.get(
        f"/project-6/fraudshield/admin/predictions/{prediction_id}"
    )
    assert response.status_code == 200


def test_disabled_account_cannot_log_in(app):
    with app.app_context():
        from extensions import db
        from models import User

        user = User.query.filter_by(role="user").first()
        user.active = False
        db.session.commit()

    client = app.test_client()
    response = client.post(
        "/login",
        data={"email": "user@fraudshield.demo", "password": "DemoUser@123"},
    )
    assert response.status_code == 403
    assert b"disabled" in response.data.lower()

    # Restore for any later use of the same fixture instance.
    with app.app_context():
        from extensions import db
        from models import User

        user = User.query.filter_by(role="user").first()
        user.active = True
        db.session.commit()


def test_logout_clears_session(admin_client):
    admin_client.get("/logout")
    response = admin_client.get("/project-6/fraudshield/admin")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]
