"""Public pages, authentication behaviour, and error handling."""
from __future__ import annotations

from conftest import csrf_token_from, login


PUBLIC_PATHS = [
    "/",
    "/project-6/fraudshield/",
    "/project-6/fraudshield/projects",
    "/project-6/fraudshield/docs",
    "/project-6/fraudshield/methodology",
    "/login",
    "/register",
]


def test_public_pages_render(client):
    for path in PUBLIC_PATHS:
        response = client.get(path)
        assert response.status_code == 200, path
        assert b"FraudShield" in response.data, path


def test_unknown_page_uses_custom_404(client):
    response = client.get("/project-6/fraudshield/does-not-exist")
    assert response.status_code == 404
    assert b"not in this edition" in response.data


def test_protected_pages_redirect_anonymous(client):
    response = client.get("/project-6/fraudshield/admin")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]
    response = client.get("/project-6/fraudshield/user")
    assert response.status_code == 302


def test_login_rejects_wrong_password(client):
    response = client.post(
        "/login",
        data={"email": "admin@fraudshield.demo", "password": "wrong"},
    )
    assert response.status_code == 401
    assert b"incorrect" in response.data.lower()


def test_login_redirects_by_role(client, app):
    with app.app_context():
        from models import User

        assert User.query.filter_by(email="admin@fraudshield.demo").first().is_admin
    response = login(client, "admin@fraudshield.demo", "DemoAdmin@123")
    assert response.request.path == "/project-6/fraudshield/admin/"
    client.get("/logout")
    response = login(client, "user@fraudshield.demo", "DemoUser@123")
    assert response.request.path == "/project-6/fraudshield/user/"


def test_register_validation_and_success(client, app):
    response = client.post(
        "/register",
        data={
            "full_name": "A",
            "email": "not-an-email",
            "password": "short",
            "confirm_password": "different",
        },
    )
    assert response.status_code == 400
    assert b"valid email" in response.data.lower()

    response = client.post(
        "/register",
        data={
            "full_name": "Test Analyst",
            "email": "analyst@example.com",
            "password": "SecurePass1",
            "confirm_password": "SecurePass1",
            "terms": "on",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert response.request.path == "/project-6/fraudshield/user/"
    with app.app_context():
        from models import User

        created = User.query.filter_by(email="analyst@example.com").first()
        assert created is not None and created.role == "user"


def test_csrf_is_enforced_on_state_changing_api(app):
    app.config["WTF_CSRF_ENABLED"] = True
    client = app.test_client()
    page = client.get("/login")
    token = csrf_token_from(page.data)
    login_response = client.post(
        "/login",
        data={
            "email": "user@fraudshield.demo",
            "password": "DemoUser@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert login_response.status_code == 200
    response = client.post(
        "/api/project-6/fraudshield/predict",
        json={"experiment_id": 1, "amount": 10},
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload and payload["ok"] is False
    assert "CSRF" in payload["error"]
