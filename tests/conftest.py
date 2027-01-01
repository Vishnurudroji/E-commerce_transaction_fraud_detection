"""Shared pytest fixtures for FraudShield.

Each test gets a fresh in-memory database. Demo accounts are provisioned by the
testing configuration, so no real database or network access is required.
"""
from __future__ import annotations

import re

import pytest

from app import create_app


@pytest.fixture()
def app():
    application = create_app("testing")
    application.config.update(
        TESTING=True,
        WTF_CSRF_ENABLED=False,
        SERVER_NAME=None,
    )
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


def login(client, email: str, password: str):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def csrf_token_from(html: bytes | str) -> str:
    text = html.decode("utf-8") if isinstance(html, bytes) else html
    match = re.search(r'name="csrf_token" value="([^"]+)"', text)
    assert match, "CSRF token not found in page"
    return match.group(1)


@pytest.fixture()
def admin_client(client):
    response = login(client, "admin@fraudshield.demo", "DemoAdmin@123")
    assert response.status_code == 200
    return client


@pytest.fixture()
def user_client(client):
    response = login(client, "user@fraudshield.demo", "DemoUser@123")
    assert response.status_code == 200
    return client
