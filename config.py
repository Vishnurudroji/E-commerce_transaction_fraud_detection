"""Configuration for the unified FraudShield platform (Project 6).

Environment variables are read at start-up. Production refuses to boot with the
development secret. Demo accounts are opt-in only.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_local_env() -> None:
    """Populate os.environ from .env before configuration values are read."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


_load_local_env()


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class BaseConfig:
    APP_NAME = "FraudShield"
    APP_SUBTITLE = "Advanced GNN + ML Hybrid Fraud Detection"
    APP_VERSION = "1.0.0"
    PROJECT_TITLE = (
        "E-Commerce Transaction Fraud Detection Using GNN-Based Feature "
        "Embedding and Machine Learning Methods"
    )

    SECRET_KEY = os.environ.get("FRAUDSHIELD_SECRET_KEY", "development-only-change-me")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "FRAUDSHIELD_DATABASE_URL", f"sqlite:///{(BASE_DIR / 'instance' / 'fraudshield.db').as_posix()}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    UPLOAD_FOLDER = str(BASE_DIR / "uploads")
    DATASET_FOLDER = str(BASE_DIR / "uploads" / "datasets")
    BATCH_FOLDER = str(BASE_DIR / "uploads" / "batches")
    ARTIFACT_FOLDER = str(BASE_DIR / "artifacts")
    MODEL_FOLDER = str(BASE_DIR / "artifacts" / "models")
    PREPROCESS_FOLDER = str(BASE_DIR / "artifacts" / "preprocessing")
    EXPORT_FOLDER = str(BASE_DIR / "exports")
    DATA_FOLDER = str(BASE_DIR / "data")
    LOG_FOLDER = str(BASE_DIR / "logs")
    EVIDENCE_FOLDER = str(BASE_DIR / "evidence")

    MAX_CONTENT_LENGTH = env_int("FRAUDSHIELD_MAX_UPLOAD_MB", 25) * 1024 * 1024
    MAX_DATASET_ROWS = env_int("FRAUDSHIELD_MAX_DATASET_ROWS", 200_000)
    MAX_BATCH_ROWS = env_int("FRAUDSHIELD_MAX_BATCH_ROWS", 10_0000)
    ALLOWED_EXTENSIONS = {"csv"}

    ENABLE_DEMO_ACCOUNTS = env_bool("ENABLE_DEMO_ACCOUNTS", False)
    DEMO_ADMIN_EMAIL = os.environ.get("DEMO_ADMIN_EMAIL", "admin@fraudshield.demo")
    DEMO_ADMIN_PASSWORD = os.environ.get("DEMO_ADMIN_PASSWORD", "DemoAdmin@123")
    DEMO_USER_EMAIL = os.environ.get("DEMO_USER_EMAIL", "user@fraudshield.demo")
    DEMO_USER_PASSWORD = os.environ.get("DEMO_USER_PASSWORD", "DemoUser@123")

    WTF_CSRF_TIME_LIMIT = None
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    TRAIN_THREADS = env_int("FRAUDSHIELD_TRAIN_THREADS", 2)
    ALLOW_SYNTHETIC_DEMO = env_bool("FRAUDSHIELD_ALLOW_SYNTHETIC_DEMO", True)
    RATELIMIT_ENABLED = env_bool("FRAUDSHIELD_RATELIMIT", False)


class DevelopmentConfig(BaseConfig):
    DEBUG = True
    ENV = "development"


class TestingConfig(BaseConfig):
    TESTING = True
    DEBUG = False
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    ENABLE_DEMO_ACCOUNTS = True


class ProductionConfig(BaseConfig):
    DEBUG = False
    ENV = "production"

    def __init__(self) -> None:  # pragma: no cover - defensive check
        pass


CONFIG_BY_NAME = {
    "default": DevelopmentConfig,
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def validate_production(config: dict) -> None:
    if config.get("ENV") == "production":
        if config.get("SECRET_KEY") in (None, "", "development-only-change-me"):
            raise RuntimeError(
                "FRAUDSHIELD_SECRET_KEY must be set to a strong random value in production."
            )
        if config.get("ENABLE_DEMO_ACCOUNTS"):
            raise RuntimeError(
                "ENABLE_DEMO_ACCOUNTS must not be true in production. Demo credentials are for local evaluation only."
            )
