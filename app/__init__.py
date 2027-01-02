"""Application factory for the unified FraudShield platform (Project 6)."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from flask import Flask, current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user
from flask_wtf.csrf import CSRFError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from config import CONFIG_BY_NAME, validate_production
from extensions import csrf, db, login_manager
from models import AuditLog, Dataset, Experiment, Prediction, Role, User, record_audit

THEME_EDITIONS = [
    {"id": "ocean", "name": "Ocean Blue", "vibe": "Navy and steel-blue financial technology", "primary": "#0F2A43", "accent": "#C9E4F2", "bg": "#F5F8FA"},
    {"id": "teal", "name": "Deep Teal Marine", "vibe": "Sophisticated teal research", "primary": "#0B3A3A", "accent": "#C6E7E2", "bg": "#F3F8F7"},
    {"id": "indigo", "name": "Indigo Night", "vibe": "Analytical indigo", "primary": "#171A3A", "accent": "#D3D8F5", "bg": "#F5F6FB"},
    {"id": "plum", "name": "Plum Research", "vibe": "Editorial plum", "primary": "#2E1B3A", "accent": "#E3D3EF", "bg": "#F9F5FC"},
    {"id": "berry", "name": "Berry Wine", "vibe": "Premium berry and wine", "primary": "#3A1220", "accent": "#F0D2DC", "bg": "#FBF4F6"},
    {"id": "terracotta", "name": "Terracotta Harvest", "vibe": "Warm earthy editorial", "primary": "#3E2B22", "accent": "#F1DEC6", "bg": "#FAF6EF"},
    {"id": "citrus", "name": "Sunset Citrus", "vibe": "Energetic warm citrus", "primary": "#452318", "accent": "#FADCA9", "bg": "#FDF9F1"},
    {"id": "graphite", "name": "Graphite Slate", "vibe": "Technical minimal graphite", "primary": "#1F2429", "accent": "#CFDBE3", "bg": "#F4F6F8"},
    {"id": "evergreen", "name": "Evergreen Dark", "vibe": "Dark forest-green edition", "primary": "#B7E4C7", "accent": "#74C69D", "bg": "#0E1B14"},
]

ADMIN_NAV = [
    ("admin.home", "Admin Home", "layout-dashboard"),
    ("admin.upload", "Upload Dataset", "upload-cloud"),
    ("admin.datasets", "View Dataset", "table-2"),
    ("admin.preprocessing", "Preprocessing", "sliders-horizontal"),
    ("admin.training", "Training Dataset", "brain-circuit"),
    ("admin.ieee", "IEEE-CIS comparison", "chart-spline"),
    ("admin.ieee_pretrained", "Pretrained GraphSAGE", "brain-circuit"),
    ("admin.testing", "Testing Dataset", "flask-conical"),
    ("admin.results", "View Results", "chart-no-axes-combined"),
    ("admin.graphs", "View Graphs", "chart-spline"),
    ("admin.users", "View User Data", "users"),
    ("admin.history", "View User History Data", "history"),
    ("admin.user_predictions", "View User Predicted Results", "scan-search"),
]

USER_NAV = [
    ("user.home", "User Home", "house"),
    ("user.predict", "Test / Predict Data", "scan-line"),
    ("user.results", "View Results", "rows-3"),
    ("user.performance", "View Performance Results", "gauge"),
    ("user.graphs", "View Graphs", "chart-spline"),
]


def _ensure_directories(app: Flask) -> None:
    for key in (
        "UPLOAD_FOLDER",
        "DATASET_FOLDER",
        "BATCH_FOLDER",
        "ARTIFACT_FOLDER",
        "MODEL_FOLDER",
        "PREPROCESS_FOLDER",
        "EXPORT_FOLDER",
        "DATA_FOLDER",
        "LOG_FOLDER",
        "EVIDENCE_FOLDER",
    ):
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except Exception:
        pass
    # Lightweight fallback so local evaluation works without python-dotenv.
    if not env_path.exists():
        return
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


def _ensure_roles() -> None:
    for name, description in (
        ("admin", "FraudShield administrator"),
        ("user", "FraudShield analyst / user"),
    ):
        if not Role.query.filter_by(name=name).first():
            db.session.add(Role(name=name, description=description))
    db.session.commit()


def ensure_demo_accounts(app: Flask) -> None:
    """Provision demo users only when explicitly enabled. Never bypass login."""
    if not app.config.get("ENABLE_DEMO_ACCOUNTS"):
        return
    accounts = [
        ("FraudShield Administrator", app.config["DEMO_ADMIN_EMAIL"], app.config["DEMO_ADMIN_PASSWORD"], "admin"),
        ("FraudShield Analyst", app.config["DEMO_USER_EMAIL"], app.config["DEMO_USER_PASSWORD"], "user"),
    ]
    for name, email, password, role in accounts:
        user = User.query.filter_by(email=email).first()
        if not user:
            user = User(full_name=name, email=email, role=role, active=True)
            user.set_password(password)
            db.session.add(user)
            db.session.flush()
            record_audit("demo.provision", "user", user.id, f"role={role}", user=None)
        else:
            user.role = role
            user.active = True
        db.session.commit()


def _register_blueprints(app: Flask) -> None:
    from .admin import admin_bp
    from .api import api_bp
    from .auth import auth_bp
    from .main import main_bp
    from .user import user_bp

    for blueprint in (main_bp, auth_bp, admin_bp, user_bp, api_bp):
        app.register_blueprint(blueprint)


def _register_errors(app: Flask) -> None:
    def wants_json() -> bool:
        return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"

    @app.errorhandler(CSRFError)
    def handle_csrf(error):
        if wants_json():
            return jsonify({"ok": False, "error": "Invalid or expired CSRF token."}), 400
        flash("Your form security token expired. Please try again.", "warning")
        return redirect(request.referrer or url_for("main.index"))

    @app.errorhandler(403)
    def forbidden(_error):
        if wants_json():
            return jsonify({"ok": False, "error": "Permission denied."}), 403
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_error):
        if wants_json():
            return jsonify({"ok": False, "error": "Not found."}), 404
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        if wants_json():
            return jsonify({"ok": False, "error": "Uploaded file is too large."}), 413
        return render_template("errors/413.html"), 413

    @app.errorhandler(500)
    def server_error(_error):
        db.session.rollback()
        if wants_json():
            return jsonify({"ok": False, "error": "Internal server error."}), 500
        return render_template("errors/500.html"), 500

    @app.errorhandler(HTTPException)
    def http_error(error):
        if wants_json():
            return jsonify({"ok": False, "error": error.description}), error.code or 500
        if error.code in {403, 404, 413, 500}:
            return error
        flash(error.description, "warning")
        return redirect(url_for("main.index"))


def _register_context(app: Flask) -> None:
    @app.template_global("page_url")
    def page_url(page: int) -> str:
        from urllib.parse import urlencode

        args = request.args.to_dict(flat=True)
        args["page"] = page
        return f"{request.path}?{urlencode(args)}"

    @app.context_processor
    def inject_globals():
        role = "guest"
        if current_user.is_authenticated:
            role = "admin" if current_user.is_admin else "user"

        return {
            "app_name": app.config.get("APP_NAME", "FraudShield"),
            "app_subtitle": app.config.get("APP_SUBTITLE"),
            "app_version": app.config.get("APP_VERSION"),
            "project_title": app.config.get("PROJECT_TITLE"),
            "current_role": role,
            "demo_login_enabled": bool(app.config.get("ENABLE_DEMO_ACCOUNTS")),
            "demo_admin_email": app.config.get("DEMO_ADMIN_EMAIL"),
            "demo_admin_password": app.config.get("DEMO_ADMIN_PASSWORD"),
            "demo_user_email": app.config.get("DEMO_USER_EMAIL"),
            "demo_user_password": app.config.get("DEMO_USER_PASSWORD"),
            "theme_editions": THEME_EDITIONS,
            "admin_nav": ADMIN_NAV,
            "user_nav": USER_NAV,
            "current_year": datetime.utcnow().year,
            "nav_counts": {
                "datasets": Dataset.query.count(),
                "experiments": Experiment.query.filter_by(status="Completed").count(),
                "predictions": Prediction.query.count(),
            },
        }

    @app.template_filter("dt")
    def format_dt(value, fmt="%d %b %Y, %H:%M"):
        if not value:
            return "—"
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return value
        try:
            return value.strftime(fmt)
        except Exception:
            return str(value)

    @app.template_filter("pct")
    def format_pct(value, digits=1):
        if value is None or value == "":
            return "—"
        try:
            return f"{float(value) * 100:.{digits}f}%"
        except (TypeError, ValueError):
            return "—"

    @app.template_filter("num")
    def format_num(value):
        if value is None or value == "":
            return "—"
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    @app.template_filter("dec")
    def format_dec(value, digits=3):
        if value is None or value == "":
            return "—"
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "—"

    @app.template_filter("money")
    def format_money(value):
        try:
            return f"${float(value):,.2f}"
        except (TypeError, ValueError):
            return "—"

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


def _register_cli(app: Flask) -> None:
    @app.cli.command("seed-demo")
    def seed_demo_command():
        """Create demo users (if enabled) and a clearly labelled dataset."""
        ensure_demo_accounts(app)
        from .services import ensure_demo_dataset

        dataset = ensure_demo_dataset(app)
        print(f"Demo dataset ready: #{dataset.id} ({dataset.row_count} rows, synthetic=True).")

    @app.cli.command("create-admin")
    def create_admin_command():
        email = os.environ.get("FRAUDSHIELD_ADMIN_EMAIL", "admin@fraudshield.local")
        password = os.environ.get("FRAUDSHIELD_ADMIN_PASSWORD")
        if not password:
            print("Set FRAUDSHIELD_ADMIN_PASSWORD before creating an administrator.")
            return
        user = User.query.filter_by(email=email).first()
        if not user:
            user = User(full_name="FraudShield Administrator", email=email, role="admin", active=True)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
        print(f"Administrator ensured: {email}")

    @app.cli.command("bootstrap-demo")
    def bootstrap_demo_command():
        """Seed demo accounts/data and train one experiment for each scenario."""
        from .services import ensure_demo_dataset, start_preprocessing, start_training

        ensure_demo_accounts(app)
        dataset = ensure_demo_dataset(app)
        admin = User.query.filter_by(role="admin").first()
        if not admin:
            print("No administrator exists. Set FRAUDSHIELD_ADMIN_* or enable demo accounts.")
            return
        if Dataset.query.get(dataset.id).processed_path:
            print("A processed dataset already exists.")
            return
        with app.app_context():
            run = start_preprocessing(app, dataset, {
                "validation_size": 0.15, "test_size": 0.15, "drop_duplicates": True,
                "max_categories": 25, "random_seed": 42,
                "imbalance": {"method": "smote-enn", "sampling_strategy": "auto"},
                "graph": {"knn_edges": True, "knn_neighbors": 10, "neighbor_pca_dim": 16, "embedding_dim": 32, "seed": 42},
            }, admin)
            print(f"Preprocessing run #{run.id} started. Use the admin UI for training.")
    @app.cli.command("seed-users")
    def seed_users_command():
        ensure_demo_accounts(app)
        print("Demo accounts ensured when ENABLE_DEMO_ACCOUNTS=true.")


def create_app(config_name: str | None = None) -> Flask:
    _load_dotenv()
    app = Flask(__name__, template_folder="templates", static_folder="static")
    name = config_name or os.environ.get("FRAUDSHIELD_CONFIG", "development")
    config_class = CONFIG_BY_NAME.get(name, CONFIG_BY_NAME["development"])
    app.config.from_object(config_class)
    config_dict = {key: app.config.get(key) for key in (
        "ENV", "SECRET_KEY", "ENABLE_DEMO_ACCOUNTS", "SQLALCHEMY_DATABASE_URI"
    )}
    validate_production(config_dict)
    _ensure_directories(app)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    from models import User as UserModel

    @login_manager.user_loader
    def load_user(user_id: str):
        try:
            return db.session.get(UserModel, int(user_id))
        except (TypeError, ValueError):
            return None

    @login_manager.unauthorized_handler
    def unauthorized():
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Authentication required."}), 401
        flash("Please sign in to continue.", "info")
        return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))

    _register_errors(app)
    _register_context(app)

    with app.app_context():
        db.create_all()
        _ensure_roles()
        if app.config.get("ENABLE_DEMO_ACCOUNTS"):
            ensure_demo_accounts(app)

    _register_blueprints(app)
    _register_cli(app)

    @app.route("/project-6/fraudshield/theme")
    def theme_info():
        return jsonify({"editions": THEME_EDITIONS})

    return app
