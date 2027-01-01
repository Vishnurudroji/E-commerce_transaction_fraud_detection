"""Shared authentication routes for the FraudShield project namespace."""
from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import urlparse

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_user, logout_user

from extensions import db
from models import User, record_audit
from .services import ensure_demo_dataset

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _safe_next(value: str | None) -> str | None:
    if not value:
        return None
    target = urlparse(value)
    if target.scheme or target.netloc:
        return None
    if not target.path.startswith("/project-6/fraudshield"):
        return None
    return value


def _home_for(user: User):
    if user.is_admin:
        return url_for("admin.home")
    return url_for("user.home")


@auth_bp.route("/login", methods=["GET", "POST"])
@auth_bp.route("/project-6/fraudshield/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(_home_for(current_user))
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))
        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            flash("Email or password is incorrect.", "error")
            return render_template("auth/login.html", email=email), 401
        if not user.active:
            flash("This account is disabled. Contact an administrator.", "error")
            return render_template("auth/login.html", email=email), 403
        login_user(user, remember=remember)
        user.last_login_at = datetime.utcnow()
        user.last_activity_at = datetime.utcnow()
        record_audit("auth.login", "user", user.id, f"role={user.role}", user=user)
        db.session.commit()
        flash(f"Welcome back, {user.full_name.split()[0] if user.full_name else 'there'}.", "success")
        next_url = _safe_next(request.args.get("next"))
        return redirect(next_url or _home_for(user))
    return render_template("auth/login.html", email="")


@auth_bp.route("/register", methods=["GET", "POST"])
@auth_bp.route("/project-6/fraudshield/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(_home_for(current_user))
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        terms = bool(request.form.get("terms"))
        errors = []
        if len(full_name) < 2:
            errors.append("Enter your full name.")
        if not EMAIL_RE.match(email):
            errors.append("Enter a valid email address.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters.")
        if not re.search(r"[A-Z]", password):
            errors.append("Password must include an uppercase letter.")
        if not re.search(r"[a-z]", password):
            errors.append("Password must include a lowercase letter.")
        if not re.search(r"\d", password):
            errors.append("Password must include a number.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if not terms:
            errors.append("Please acknowledge the responsible-use terms.")
        if User.query.filter_by(email=email).first():
            errors.append("An account with that email already exists.")
        if email in {current_app.config.get("DEMO_ADMIN_EMAIL"), current_app.config.get("DEMO_USER_EMAIL")}:
            errors.append("This email is reserved for demonstration accounts.")
        if errors:
            for error in errors:
                flash(error, "error")
            return render_template("auth/register.html", full_name=full_name, email=email), 400
        user = User(full_name=full_name, email=email, role="user", active=True)
        user.set_password(password)
        db.session.add(user)
        db.session.flush()
        record_audit("auth.register", "user", user.id, "Self-service user registration", user=user)
        db.session.commit()
        login_user(user)
        flash("Account created. You are signed in to the user workspace.", "success")
        try:
            ensure_demo_dataset(current_app)
        except Exception:
            db.session.rollback()
        return redirect(url_for("user.home"))
    return render_template("auth/register.html", full_name="", email="")


@auth_bp.route("/logout", methods=["POST", "GET"])
@auth_bp.route("/project-6/fraudshield/logout", methods=["POST", "GET"])
def logout():
    if current_user.is_authenticated:
        record_audit("auth.logout", "user", current_user.id, "", user=current_user)
        db.session.commit()
        logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("main.index"))


@auth_bp.route("/dashboard", methods=["GET"])
def dashboard_redirect():
    if not current_user.is_authenticated:
        return redirect(url_for("auth.login"))
    return redirect(_home_for(current_user))
