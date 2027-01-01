"""Role enforcement helpers. Never trust the frontend for authorization."""
from __future__ import annotations

from functools import wraps

from flask import abort, flash, jsonify, redirect, request, url_for
from flask_login import current_user

from models import record_audit
from extensions import db


def _wants_json() -> bool:
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def _unauthenticated():
    if _wants_json():
        return jsonify({"ok": False, "error": "Authentication required."}), 401
    flash("Please sign in to continue.", "info")
    return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return _unauthenticated()
        if not current_user.is_admin:
            record_audit("authz.denied", "admin_route", request.path, "Non-admin attempted admin access", user=current_user)
            db.session.commit()
            abort(403)
        return view(*args, **kwargs)

    return wrapped


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return _unauthenticated()
        return view(*args, **kwargs)

    return wrapped


def user_only(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
        if current_user.is_admin:
            # Admins may inspect their own dashboard, but user prediction data
            # must remain scoped to the authenticated account.
            return view(*args, **kwargs)
        return view(*args, **kwargs)

    return wrapped
