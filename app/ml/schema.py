"""Dataset schema detection and leakage-aware feature engineering.

The loader accepts the common Kaggle e-commerce fraud schema and several
spelling variants. It never assumes that every optional column exists.
"""
from __future__ import annotations

import math
import re
from datetime import datetime

import numpy as np
import pandas as pd

ALIASES: dict[str, list[str]] = {
    "transaction_id": ["transaction id", "transactionid", "txn id", "order id", "orderid", "id"],
    "customer_id": ["customer id", "customerid", "user id", "userid", "account id"],
    "amount": ["transaction amount", "amount", "purchase amount", "transaction value", "value"],
    "timestamp": ["transaction date", "transaction time", "timestamp", "date", "datetime", "order date"],
    "payment_method": ["payment method", "paymentmethod", "payment type", "payment"],
    "product_category": ["product category", "productcategory", "category", "product type"],
    "quantity": ["quantity", "qty", "units"],
    "customer_age": ["customer age", "customerage", "age"],
    "customer_location": ["customer location", "customerlocation", "location", "city", "region"],
    "device": ["device used", "device", "device type", "deviceused"],
    "ip": ["ip address", "ipaddress", "ip", "ip addr"],
    "shipping_address": ["shipping address", "shippingaddress", "shipping", "ship address"],
    "billing_address": ["billing address", "billingaddress", "billing", "bill address"],
    "account_age": ["account age days", "account age", "accountagedays", "account age (days)"],
    "transaction_hour": ["transaction hour", "transactionhour", "hour", "hour of day"],
    "target": ["is fraudulent", "isfraudulent", "is fraud", "isfraud", "fraud", "fraudulent", "class", "label", "target"],
    "customer_age_bin": ["customer age bin", "age bin"],
    "account_age_bin": ["account age bin"],
    "quantity_bin": ["quantity bin"],
}

REQUIRED_CANONICAL = ("target", "amount")
OPTIONAL_CANONICAL = tuple(k for k in ALIASES if k not in REQUIRED_CANONICAL)
ENTITY_COLUMNS = (
    "device",
    "payment_method",
    "product_category",
    "ip",
    "shipping_address",
    "billing_address",
    "customer_age_bin",
    "account_age_bin",
    "quantity_bin",
)


def normalize_col(name: str) -> str:
    value = str(name).strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def detect_schema(df: pd.DataFrame) -> dict[str, str | None]:
    normalized = {normalize_col(c): c for c in df.columns}
    found: dict[str, str | None] = {}
    used: set[str] = set()
    for canonical, aliases in ALIASES.items():
        match = None
        for alias in aliases:
            key = normalize_col(alias)
            if key in normalized and normalized[key] not in used:
                match = normalized[key]
                break
        # Support "is_fraud" style column names that normalize differently.
        if match is None:
            for key, original in normalized.items():
                if original in used:
                    continue
                if canonical == "target" and ("fraud" in key or key in {"label", "target", "class"}):
                    match = original
                    break
        found[canonical] = match
        if match:
            used.add(match)
    return found


def _coerce_target(series: pd.Series) -> tuple[pd.Series, str | None]:
    values = series.dropna()
    if values.empty:
        return pd.Series([pd.NA] * len(series)), "Target column is empty."
    if pd.api.types.is_numeric_dtype(values):
        unique = sorted(set(values.astype(float).unique()))
        if set(unique).issubset({0.0, 1.0}):
            return series.astype("Int64"), None
        # Some datasets use 1/2 or 0/2 labels. Map the minority to fraud, but
        # only when there are exactly two classes.
        if len(unique) == 2:
            mapping = {unique[0]: 0, unique[1]: 1}
            return series.map(mapping).astype("Int64"), (
                f"Target values {unique} were mapped to 0/1 (larger value = fraud)."
            )
        return pd.Series([pd.NA] * len(series)), "Target must be binary."
    text = values.astype(str).str.strip().str.lower()
    positive = {"1", "yes", "true", "fraud", "fraudulent", "y", "t", "fraudster"}
    negative = {"0", "no", "false", "legit", "legitimate", "n", "f", "normal"}
    if set(text.unique()).issubset(positive | negative):
        mapped = text.map(lambda v: 1 if v in positive else 0)
        return mapped.astype("Int64"), None
    return pd.Series([pd.NA] * len(series)), "Target must contain binary labels (0/1, yes/no, fraud/legit)."


def class_distribution(target: pd.Series) -> dict:
    clean = target.dropna().astype(int)
    counts = clean.value_counts().to_dict()
    total = int(clean.shape[0])
    return {
        "legitimate": int(counts.get(0, 0)),
        "fraud": int(counts.get(1, 0)),
        "total": total,
        "fraud_rate": round(float(counts.get(1, 0)) / total, 6) if total else 0.0,
    }


def validate_dataframe(df: pd.DataFrame, max_rows: int | None = None) -> dict:
    schema = detect_schema(df)
    errors: list[str] = []
    warnings: list[str] = []
    for key in REQUIRED_CANONICAL:
        if not schema.get(key):
            errors.append(f"Required column not found: {key.replace('_', ' ').title()}.")
    if not schema.get("transaction_id"):
        warnings.append(
            "No transaction identifier column was detected; synthetic row identifiers will be used for predictions."
        )
    if not schema.get("timestamp"):
        warnings.append("No transaction timestamp column was detected; time-based features will use neutral defaults.")
    if len(df) == 0:
        errors.append("The uploaded file contains no data rows.")
    if max_rows and len(df) > max_rows:
        errors.append(f"Dataset contains {len(df):,} rows; the configured limit is {max_rows:,}.")
    target = None
    if schema.get("target"):
        target, target_warning = _coerce_target(df[schema["target"]])
        if target_warning:
            if "must" in target_warning or "empty" in target_warning:
                errors.append(target_warning)
            else:
                warnings.append(target_warning)
        if target is not None:
            counts = class_distribution(target)
            if counts["total"] and counts["fraud"] == 0:
                errors.append("The target column contains no fraud examples. A supervised experiment cannot be trained.")
            if 0 < counts["fraud"] < 10:
                warnings.append(
                    f"Only {counts['fraud']} fraud examples are present. Stratified splitting and SMOTE-ENN may be unstable."
                )
    dist = class_distribution(target) if target is not None else {}
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "schema": {k: v for k, v in schema.items() if v},
        "missing": {str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0},
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "class_distribution": dist,
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": [str(c) for c in df.columns],
    }


def _to_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", utc=True)
    except Exception:
        return pd.Series(pd.NaT, index=series.index)


def _safe_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _bin_numeric(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    cut = pd.cut(numeric, bins=edges, labels=labels, include_lowest=True)
    return cut.astype("object").where(cut.notna(), "unknown").astype(str)


def engineer_features(df: pd.DataFrame, schema: dict[str, str | None]) -> pd.DataFrame:
    """Create model features from a raw transaction frame.

    This function is stateless. All fitting (scaling/encoding) occurs later and
    only on the training split.
    """
    out = pd.DataFrame(index=df.index)
    out["amount"] = _safe_numeric(df[schema["amount"]]) if schema.get("amount") else 0.0
    out["amount_log"] = np.log1p(np.clip(out["amount"], 0, None))
    out["high_amount"] = (out["amount"] > 250).astype(int)

    quantity = _safe_numeric(df[schema["quantity"]], 1.0) if schema.get("quantity") else pd.Series(1.0, index=df.index)
    quantity = quantity.clip(lower=0)
    out["quantity"] = quantity
    out["amount_per_unit"] = out["amount"] / quantity.replace(0, np.nan)
    out["amount_per_unit"] = out["amount_per_unit"].replace([np.inf, -np.inf], np.nan)

    if schema.get("customer_age"):
        age = _safe_numeric(df[schema["customer_age"]], np.nan)
        out["customer_age"] = age
        out["customer_age_bin"] = _bin_numeric(age, [0, 18, 25, 35, 45, 55, 65, 120],
                                               ["under_18", "18_24", "25_34", "35_44", "45_54", "55_64", "65_plus"])
    else:
        out["customer_age"] = np.nan
        out["customer_age_bin"] = "unknown"

    if schema.get("account_age"):
        account_age = _safe_numeric(df[schema["account_age"]], np.nan)
        out["account_age_days"] = account_age
        out["account_age_bin"] = _bin_numeric(account_age, [-1, 7, 30, 90, 180, 365, 100000],
                                             ["new_0_7", "8_30", "31_90", "91_180", "181_365", "over_365"])
    else:
        out["account_age_days"] = np.nan
        out["account_age_bin"] = "unknown"

    out["quantity_bin"] = _bin_numeric(quantity, [-1, 1, 2, 4, 8, 100000],
                                       ["single", "two", "three_four", "five_eight", "bulk"])

    ts = _to_datetime(df[schema["timestamp"]]) if schema.get("timestamp") else pd.Series(pd.NaT, index=df.index)
    hour = ts.dt.hour if schema.get("timestamp") else pd.Series(np.nan, index=df.index)
    if schema.get("transaction_hour"):
        hour = hour.fillna(_safe_numeric(df[schema["transaction_hour"]], np.nan))
    out["transaction_hour"] = hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["day_of_week"] = ts.dt.dayofweek.astype("Float64")
    out["day_of_month"] = ts.dt.day.astype("Float64")
    out["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    out["business_hours"] = hour.between(9, 17, inclusive="both").astype(int)
    out["late_night"] = ((hour >= 0) & (hour <= 5)).astype(int)
    business_center = 13.0
    out["distance_business_hours"] = np.minimum((hour - business_center).abs(), 24 - (hour - business_center).abs())

    if schema.get("shipping_address") and schema.get("billing_address"):
        ship = df[schema["shipping_address"]].astype(str).str.strip().str.lower()
        bill = df[schema["billing_address"]].astype(str).str.strip().str.lower()
        out["shipping_billing_match"] = (ship == bill).astype(int)
    else:
        out["shipping_billing_match"] = 0

    for canonical in ("payment_method", "product_category", "device", "customer_location"):
        if schema.get(canonical):
            values = df[schema[canonical]].astype("object")
            out[canonical] = values.where(values.notna(), "unknown").astype(str).str.strip().str.lower()
        else:
            out[canonical] = "unknown"

    # Preserve entity identifiers for graph construction. They are not fed to
    # the tabular classifier.
    for canonical in ENTITY_COLUMNS:
        if canonical in {"customer_age_bin", "account_age_bin", "quantity_bin"}:
            continue
        if schema.get(canonical):
            values = df[schema[canonical]]
        else:
            values = pd.Series("unknown", index=df.index)
        out[f"entity_{canonical}"] = values.where(values.notna(), "unknown").astype(str).str.strip().str.lower()
    out["entity_customer_age_bin"] = out["customer_age_bin"]
    out["entity_account_age_bin"] = out["account_age_bin"]
    out["entity_quantity_bin"] = out["quantity_bin"]

    if schema.get("transaction_id"):
        out["__transaction_id"] = df[schema["transaction_id"]].astype(str)
    else:
        out["__transaction_id"] = [f"TXN-{i:08d}" for i in range(len(df))]
    if schema.get("customer_id"):
        out["__customer_id"] = df[schema["customer_id"]].astype(str)
    else:
        out["__customer_id"] = "unknown"

    return out


MODEL_NUMERIC_FEATURES = [
    "amount",
    "amount_log",
    "high_amount",
    "quantity",
    "amount_per_unit",
    "customer_age",
    "account_age_days",
    "transaction_hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "business_hours",
    "late_night",
    "distance_business_hours",
    "shipping_billing_match",
]

MODEL_CATEGORICAL_FEATURES = [
    "payment_method",
    "product_category",
    "device",
    "customer_location",
    "customer_age_bin",
    "account_age_bin",
    "quantity_bin",
]

FEATURE_COLUMNS = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

INPUT_HINTS = {
    "amount": {"label": "Transaction amount", "type": "number", "step": "0.01", "placeholder": "249.99"},
    "quantity": {"label": "Quantity", "type": "number", "step": "1", "placeholder": "1"},
    "customer_age": {"label": "Customer age", "type": "number", "step": "1", "placeholder": "34"},
    "account_age_days": {"label": "Account age (days)", "type": "number", "step": "1", "placeholder": "120"},
    "payment_method": {"label": "Payment method", "type": "text", "placeholder": "credit_card"},
    "product_category": {"label": "Product category", "type": "text", "placeholder": "electronics"},
    "device": {"label": "Device used", "type": "text", "placeholder": "mobile"},
    "customer_location": {"label": "Customer location", "type": "text", "placeholder": "London"},
    "shipping_address": {"label": "Shipping address", "type": "text", "placeholder": "12 Market Street"},
    "billing_address": {"label": "Billing address", "type": "text", "placeholder": "12 Market Street"},
    "ip": {"label": "IP address", "type": "text", "placeholder": "203.0.113.24"},
    "transaction_hour": {"label": "Transaction hour", "type": "number", "step": "1", "placeholder": "14"},
}


def timestamp_to_features(value: datetime | str | None) -> dict:
    if not value:
        return {}
    try:
        dt = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(dt):
            return {}
        return {"timestamp": dt.isoformat()}
    except Exception:
        return {}
