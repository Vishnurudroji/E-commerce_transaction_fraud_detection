"""Clearly labelled synthetic demonstration data.

The generated file is never presented as the Kaggle dataset or as a paper
reproduction. It exists so the interface and pipeline can be exercised locally.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PAYMENT_METHODS = ["credit_card", "debit_card", "paypal", "bank_transfer", "apple_pay"]
CATEGORIES = ["electronics", "fashion", "home", "grocery", "beauty", "sports", "books"]
DEVICES = ["mobile", "desktop", "tablet", "pos"]
LOCATIONS = ["London", "Manchester", "Birmingham", "Leeds", "Glasgow", "Bristol", "Liverpool"]
IPS = [f"203.0.{i}.{j}" for i in range(0, 12) for j in range(1, 18)]
STREETS = [f"{i} Market Street" for i in range(1, 45)] + [f"{i} Station Road" for i in range(1, 45)]


def generate_frame(rows: int = 900, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, 0, 0, 0)
    records = []
    base_ips = rng.sample(IPS, 140)
    for i in range(rows):
        ts = start + timedelta(minutes=rng.randrange(0, 365 * 24 * 60))
        hour = ts.hour
        amount = round(float(np_rng.lognormal(mean=4.2, sigma=0.9)), 2)
        quantity = int(max(1, np_rng.poisson(1.6)))
        age = int(np_rng.integers(18, 76))
        account_age = int(np_rng.exponential(220))
        device = rng.choice(DEVICES)
        payment = rng.choice(PAYMENT_METHODS)
        category = rng.choice(CATEGORIES)
        location = rng.choice(LOCATIONS)
        shipping = rng.choice(STREETS)
        billing = shipping if rng.random() > 0.12 else rng.choice(STREETS)
        ip = rng.choice(base_ips)
        # Deterministic, documented demonstration signal. Not a scientific model.
        score = 0.0
        score += 1.15 if hour <= 5 or hour >= 23 else 0.0
        score += 0.9 if amount > 420 else 0.0
        score += 0.75 if account_age < 14 else 0.0
        score += 0.65 if shipping != billing else 0.0
        score += 0.45 if category == "electronics" and amount > 250 else 0.0
        score += 0.4 if quantity >= 5 else 0.0
        score += 0.35 if device == "mobile" and hour <= 5 else 0.0
        score += rng.uniform(-1.2, 1.2)
        fraud = 1 if score >= 1.55 else 0
        # Guarantee a learnable minority class without making it implausibly common.
        if i < 45:
            fraud = i % 2
        records.append(
            {
                "Transaction ID": f"TXN-{100000 + i}",
                "Customer ID": f"CUST-{rng.randrange(1, 380):05d}",
                "Transaction Amount": amount,
                "Transaction Date": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Payment Method": payment,
                "Product Category": category,
                "Quantity": quantity,
                "Customer Age": age,
                "Customer Location": location,
                "Device Used": device,
                "IP Address": ip,
                "Shipping Address": shipping,
                "Billing Address": billing,
                "Account Age Days": account_age,
                "Transaction Hour": hour,
                "Is Fraudulent": fraud,
            }
        )
    return pd.DataFrame(records)


def write_demo_csv(path: str | Path, rows: int = 900, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_frame(rows=rows, seed=seed)
    frame.to_csv(path, index=False)
    return path
