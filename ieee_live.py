"""Append one hypothetical checkout after the IEEE history. No fitting of model weights."""
import hashlib
import io
import math

import numpy as np
import pandas as pd

COUNTS = "C1 C2 C4 C5 C6 C11 C13 C14".split()
CATEGORIES = "card1 card2 card3 card4 card5 card6 addr1 addr2 P_emaildomain R_emaildomain DeviceType DeviceInfo id_12 id_15 id_30 id_31 M1 M2 M3 M4".split()
OPTIONAL = "D1 D2 D3 D4 D10 D15 V12 V19 V35 V45 V53 V75 V283 V308 V317".split()


def parse_purchase(form):
    purchase = {}
    for key in ["TransactionAmt", "seconds"] + COUNTS + OPTIONAL:
        raw = form.get(key, "").strip()
        if not raw and key in COUNTS + OPTIONAL:
            continue
        try:
            x = float(raw)
        except ValueError:
            raise ValueError(f"Enter a number for {key}.") from None
        if not math.isfinite(x) or not 0 <= x <= 1e8 or (key == "TransactionAmt" and x <= 0):
            raise ValueError(f"Invalid {key}.")
        if key == "seconds" and (not x.is_integer() or not 1 <= x <= 31536000):
            raise ValueError("Use 1 to 31536000 seconds after the reference history.")
        purchase[key] = x
    if form.get("ProductCD") not in ("W","C","R","H","S"):
        raise ValueError("Choose a product code.")
    purchase["ProductCD"] = form["ProductCD"]
    for key in CATEGORIES:
        value = form.get(key, "").strip()
        if len(value) > 100:
            raise ValueError(f"Invalid {key}.")
        purchase[key] = value or "MISSING"
    return purchase


def append_purchase(d, purchase, cats):
    row = dict(purchase)
    t = int(d.TransactionDT.iloc[-1]) + int(row.pop("seconds"))
    row.update(TransactionID=int(d.TransactionID.max()) + 1, TransactionDT=t,
               split="test", isFraud=-1, relative_weekday=((t - int(d.TransactionDT.iloc[0])) // 86400) % 7)
    row["product_network"] = row["ProductCD"] + "_" + row["card4"]
    for c in COUNTS:
        if c not in row:
            row[c] = d.loc[d.split == "train", c].median()
    for c in OPTIONAL:
        row[c + "_missing"] = int(c not in row)
    for key in ("card1", "ProductCD"):
        past = d.loc[d[key] == row[key], "TransactionAmt"]
        avg = past.mean() if row[key] != "MISSING" and len(past) else 0
        row["amt_to_" + key + "_mean"] = row["TransactionAmt"] / avg if avg > 0 else 1
    # Keep the original category order, including ties in the frequency encoder.
    for c in cats:
        if row[c] not in d[c].cat.categories:
            row[c] = "MISSING"
            if "MISSING" not in d[c].cat.categories:
                d[c] = d[c].cat.add_categories(["MISSING"])
    extra = pd.DataFrame([{c: row.get(c, 0) for c in d}]).astype(d.dtypes)
    return pd.concat([d, extra], ignore_index=True)


def score(root, fingerprint, purchase):
    import torch
    import lightgbm as lgb
    from train_ieee import prepare_features, make_encoder
    folder = root / "ieee_results"
    raw = (folder / "metrics.csv").read_bytes()
    scores = (folder / "scores.csv").read_bytes()
    if hashlib.sha256(raw + b"\0" + scores).hexdigest() != fingerprint:
        raise ValueError("Select the experiment group matching the current IEEE model files.")
    reference = pd.read_csv(io.BytesIO(scores), nrows=32)
    del scores
    weights = torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True)
    boosters = {key: lgb.Booster(model_file=str(folder / (key + ".txt"))) for key in ("Tabular", "Hybrid")}
    d, X, adj, ids, _, _, _, start, _ = prepare_features(root, purchase)
    idx = np.r_[np.arange(start, start + len(reference)), len(ids)-1]
    if not np.array_equal(ids[idx[:-1]], reference.TransactionID):
        raise ValueError("The IEEE dataset does not match this experiment.")
    model = make_encoder(torch.from_numpy(X), adj)
    model.load_state_dict(weights)
    model.eval()
    with torch.no_grad():
        emb, logits = model(idx)
        outputs = {"GraphSAGE": logits.sigmoid().numpy()}
    rows = d.iloc[idx].to_numpy("float32")
    for key, booster in boosters.items():
        values = rows if key == "Tabular" else np.column_stack([rows, emb.numpy()])
        outputs[key] = booster.predict(values, num_threads=2)
    for name, values in outputs.items():
        if not np.allclose(values[:-1], reference[name], atol=2e-5) or not 0 <= values[-1] <= 1:
            raise ValueError(f"{name} failed the reference score check. Restore the matching model files.")
    return {key: float(values[-1]) for key, values in outputs.items()}, int(adj.indptr[-1]-adj.indptr[-2])
