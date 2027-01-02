# %% 1. Read only the cleaned file and reserve later time windows
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.sparse import csr_matrix
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from ieee_history import previous_gap, prior_activity


def memory():
    gc.collect()
    if sys.platform.startswith("linux"):
        import resource

        print(
            "Peak process MB",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6),
        )
    else:
        print("Current process MB", round(psutil.Process().memory_info().rss / 1e6))


def prepare_features(root, purchase=None):
    """Shared chronological preparation for training and a later, unlabeled purchase."""
    src = root / "data" / "IEEE_clean.zip"
    cats = [
        "ProductCD",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "addr2",
        "P_emaildomain",
        "R_emaildomain",
        "M1",
        "M2",
        "M3",
        "M4",
        "DeviceType",
        "DeviceInfo",
        "id_12",
        "id_15",
        "id_30",
        "id_31",
        "product_network",
    ]
    header = pd.read_csv(src, nrows=0).columns
    types = {
        c: "category"
        if c in cats + ["split"]
        else "int32"
        if c in ["TransactionID", "TransactionDT", "isFraud"]
        else "float32"
        for c in header
    }
    d = pd.read_csv(src, dtype=types)
    if not (
        d.TransactionID.is_unique
        and d.TransactionDT.is_monotonic_increasing
        and d.isFraud.isin([0, 1]).all()
    ):
        raise ValueError(
            "Expected unique, chronological transactions with binary labels"
        )
    if purchase is not None:
        from ieee_live import append_purchase
        d = append_purchase(d, purchase, cats)
    t = d.pop("TransactionDT").to_numpy()
    ids = d.pop("TransactionID").to_numpy()
    y = d.pop("isFraud").to_numpy()
    split = d.pop("split")
    N = len(y)
    a, b = [int(np.flatnonzero(split == s)[0]) for s in ["validation", "test"]]
    k = int(t.searchsorted(t[a // 4]))
    if not (
        (split[:a] == "train").all()
        and (split[a:b] == "validation").all()
        and (split[b:] == "test").all()
    ):
        raise ValueError("Split must be train, validation, test in order")
    if not all(t[u - 1] < t[u] for u in [k, a, b]):
        raise ValueError("Time windows must not overlap")
    print("Encoder, booster, validation, test", k, a - k, b - a, N - b)
    # %% 2. Restore missing flags, encode time and build entity proxies
    for c in cats:
        if "MISSING" not in d[c].cat.categories:
            d[c] = d[c].cat.add_categories(["MISSING"])
        d[c] = d[c].fillna("MISSING")
    d["has_identity"] = (
        d[["DeviceType", "DeviceInfo", "id_12", "id_15", "id_30", "id_31"]]
        .ne("MISSING")
        .any(axis=1)
        .astype("float32")
    )
    # Refit medians on the encoder window using the saved missing flags
    for c in [s[:-8] for s in d if s.endswith("_missing")]:
        z = d[c].mask(d[c + "_missing"].eq(1))
        d[c] = z.fillna(z[:k].median()).fillna(0)
        if re.fullmatch("D[0-9]+", c):
            d[c + "n"] = (z - t / 86400).fillna(-999).astype("float32")
    d["hour"] = (t // 3600 % 24).astype("float32")
    d = d.drop(columns=["relative_hour", "log_amt"])
    amount = d.TransactionAmt
    d["amt_cents"] = (amount - np.floor(amount)).round(3).astype("float32")

    def entity(cols):
        # Integer equivalent of joining the component strings with underscores
        codes = d.groupby(cols, observed=True, sort=False).ngroup().astype("int32")
        return codes.mask(d[cols].eq("MISSING").any(axis=1), -1)

    uid = entity(["card1", "addr1", "P_emaildomain"])
    device = entity(["DeviceInfo"])
    device[
        d.DeviceInfo.str.lower().isin(
            ["windows", "ios device", "macos", "android", "linux", "other"]
        )
    ] = -1
    relations = [
        (uid, 5),
        (entity(["card1", "addr1"]), 3),
        (device, 2),
        (entity(["P_emaildomain", "addr1"]), 1),
    ]

    # %% 3. Use only earlier training purchases for count and amount features
    def history(key, name, stats=False):
        # Collapse ties before computing running totals. Freeze the clock at validation.
        valid = (key >= 0).to_numpy()
        frame = pd.DataFrame(
            {"key": key, "time": np.minimum(t, t[a]), "amt": amount.astype("float64")}
        )
        frame["square"] = frame.amt**2
        groups = frame.groupby(["key", "time"], sort=False)
        tab = groups.agg(n=("amt", "size"), s=("amt", "sum"), sq=("square", "sum"))
        past = tab.groupby(level=0, sort=False).cumsum() - tab
        n, s, sq = past.to_numpy()[groups.ngroup().to_numpy()].T
        n = np.where(valid, n, 0)
        d[name + "_count"] = n.astype("float32")
        if stats:
            mu = np.where(n > 0, s / np.maximum(n, 1), 0)
            var = np.where(n > 0, sq / np.maximum(n, 1) - mu**2, 0)
            d["uid_mean_amt"] = mu.astype("float32")
            d["uid_std_amt"] = np.sqrt(np.maximum(var, 0)).astype("float32")
            d["uid_ratio"] = np.where(mu > 0, amount / np.maximum(mu, 0.001), 1).astype(
                "float32"
            )

    history(uid, "uid", True)
    history(entity(["card1"]), "card1")
    history(entity(["DeviceInfo"]), "DeviceInfo")
    # Reuse only causal amount ratios from the cleaned file. Remove duplicate counts.
    d = d.drop(columns=["card1_prior_count", "ProductCD_prior_count"])

    # Rolling counts use [t-window,t), including earlier unlabelled purchases.
    def velocity(key, prefix):
        order = np.lexsort((t, key))
        # Separate adjacent entities by more than a day.
        clock = (
            key.to_numpy()[order].astype("int64") * (int(t.max()) + 86401) + t[order]
        )
        left = np.searchsorted(clock, clock)
        for seconds in (
            3600,
            86400,
        ):
            counts = left - np.searchsorted(clock, clock - seconds)
            values = np.zeros(N, dtype="int32")
            values[order] = counts
            values[key < 0] = -1
            d[prefix + str(seconds)] = values
        d[prefix + "gap"] = previous_gap(key.to_numpy(), t, order, left)

    velocity(uid, "uid_")
    velocity(relations[1][0], "pair_")
    velocity(device, "device_")
    # Approximate an account by card, address and relative account start day.
    d["start_day"] = (t // 86400 - d.D1).round().astype("int32")
    account = entity(["card1", "addr1", "start_day"]).mask(d.D1_missing.eq(1), -1)
    d = d.drop(columns="start_day")
    d = pd.concat(
        [
            d,
            prior_activity(d, t, account, "account_"),
            prior_activity(d, t, relations[1][0], "billing_"),
        ],
        axis=1,
    )
    del account
    # Relative age and consistency features are known at checkout.
    for col in ["D2", "D3", "D4", "D10", "D15"]:
        d[col + "_diff"] = (d[col] - d.D1).where(
            (d.D1_missing + d[col + "_missing"]) == 0, -999
        )
    d["C1_C14"] = d.C1 - d.C14
    d["C1_C13"] = d.C1 - d.C13
    d["C11_C1"] = d.C11 / (1 + d.C1)
    memory()

    # %% 4. Deduplicate sparse past-to-current edges
    def edges():
        parts = []
        for key, limit in relations:
            grouped = pd.Series(np.arange(N, dtype="int32")).groupby(key, sort=False)
            for lag in range(1, limit + 1):
                src = grouped.shift(lag, fill_value=-1).to_numpy("int32")
                dst = np.flatnonzero((key >= 0) & (src >= 0) & (t[src] < t)).astype(
                    "int32"
                )
                parts.append(np.stack([src[dst], dst]))
        src, dst = np.concatenate(parts, axis=1)
        adj = csr_matrix((np.ones(len(src), "float32"), (dst, src)), shape=(N, N))
        adj.data.fill(1)
        assert np.diff(adj.indptr).max() <= 11
        assert (t[adj.indices] < np.repeat(t, np.diff(adj.indptr))).all()
        print("Directed edges", adj.nnz)
        return adj

    adj = edges()
    relations = None
    del device, uid

    # %% 5. Fit categorical dictionaries and GNN scaler on the earliest window
    def encode():
        extra = {}
        for c in cats:
            freq = d[c][:k].value_counts()
            freq = freq[freq > 0]
            codes = (
                pd.Index(freq.index.astype(str))
                .get_indexer(d[c].astype(str))
                .astype("int32")
            )
            d[c] = codes
            if len(freq) <= 12:
                for q in range(len(freq)):
                    extra[c + "_" + str(q)] = (codes == q).astype("float32")
            else:
                extra[c + "_freq"] = np.log1p(np.r_[freq.values, 0][codes]).astype(
                    "float32"
                )
        numeric = [c for c in d if c not in cats]
        X = np.empty((N, len(numeric) + len(extra)), "float32")
        for h, c in enumerate(numeric):
            z = d[c].to_numpy("float32")
            X[:, h] = np.sign(z) * np.log1p(abs(z))
        for h, z in enumerate(extra.values(), len(numeric)):
            X[:, h] = z
        scaler = StandardScaler(copy=False).fit(X[:k])
        for start in range(0, N, 8192):
            chunk = X[start : start + 8192]
            np.clip(scaler.transform(chunk), -6, 6, out=chunk)
        assert np.isfinite(X).all()
        return X

    X = encode()
    print(X.shape)
    memory()
    return d, X, adj, ids, y, k, a, b, cats


def make_encoder(features, adj):
    import torch
    from torch import nn
    from torch_geometric.nn import SAGEConv
    N = len(features)
    class Encoder(nn.Module):
        def __init__(self, p):
            super().__init__()
            self.sage = SAGEConv((p, p), 64, aggr="mean")
            self.skip = nn.Linear(p, 64, bias=False)
            self.body = nn.Sequential(
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.LayerNorm(32),
                nn.ReLU(),
            )
            self.head = nn.Linear(32, 1)

        def forward(self, idx):
            # Only convert each small sparse batch to the int64 indices required by PyG.
            batch = adj[idx].tocoo()
            edge_index = torch.from_numpy(np.stack([batch.col, batch.row])).long()
            x = features[idx]
            h = self.sage((features, x), edge_index, size=(N, len(idx))) + self.skip(x)
            z = self.body(h)
            return z, self.head(z).flatten()

    return Encoder(features.shape[1])


def main():
    root = Path(__file__).resolve().parent
    out = root / "ieee_results"
    out.mkdir(exist_ok=True)
    d, X, adj, ids, y, k, a, b, cats = prepare_features(root)
    N = len(y)
    # %% 6. Mini-batch residual GraphSAGE on CPU
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    features = torch.from_numpy(X)

    net = make_encoder(features, adj)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))
    targets = torch.from_numpy(y[:k].astype("float32"))
    for epoch in range(10):
        net.train()
        losses = []
        for idx in np.array_split(rng.permutation(k), int(np.ceil(k / 1024))):
            opt.zero_grad(set_to_none=True)
            _, logits = net(idx)
            loss = criterion(logits, targets[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print("Epoch", epoch + 1, "loss", round(np.mean(losses), 5))
    torch.save(net.state_dict(), out / "encoder.pt")
    # %% 7. Freeze the encoder and generate 32 features per later transaction
    net.eval()
    gnn_scores = np.zeros(N, dtype="float32")
    Z = np.empty((N - k, 32), "float32")
    with torch.no_grad():
        for s in range(k, N, 2048):
            end = min(s + 2048, N)
            z, raw = net(np.arange(s, end))
            Z[s - k : end - k] = z.numpy()
            gnn_scores[s:end] = raw.sigmoid().numpy()
    assert np.isfinite(Z).all()
    features = adj = None
    del X, net, opt, loss, logits, targets
    memory()
    # %% 8. Train a weighted LightGBM model on the following time window
    import lightgbm as lgb

    names = list(d.columns) + [f"emb_{i}" for i in range(32)]

    def block(left, right):
        x = d.iloc[left:right].to_numpy("float32")
        return np.column_stack([x, Z[left - k : right - k]]) if hybrid else x

    def fit_booster():
        train = lgb.Dataset(
            block(k, a), label=y[k:a], feature_name=names, categorical_feature=cats
        )
        valid = lgb.Dataset(block(a, b), label=y[a:b], reference=train)
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": 0.055,
            "num_leaves": 63,
            "min_data_in_leaf": 60,
            "lambda_l2": 3,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "scale_pos_weight": 2.0,
            "max_bin": 127,
            "num_threads": 2,
            "force_col_wise": True,
            "verbosity": -1,
            "seed": 42,
            "histogram_pool_size": 96,
        }
        return lgb.train(
            params,
            train,
            num_boost_round=1000,
            valid_sets=[valid],
            callbacks=[lgb.early_stopping(60), lgb.log_evaluation(50)],
        )

    def report(label, actual, score):
        result = []
        ap = average_precision_score(actual, score)
        roc = roc_auc_score(actual, score)
        for mode, cut in cuts.items():
            tn, fp, fn, tp = confusion_matrix(
                actual, score >= cut, labels=[0, 1]
            ).ravel()
            result.append(
                {
                    "split": label,
                    "mode": mode,
                    "threshold": cut,
                    "accuracy": (tp + tn) / len(score),
                    "precision": tp / max(tp + fp, 1),
                    "recall": tp / max(tp + fn, 1),
                    "F1": 2 * tp / max(2 * tp + fp + fn, 1),
                    "ROC_AUC": roc,
                    "AP": ap,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                }
            )
        return result

    # Lock all validation operating points before reporting the held-out metrics.
    def select(pv, label):
        p, r, thresholds = precision_recall_curve(y[a:b], pv)
        p, r = p[:-1], r[:-1]
        f = 2 * p * r / np.maximum(p + r, 1e-12)
        cuts = {"balanced": thresholds[f.argmax()]}
        allowed = np.flatnonzero(p >= 0.75)
        if allowed.size:
            cuts["precision75"] = thresholds[allowed[f[allowed].argmax()]]
        else:
            print("No nonempty validation alert set met 75% precision")
        pd.DataFrame(
            {"threshold": thresholds, "precision": p, "recall": r, "F1": f}
        ).to_csv(out / (label + "_frontier.csv"), index=False)
        return cuts

    configs = {"GraphSAGE": {}}
    runs = {}
    runs["GraphSAGE"] = (gnn_scores[k:], select(gnn_scores[a:b], "GraphSAGE"))
    for hybrid, label in [(False, "Tabular"), (True, "Hybrid")]:
        print("Training", label, flush=True)
        names = list(d.columns) + ([f"emb_{i}" for i in range(32)] if hybrid else [])
        model = fit_booster()
        configs[label] = {"classifier": model.params, "best_iteration": model.best_iteration}
        model.save_model(str(out / (label + ".txt")))
        pd.DataFrame(
            {"feature": names, "gain": model.feature_importance("gain")}
        ).sort_values("gain", ascending=False).to_csv(
            out / (label + "_gain.csv"), index=False
        )
        scores = model.predict(block(a, N), num_threads=2)
        runs[label] = (scores, select(scores[: b - a], label))
        del model
        memory()
    rows = []
    pred = pd.DataFrame({"TransactionID": ids[b:], "isFraud": y[b:]})
    for label, (scores, cuts) in runs.items():
        scores = scores[-(N - a) :]
        pred[label] = scores[b - a :]
        for row in report("validation", y[a:b], scores[: b - a]) + report(
            "test", y[b:], scores[b - a :]
        ):
            config = dict(configs[label], random_seed=42, split="chronological",
                          encoder_rows=k if label != "Tabular" else 0,
                          booster_rows=a-k if label != "GraphSAGE" else 0)
            if label != "Tabular":
                config["gnn"] = dict(hidden_dim=64, embedding_dim=32, dropout=0.3,
                                     learning_rate=0.002, epochs=10, pos_weight=4)
            rows.append(dict(model=label, **row, run_config=json.dumps(config, default=str)))
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    pred.to_csv(out / "scores.tmp", index=False)
    (out / "scores.tmp").replace(out / "scores.csv")
    results.to_csv(out / "metrics.tmp", index=False)
    (out / "metrics.tmp").replace(out / "metrics.csv")
    memory()


if __name__ == "__main__":
    main()
