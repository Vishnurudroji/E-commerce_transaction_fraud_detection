# %% 1. Read only the cleaned file and reserve later time windows
import gc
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


def prior_activity(frame, seconds, key, prefix):
    """Compare against purchases strictly before this second, never against labels."""
    valid = key.to_numpy() >= 0
    order = np.lexsort((seconds, key.to_numpy()))
    keys = key.to_numpy()[order]
    clock = keys.astype("int64") * (int(seconds.max()) + 604801) + seconds[order]
    left = np.searchsorted(clock, clock)
    prev = np.maximum(left - 1, 0)
    ok = (left > 0) & (keys == keys[prev]) & valid[order]
    amounts = frame.TransactionAmt.to_numpy()[order]
    out = {}

    def save(name, value, mask=ok):
        values = np.full(len(order), -1, dtype="float32")
        values[order[mask]] = value[mask]
        out[prefix + name] = values

    for window in (600, 604800):
        start = np.searchsorted(clock, clock - window)
        save("count_" + str(window), left - start, valid[order])
    save("amount_delta", np.abs(amounts - amounts[prev]))
    save("repeat_amount", amounts == amounts[prev])
    save("previous_gap", clock - clock[prev])
    # Changes in anonymized counts and device fields can flag sudden behaviour shifts.
    for name in ("C1", "C14", "C11", "C13"):
        value = frame[name].to_numpy()[order]
        save(name + "_delta", value - value[prev])
    for name in ("P_emaildomain", "DeviceInfo", "card2", "addr1"):
        values = frame[name].cat.codes.to_numpy()[order]
        missing = frame[name].cat.categories.get_loc("MISSING")
        save(
            name + "_changed",
            values != values[prev],
            ok & (values != missing) & (values[prev] != missing),
        )
    return pd.DataFrame(out, index=frame.index)


def previous_gap(keys, seconds, order, left):
    """Do not carry a last purchase from another entity into a first purchase."""
    prev = np.maximum(left - 1, 0)
    ordered = keys[order]
    ok = (ordered >= 0) & (left > 0) & (ordered == ordered[prev])
    result = np.full(len(order), -1, dtype="int32")
    result[order[ok]] = seconds[order[ok]] - seconds[order[prev[ok]]]
    return result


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


def main(export=False):
    root = Path(__file__).resolve().parent
    out = root / "sage8_results"
    out.mkdir(exist_ok=True)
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
    t = d.pop("TransactionDT").to_numpy()
    ids = d.pop("TransactionID").to_numpy()
    y = d.pop("isFraud").to_numpy()
    split = d.pop("split")
    N = len(y)
    a, b = [int(np.flatnonzero(split == s)[0]) for s in ["validation", "test"]]
    k = a
    if not (
        (split[:a] == "train").all()
        and (split[a:b] == "validation").all()
        and (split[b:] == "test").all()
    ):
        raise ValueError("Split must be train, validation, test in order")
    if not all(t[u - 1] < t[u] for u in [k, a, b]):
        raise ValueError("Time windows must not overlap")
    print("GraphSAGE train, validation, test", k, b - a, N - b)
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
    d.drop(columns=["relative_hour", "log_amt"], inplace=True)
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
    d.drop(columns=["card1_prior_count", "ProductCD_prior_count"], inplace=True)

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
    d.drop(columns="start_day", inplace=True)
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
    # %% 6. Mini-batch residual GraphSAGE on CPU
    from copy import deepcopy

    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    # Single GraphSAGE layer: cache the sparse mean once, then train both projections.
    d = None
    gc.collect()
    deg = np.diff(adj.indptr)
    adj.data[:] = np.repeat(1 / np.maximum(1, deg), deg)
    neighbours = torch.from_numpy(adj @ X)
    features = torch.from_numpy(X)
    del adj
    memory()

    if export:
        np.savez_compressed(
            out / "test_graph.npz",
            ids=ids[b:],
            labels=y[b:],
            features=X[b:],
            neighbours=neighbours[b:].numpy(),
        )
        return
    from sage_inference import Encoder

    net = Encoder(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))
    targets = torch.from_numpy(y[:k].astype("float32"))

    @torch.no_grad()
    def score(start, stop):
        net.eval()
        return torch.cat(
            [
                net(
                    features[i : min(i + 2048, stop)],
                    neighbours[i : min(i + 2048, stop)],
                )[1].sigmoid()
                for i in range(start, stop, 2048)
            ]
        ).numpy()

    best = -1
    history = []
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=2, factor=0.5
    )
    for epoch in range(30):
        net.train()
        losses = []
        for idx in np.array_split(rng.permutation(k), int(np.ceil(k / 1024))):
            opt.zero_grad(set_to_none=True)
            _, logits = net(features[idx], neighbours[idx])
            loss = criterion(logits, targets[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print("Epoch", epoch + 1, "loss", round(np.mean(losses), 5))
        val = score(a, b)
        ap = average_precision_score(y[a:b], val)
        print("Validation AP", round(ap, 5), flush=True)
        history.append((epoch + 1, np.mean(losses), ap, opt.param_groups[0]["lr"]))
        schedule.step(ap)
        if ap > best:
            best, chosen, weights = ap, epoch + 1, deepcopy(net.state_dict())
        if epoch + 1 - chosen >= 6:
            break
    net.load_state_dict(weights)
    p, r, tau = precision_recall_curve(y[a:b], score(a, b))
    f = 2 * p[:-1] * r[:-1] / np.maximum(1e-12, p[:-1] + r[:-1])
    cut = float(tau[f.argmax()])
    torch.save(
        {"weights": weights, "threshold": cut, "epoch": chosen}, out / "graphsage.pt"
    )
    pd.DataFrame(history, columns=["epoch", "loss", "validation_AP", "lr"]).to_csv(
        out / "history.csv", index=False
    )
    scores = score(b, N)
    actual = y[b:]
    tn, fp, fn, tp = confusion_matrix(actual, scores >= cut, labels=[0, 1]).ravel()
    metrics = {
        "epoch": chosen,
        "threshold": cut,
        "validation_AP": best,
        "validation_F1": f.max(),
        "accuracy": (tp + tn) / len(scores),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "F1": 2 * tp / (2 * tp + fp + fn),
        "ROC_AUC": roc_auc_score(actual, scores),
        "AP": average_precision_score(actual, scores),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }
    result = pd.DataFrame([metrics])
    print(result.to_string(index=False))
    result.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(
        {
            "TransactionID": ids[b:],
            "isFraud": actual,
            "score": scores,
            "alert": scores >= cut,
        }
    ).to_csv(out / "predictions.csv", index=False)
    memory()


if __name__ == "__main__":
    main("--export-graph" in sys.argv)
