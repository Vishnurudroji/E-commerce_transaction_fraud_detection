"""Score the bundled temporal test graph without reading the training archive."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

BUNDLE = Path(__file__).resolve().parent / "pretrained"


class Encoder(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.sage = nn.Linear(p, 96)
        self.skip = nn.Linear(p, 96, bias=False)
        self.body = nn.Sequential(
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(96, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, features, neighbours):
        h = self.sage(neighbours) + self.skip(features)
        z = self.body(h)
        return z, self.head(z).flatten()


@lru_cache(maxsize=1)
def load_model():
    checkpoint = torch.load(
        BUNDLE / "graphsage.pt", map_location="cpu", weights_only=True
    )
    model = Encoder(150)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    with np.load(BUNDLE / "test_graph.npz", allow_pickle=False) as data:
        ids, labels = data["ids"], data["labels"]
        features = torch.from_numpy(data["features"])
        neighbours = torch.from_numpy(data["neighbours"])
    if (
        features.shape != neighbours.shape
        or features.shape != (len(ids), 150)
        or len(labels) != len(ids)
    ):
        raise ValueError("Unexpected graph dimensions")
    lookup = {int(tx): i for i, tx in enumerate(ids)}
    return model, float(checkpoint["threshold"]), lookup, labels, features, neighbours


@torch.inference_mode()
def predict(transaction_id):
    model, cut, lookup, labels, x, h = load_model()
    i = lookup.get(transaction_id)
    if i is None:
        return None
    score = model(x[i : i + 1], h[i : i + 1])[1].sigmoid().item()
    return {
        "transaction_id": transaction_id,
        "score": score,
        "threshold": cut,
        "flag": score >= cut,
        "actual": int(labels[i]),
    }


@torch.inference_mode()
def evaluate():
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

    model, cut, _lookup, labels, x, h = load_model()
    scores = torch.cat(
        [
            model(x[i : i + 2048], h[i : i + 2048])[1].sigmoid()
            for i in range(0, len(x), 2048)
        ]
    ).numpy()
    tn, fp, fn, tp = confusion_matrix(labels, scores >= cut, labels=[0, 1]).ravel()
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float((tn + tp) / len(x)),
        "precision": float(tp / (tp + fp)),
        "recall": float(tp / (tp + fn)),
        "F1": float(2 * tp / (2 * tp + fp + fn)),
        "ROC_AUC": float(roc_auc_score(labels, scores)),
        "AP": float(average_precision_score(labels, scores)),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transaction_id", type=int, nargs="?", default=3488959)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = evaluate() if args.evaluate else predict(args.transaction_id)
    if result is None:
        parser.error("Unknown test transaction ID")
    print(json.dumps(result, indent=2))
