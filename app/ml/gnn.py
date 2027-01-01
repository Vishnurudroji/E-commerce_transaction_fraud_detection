"""Two-layer mean-aggregation GraphSAGE implemented in pure PyTorch.

This is the documented pure-PyTorch alternative to PyTorch Geometric. It keeps
transaction-only masks explicit: the graph has entity nodes, but labels exist
only for transaction nodes.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .evaluation import optimize_threshold

try:  # pragma: no cover - exercised by runtime environment
    import torch
    from torch import nn
except Exception as exc:  # pragma: no cover
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


if torch is not None:

    class SAGEConv(nn.Module):
        """Mean-aggregation GraphSAGE convolution (Hamilton et al.)."""

        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.linear_self = nn.Linear(in_dim, out_dim, bias=False)
            self.linear_neigh = nn.Linear(in_dim, out_dim, bias=False)
            self.bias = nn.Parameter(torch.zeros(out_dim))

        def forward(self, x, edge_index):
            if edge_index.numel() == 0:
                aggregated = torch.zeros_like(x)
            else:
                row, col = edge_index
                aggregated = torch.zeros_like(x).index_add_(0, col, x[row])
                degree = torch.zeros(x.size(0), device=x.device).index_add_(
                    0, col, torch.ones(row.numel(), device=x.device)
                )
                aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(1)
            return self.linear_self(x) + self.linear_neigh(aggregated) + self.bias


    class GraphSAGEModel(nn.Module):
        def __init__(
            self,
            in_dim: int,
            hidden_dim: int = 64,
            embedding_dim: int = 32,
            dropout: float = 0.2,
            with_head: bool = True,
        ) -> None:
            super().__init__()
            self.conv1 = SAGEConv(in_dim, hidden_dim)
            self.bn1 = nn.BatchNorm1d(hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, embedding_dim)
            self.bn2 = nn.BatchNorm1d(embedding_dim)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(embedding_dim, 1) if with_head else None
            self.embedding_dim = embedding_dim
            self.hidden_dim = hidden_dim

        def embed(self, x, edge_index):
            h = self.conv1(x, edge_index)
            h = self.bn1(h)
            h = torch.relu(h)
            h = self.dropout(h)
            h = self.conv2(h, edge_index)
            h = self.bn2(h)
            h = torch.relu(h)
            return self.dropout(h)

        def forward(self, x, edge_index):
            embeddings = self.embed(x, edge_index)
            logits = self.head(embeddings).squeeze(-1) if self.head is not None else None
            return logits, embeddings


@dataclass
class GNNTrainResult:
    model: Any
    history: list[dict[str, Any]]
    probabilities: np.ndarray
    embeddings: np.ndarray
    threshold: dict[str, Any]
    train_seconds: float
    config: dict[str, Any]
    logs: list[str]


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device():
    return torch.device("cuda" if torch and torch.cuda.is_available() else "cpu")


def _txn_masks(bundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    txn = bundle.transaction_nodes
    splits = bundle.splits
    return txn[splits == "train"], txn[splits == "validation"], txn[splits == "test"]


def train_gnn(bundle, config: dict[str, Any], with_head: bool = True) -> GNNTrainResult:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for GraphSAGE. Install torch (CPU build is sufficient)."
        ) from _TORCH_IMPORT_ERROR
    config = dict(config or {})
    seed = int(config.get("random_seed", 42))
    hidden = int(config.get("hidden_dim", 64))
    embedding_dim = int(config.get("embedding_dim", 32))
    dropout = float(config.get("dropout", 0.2))
    lr = float(config.get("learning_rate", 0.005))
    epochs = int(config.get("epochs", 80))
    patience = int(config.get("patience", 12))
    weight_decay = float(config.get("weight_decay", 1e-4))
    _seed_everything(seed)
    device = _device()

    x = torch.tensor(bundle.node_features, dtype=torch.float32, device=device)
    edge_index = torch.tensor(bundle.edge_index, dtype=torch.long, device=device)
    model = GraphSAGEModel(
        in_dim=x.shape[1],
        hidden_dim=hidden,
        embedding_dim=embedding_dim,
        dropout=dropout,
        with_head=with_head,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_nodes, val_nodes, test_nodes = _txn_masks(bundle)
    labels = torch.tensor(bundle.labels, dtype=torch.float32, device=device)
    if len(train_nodes) == 0:
        raise ValueError("The training split contains no transaction nodes.")
    train_labels = labels[torch.tensor(train_nodes, device=device)]
    positives = float((train_labels == 1).sum().item())
    negatives = float((train_labels == 0).sum().item())
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_index = torch.tensor(train_nodes, dtype=torch.long, device=device)
    val_index = torch.tensor(val_nodes, dtype=torch.long, device=device) if len(val_nodes) else None
    eval_index = val_index if val_index is not None and len(val_nodes) else train_index
    eval_labels = labels[eval_index]

    history: list[dict[str, Any]] = []
    best_state = None
    best_score = -math.inf
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(x, edge_index)
        # Transaction-only mask: logits has one row for every graph node, while
        # labels only exist for transaction nodes.
        txn_logits = logits[train_index]
        loss = loss_fn(txn_logits, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits, _ = model(x, edge_index)
            val_probs = torch.sigmoid(eval_logits[eval_index]).detach().cpu().numpy()
        val_true = eval_labels.detach().cpu().numpy().astype(int)
        val_pred = (val_probs >= 0.5).astype(int)
        tp = int(((val_pred == 1) & (val_true == 1)).sum())
        fp = int(((val_pred == 1) & (val_true == 0)).sum())
        fn = int(((val_pred == 0) & (val_true == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        record = {
            "epoch": epoch,
            "train_loss": round(float(loss.item()), 6),
            "validation_f1": round(float(f1), 6),
            "validation_precision": round(float(precision), 6),
            "validation_recall": round(float(recall), 6),
        }
        history.append(record)
        score = f1 if len(val_nodes) else -float(loss.item())
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - started

    model.eval()
    with torch.no_grad():
        logits, embeddings = model(x, edge_index)
        all_probs = torch.sigmoid(logits).detach().cpu().numpy() if logits is not None else None
        all_embeddings = embeddings.detach().cpu().numpy()
    tx_embeddings = all_embeddings[bundle.transaction_nodes]
    tx_probs = all_probs[bundle.transaction_nodes] if all_probs is not None else np.zeros(len(bundle.transaction_nodes))

    if len(val_nodes):
        val_probs = tx_probs[bundle.splits == "validation"]
        threshold_info = optimize_threshold(
            bundle.labels[bundle.splits == "validation"],
            val_probs,
            start=float(config.get("threshold_start", 0.05)),
            stop=float(config.get("threshold_stop", 0.59)),
            step=float(config.get("threshold_step", 0.01)),
            minimum_precision=float(config.get("minimum_precision", 0.20)),
            objective=str(config.get("threshold_objective", "f1")),
        )
    else:
        threshold_info = {
            "threshold": 0.5,
            "constraint_met": False,
            "fallback_policy": "No validation split was available; default 0.5 is used.",
            "frontier": [],
        }
    logs = [
        f"GraphSAGE training on {bundle.num_nodes:,} nodes and {bundle.edge_index.shape[1]:,} directed edges.",
        f"Transaction-only masks: train={len(train_nodes)}, validation={len(val_nodes)}, test={len(test_nodes)}.",
        f"Best epoch {best_epoch} with validation score {best_score:.4f}.",
        f"Threshold selected on validation: {threshold_info['threshold']} (constraint met: {threshold_info['constraint_met']}).",
    ]
    return GNNTrainResult(
        model=model,
        history=history,
        probabilities=tx_probs.astype(float),
        embeddings=tx_embeddings.astype(np.float32),
        threshold=threshold_info,
        train_seconds=train_seconds,
        config={
            "hidden_dim": hidden,
            "embedding_dim": embedding_dim,
            "dropout": dropout,
            "learning_rate": lr,
            "epochs": epochs,
            "patience": patience,
            "weight_decay": weight_decay,
            "with_head": with_head,
            "device": str(device),
            "best_epoch": best_epoch,
        },
        logs=logs,
    )


def save_gnn_state(model, path: str | Path, config: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_gnn_model(path: str | Path, in_dim: int, with_head: bool):
    if torch is None:
        raise RuntimeError("PyTorch is not available.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = GraphSAGEModel(
        in_dim=in_dim,
        hidden_dim=int(config.get("hidden_dim", 64)),
        embedding_dim=int(config.get("embedding_dim", 32)),
        dropout=float(config.get("dropout", 0.2)),
        with_head=with_head,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config


def predict_bundle(model, bundle, with_head: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if torch is None:
        raise RuntimeError("PyTorch is not available.")
    device = _device()
    x = torch.tensor(bundle.node_features, dtype=torch.float32, device=device)
    edge_index = torch.tensor(bundle.edge_index, dtype=torch.long, device=device)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(x, edge_index)
        probs = torch.sigmoid(logits).detach().cpu().numpy() if logits is not None else np.zeros(bundle.num_nodes)
        emb = embeddings.detach().cpu().numpy()
    return probs[bundle.transaction_nodes], emb[bundle.transaction_nodes]
