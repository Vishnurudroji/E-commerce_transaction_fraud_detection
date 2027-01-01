"""Deterministic transaction-centric heterogeneous graph construction.

Transaction nodes keep their labels. Entity nodes are unlabelled, which is why
all loss and metric masks are transaction-only.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .schema import ENTITY_COLUMNS

ENTITY_TYPE_ORDER = list(ENTITY_COLUMNS)
ENTITY_TYPE_INDEX = {name: i for i, name in enumerate(ENTITY_TYPE_ORDER)}
HASH_DIM = 8
ENTITY_FEATURE_DIM = len(ENTITY_TYPE_ORDER) + HASH_DIM
NODE_COLORS = {
    "transaction": "#C9E4F2",
    "device": "#6FA3BF",
    "payment_method": "#1D5B7E",
    "product_category": "#0F2A43",
    "ip": "#C06C88",
    "shipping_address": "#D2874E",
    "billing_address": "#9B6FB5",
    "customer_age_bin": "#5FA9A4",
    "account_age_bin": "#8891D8",
    "quantity_bin": "#74C69D",
}


def _hash_features(value: str) -> list[float]:
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return [digest[i] / 255.0 for i in range(HASH_DIM)]


@dataclass
class GraphBundle:
    node_features: np.ndarray
    edge_index: np.ndarray
    transaction_nodes: np.ndarray
    labels: np.ndarray
    splits: np.ndarray
    node_meta: list[dict[str, Any]]
    entity_schema: dict[str, Any]
    entity_edges: list[tuple[int, int, str]] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.shape[0])

    def subgraph(self, target_node: int, hops: int = 2, max_nodes: int = 90) -> dict[str, Any]:
        """Return a connected k-hop neighbourhood around a transaction node.

        Prioritises 1-hop entity nodes and direct similar transactions, then
        expands 2-hop neighbours round-robin through the kept 1-hop nodes so
        every returned node has a valid path back to ``target_node``.
        """
        tx_set = set(self.transaction_nodes.tolist())
        adjacency: dict[int, set[int]] = {}
        row, col = self.edge_index
        for src, dst in zip(row.tolist(), col.tolist()):
            if src == dst:
                continue
            adjacency.setdefault(src, set()).add(dst)
            adjacency.setdefault(dst, set()).add(src)

        selected = {target_node}
        frontier: list[int] = [target_node]

        if hops >= 1 and len(selected) < max_nodes:
            hop1_all = adjacency.get(target_node, set()) - selected
            hop1_entities = sorted(n for n in hop1_all if n not in tx_set)
            hop1_txs = sorted(n for n in hop1_all if n in tx_set)
            next_frontier: list[int] = []
            for node in hop1_entities + hop1_txs:
                if len(selected) >= max_nodes:
                    break
                selected.add(node)
                next_frontier.append(node)
            frontier = next_frontier

        for _ in range(1, max(0, hops)):
            if not frontier or len(selected) >= max_nodes:
                break
            # Expand round-robin across frontier nodes (entities first) so every
            # shared entity contributes connected transactions without starving others.
            ordered_frontier = sorted(frontier, key=lambda n: (n in tx_set, n))
            buckets = [sorted(adjacency.get(node, set()) - selected) for node in ordered_frontier]
            next_frontier = []
            idx = 0
            while len(selected) < max_nodes:
                progressed = False
                for bucket in buckets:
                    if idx < len(bucket):
                        cand = bucket[idx]
                        if cand not in selected:
                            selected.add(cand)
                            next_frontier.append(cand)
                            if len(selected) >= max_nodes:
                                break
                        progressed = True
                if not progressed:
                    break
                idx += 1
            frontier = next_frontier

        mapping = {old: i for i, old in enumerate(sorted(selected))}
        nodes = []
        for old in sorted(selected):
            meta = dict(self.node_meta[old])
            meta["id"] = mapping[old]
            meta["original_index"] = old
            nodes.append(meta)

        edges = []
        seen_pairs: set[tuple[int, int]] = set()
        for src, dst in zip(row.tolist(), col.tolist()):
            if src not in mapping or dst not in mapping or src == dst:
                continue
            pair = (min(src, dst), max(src, dst))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            # Orient edges cleanly: target -> neighbour, tx -> entity, or min -> max
            if src == target_node:
                u, v = src, dst
            elif dst == target_node:
                u, v = dst, src
            elif src in tx_set and dst not in tx_set:
                u, v = src, dst
            elif dst in tx_set and src not in tx_set:
                u, v = dst, src
            else:
                u, v = pair

            both_tx = (u in tx_set) and (v in tx_set)
            edges.append(
                {
                    "from": mapping[u],
                    "to": mapping[v],
                    "edge_type": "similarity" if both_tx else "entity",
                    "label": self._edge_short_label(u, v, tx_set),
                    "title": self._edge_label(u, v, tx_set),
                }
            )

        return {
            "nodes": nodes,
            "edges": edges,
            "target_node": mapping[target_node],
            "statistics": {
                "nodes": len(nodes),
                "edges": len(edges),
                "transaction_nodes": sum(1 for n in nodes if n["type"] == "transaction"),
                "entity_nodes": sum(1 for n in nodes if n["type"] != "transaction"),
                "hops": hops,
            },
            "legend": [{"type": k, "color": v} for k, v in NODE_COLORS.items()],
        }

    def _edge_label(self, src: int, dst: int, tx_set: set[int] | None = None) -> str:
        if tx_set is None:
            tx_set = set(self.transaction_nodes.tolist())
        src_tx = src in tx_set
        dst_tx = dst in tx_set
        if src_tx and dst_tx:
            return "similar transaction"
        meta = self.node_meta[dst if src_tx else src]
        return f"shared {meta.get('entity_type', 'entity').replace('_', ' ')}"

    def _edge_short_label(self, src: int, dst: int, tx_set: set[int] | None = None) -> str:
        if tx_set is None:
            tx_set = set(self.transaction_nodes.tolist())
        if (src in tx_set) and (dst in tx_set):
            return "similar"
        meta = self.node_meta[dst if (src in tx_set) else src]
        return str(meta.get("entity_type", "entity")).replace("_", " ")


def _dedupe_edges(edges: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for edge in edges:
        key = (edge["from"], edge["to"])
        if key in seen:
            continue
        seen.add(key)
        out.append(edge)
    return out


def build_graph(
    frame: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray | None = None,
    splits: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> GraphBundle:
    config = config or {}
    seed = int(config.get("seed", 42))
    add_knn = bool(config.get("knn_edges", True))
    k = int(config.get("knn_neighbors", 10))
    pca_dim = int(config.get("neighbor_pca_dim", 16))
    embedding_dim = int(config.get("embedding_dim", 32))
    X = np.asarray(X, dtype=np.float32)
    n_tx = int(X.shape[0])
    if y is None:
        y = np.zeros(n_tx, dtype=int)
    y = np.asarray(y).astype(int)
    if splits is None:
        splits = np.array(["train"] * n_tx, dtype=object)
    splits = np.asarray(splits, dtype=object)
    if len(y) != n_tx or len(splits) != n_tx:
        raise ValueError("Graph labels and splits must align with transaction feature rows.")

    entity_values: dict[str, list[str]] = {}
    entity_offsets: dict[str, int] = {}
    for entity_type in ENTITY_TYPE_ORDER:
        column = f"entity_{entity_type}"
        if column in frame.columns:
            values = frame[column].astype(str).fillna("unknown").tolist()
        else:
            values = ["unknown"] * n_tx
        unique = sorted(set(values))
        entity_values[entity_type] = unique
        entity_offsets[entity_type] = n_tx + sum(len(entity_values[t]) for t in ENTITY_TYPE_ORDER[: ENTITY_TYPE_ORDER.index(entity_type)])

    n_entities = sum(len(v) for v in entity_values.values())
    n_nodes = n_tx + n_entities
    node_dim = max(X.shape[1], ENTITY_FEATURE_DIM)
    node_features = np.zeros((n_nodes, node_dim), dtype=np.float32)
    node_features[:n_tx, : X.shape[1]] = X

    node_meta: list[dict[str, Any]] = []
    for i in range(n_tx):
        tx_id = str(frame["__transaction_id"].iloc[i]) if "__transaction_id" in frame.columns else f"TXN-{i}"
        node_meta.append(
            {
                "label": tx_id,
                "type": "transaction",
                "entity_type": "transaction",
                "split": str(splits[i]),
                "label_value": "Fraud" if int(y[i]) == 1 else "Legitimate",
                "fraud_label": int(y[i]),
                "row_index": i,
            }
        )

    entity_edges: list[tuple[int, int, str]] = []
    for entity_type in ENTITY_TYPE_ORDER:
        values = frame[f"entity_{entity_type}"].astype(str).fillna("unknown").tolist() if f"entity_{entity_type}" in frame.columns else ["unknown"] * n_tx
        value_to_local = {value: i for i, value in enumerate(entity_values[entity_type])}
        offset = entity_offsets[entity_type]
        type_index = ENTITY_TYPE_INDEX[entity_type]
        for local, value in enumerate(entity_values[entity_type]):
            node_index = offset + local
            features = [0.0] * ENTITY_FEATURE_DIM
            features[type_index] = 1.0
            features[len(ENTITY_TYPE_ORDER):] = _hash_features(f"{entity_type}:{value}")
            node_features[node_index, :ENTITY_FEATURE_DIM] = features
            node_meta.append(
                {
                    "label": f"{entity_type}: {value}",
                    "type": entity_type,
                    "entity_type": entity_type,
                    "entity_value": value,
                    "degree_target": None,
                }
            )
        for tx_index, value in enumerate(values):
            entity_node = offset + value_to_local[value]
            entity_edges.append((tx_index, entity_node, entity_type))
            entity_edges.append((entity_node, tx_index, entity_type))

    edges: list[tuple[int, int]] = [(src, dst) for src, dst, _ in entity_edges]

    if add_knn and n_tx >= 8:
        try:
            pca = PCA(n_components=min(pca_dim, X.shape[1], max(2, n_tx - 1)), random_state=seed)
            reduced = pca.fit_transform(X)
            neighbours = min(k + 1, n_tx)
            nn = NearestNeighbors(n_neighbors=neighbours).fit(reduced)
            _, indices = nn.kneighbors(reduced)
            for i in range(n_tx):
                for j in indices[i][1:]:
                    j = int(j)
                    edges.append((i, j))
                    edges.append((j, i))
        except Exception:
            # Similarity edges are optional; entity edges alone stay valid.
            pass

    if edges:
        edge_index = np.unique(np.asarray(edges, dtype=np.int64).T, axis=1)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)

    # degree for explorer labels
    degree: dict[int, int] = {}
    for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        degree[dst] = degree.get(dst, 0) + 1
    for i, meta in enumerate(node_meta):
        meta["degree"] = degree.get(i, 0)

    schema = {
        "entity_types": ENTITY_TYPE_ORDER,
        "entity_values": {k: v[:400] for k, v in entity_values.items()},
        "entity_counts": {k: len(v) for k, v in entity_values.items()},
        "transaction_nodes": n_tx,
        "entity_nodes": n_entities,
        "node_feature_dim": node_dim,
        "entity_feature_dim": ENTITY_FEATURE_DIM,
        "edge_count": int(edge_index.shape[1]),
        "knn": {"enabled": add_knn, "k": k, "pca_dim": pca_dim},
        "embedding_dim": embedding_dim,
        "evaluation": "transductive_graph_training_with_inductive_entity_inference",
        "seed": seed,
    }
    return GraphBundle(
        node_features=node_features,
        edge_index=edge_index,
        transaction_nodes=np.arange(n_tx, dtype=np.int64),
        labels=y,
        splits=splits,
        node_meta=node_meta,
        entity_schema=schema,
        entity_edges=entity_edges,
    )


def build_inference_graph(
    processed_reference: pd.DataFrame,
    pipeline,
    target_frame: pd.DataFrame,
    config: dict[str, Any] | None = None,
    max_reference_rows: int = 2500,
) -> tuple[GraphBundle, int]:
    """Build a graph that includes the reference corpus plus one new transaction.

    The new row receives a new node. Entity mappings are rebuilt deterministically,
    so unseen entity values are added instead of being silently collapsed.
    """
    config = dict(config or {})
    if len(processed_reference) > max_reference_rows:
        processed_reference = processed_reference.sample(max_reference_rows, random_state=int(config.get("seed", 42)))
    combined = pd.concat([processed_reference, target_frame], ignore_index=True)
    X = pipeline.transform(combined)
    y = combined["__target"].astype(int).to_numpy() if "__target" in combined.columns else np.zeros(len(combined), dtype=int)
    splits = combined["__split"].astype(str).to_numpy() if "__split" in combined.columns else np.array(["reference"] * len(combined), dtype=object)
    splits[-1] = "inference"
    bundle = build_graph(combined, X, y, splits, config)
    return bundle, len(combined) - 1
