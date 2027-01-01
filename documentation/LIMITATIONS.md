# Known Limitations and Honest Scope

FraudShield is an evaluation-grade application. The following limitations are deliberate and are stated in the UI wherever they matter.

## 1. Projects 1–5 are not present

The supplied workspace contained no unified six-project application and no copies of Projects 1–5. This delivery therefore builds **Project 6 only** inside a new unified-style shell. The public project hub reserves the other five slots as external modules. No missing project was recreated, imported, or claimed as preserved.

## 2. The demo dataset is synthetic

`app/demo_data.py` generates deterministic synthetic e-commerce transactions. It is **not** the Kaggle / IEEE-CIS dataset and is not research evidence. Metrics measured on it demonstrate that the pipeline, leakage controls, thresholding, and reporting work; they do **not** estimate real-world fraud performance.

The UI labels the dataset as synthetic on the dataset page, upload page, results, and methodology page.

## 3. Small sample size

The seeded sample is 900 rows, split into train/validation/test. The test partition is 135 rows with roughly 20 fraud cases. Confidence intervals around precision, recall and F1 are therefore wide. A single misclassification moves F1 by several points.

## 4. SQLite and background threads

SQLite plus in-process background threads are appropriate for a single-node evaluation. They are not a production job queue: a process restart can interrupt an in-flight run, and concurrent writes are serialised. A production deployment should use PostgreSQL and a real worker queue (for example Celery or RQ) with idempotent job records.

## 5. Graph edges are associative, not proof

Graph edges come from shared entity values (device, IP, address, customer) and optional nearest-neighbour similarity in PCA space. A shared device or address is **evidence to investigate**, not evidence of fraud. The graph explorer exposes the actual stored relationships and labels each edge type.

## 6. Explanation methods differ by model

- Tree models use SHAP `TreeExplainer` and report real Shapley contributions.
- The ANN uses **occlusion sensitivity** — a local perturbation ranking — and is explicitly labelled as not SHAP.
- Graph models expose the real k-hop neighbourhood and per-neighbour contribution to the score; this is graph evidence, not SHAP.

No explanation should be read as a causal claim.

## 7. User-level accuracy is not computed

Stored analyst predictions have no verified ground-truth outcome. FraudShield therefore shows personal activity (counts, trends, latency, risk mix) but does **not** invent a personal accuracy figure. Model-level held-out test metrics are shown separately and labelled as such.

## 8. Threshold policy is a trade-off, not an optimum

The threshold is chosen on validation predictions with a configured precision floor and objective (default F1). This is a policy choice. Different operational costs of false positives and false negatives would justify a different threshold.

## 9. GraphSAGE is a compact custom implementation

The GraphSAGE layer is implemented directly in PyTorch (mean aggregator, linear transform, ReLU, dropout, supervised transaction head). It is not PyTorch Geometric and is not a reproduction of a specific paper. This keeps the project runnable on a plain CPU environment.

## 10. Inference graph corpus is sampled

`bind_inference_graph` samples up to 2,500 reference rows to build the inference-time graph. Graph explorer evidence is therefore a neighbourhood within that reference corpus, not the entire historical population.

## 11. Single-node security posture

The app enforces server-side RBAC, CSRF, upload validation, ownership checks, security headers and audit logging. It does not include SSO, MFA, rate limiting, encrypted-at-rest storage, or external secret management. The development secret and demo accounts must never be enabled in a real deployment; the production configuration refuses to boot with either.

## 12. No live fraud feed

Predictions are made from submitted transactions and stored locally. There is no connection to a payment processor, chargeback feed, or case-management system, so no outcome is ever fed back automatically.
