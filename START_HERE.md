# FraudShield V3 • Windows local demo

Clone this repository or extract the GitHub source ZIP into a folder such as `D:\FraudShieldV3`. Keep your existing project and database separate. This package is based on Vishnurudroji/E-commerce_transaction_fraud_detection at revision 847a750. It does not include unpublished changes from your computer.

1. Install 64-bit Python 3.12 with the Windows Python launcher if needed.
2. Double-click START_V3.bat. Internet is required for the first installation. Leave the terminal open. It creates an isolated environment and a separate local demo database.
3. Open http://127.0.0.1:5000/login and use the local demo credentials printed in the terminal. Keep the site on localhost.
4. Open **IEEE-CIS comparison** from the admin sidebar. You can also reach it from Training Dataset. Run training once to generate local metrics and enable replay. The data file already lives at data/IEEE_clean.zip. Do not upload it through the original dataset page.
5. Compare all three scores on one transaction. The default is deliberately the first known fraud. Enter any other ID from ieee_results/scores.csv for a different example. These scores are saved predictions on the held-out period, not predictions on new customer input.
6. To repeat the experiment, open Admin → Training Dataset and click **Train all three and save reports** once. The comparison page refreshes automatically. After successful training, the app verifies and saves three reports in View Results without changing the active model. A completed run replaces the benchmark files. Copy ieee_results first to keep old results. Do not run a second server or command-line training at the same time. Stop the server with Ctrl+C after training finishes.

## Research question

Do graph embeddings improve fraud detection compared with the same tabular classifier? The key comparison is Hybrid versus Tabular on the same test rows, using the same model family, time boundaries, features and tuning budget. Only the hybrid receives the 32 extra dimensions.

Reference: Sarwosri et al., E-Commerce Transaction Fraud Detection Using GNN-Based Feature Embedding and Machine Learning Methods, IEEE Access, 2026, DOI 10.1109/ACCESS.2026.3699163. This project follows the three scenarios and the idea of combining learned relational embeddings with transaction attributes. The paper uses another dataset and compares ANN, Random Forest and Gradient Boosting. Its hybrid Random Forest F1 of 60.91% is not a directly comparable benchmark. The original app still offers its previous model choices. The separate IEEE experiment uses LightGBM as the gradient boosting implementation and weighted loss instead of synthetic graph nodes.

## Experimental design

- The 590,540 labelled IEEE-CIS transactions come from the cleaned subset of the public Kaggle copy at https://www.kaggle.com/datasets/lnasiri007/ieeecis-fraud-detection. Check the applicable dataset terms before further redistribution. The cleaned ZIP is tracked. Generated weights, predictions and logs stay local.
- Earliest 103,343 rows train the residual GraphSAGE encoder. The following 310,035 train both LightGBM heads. Validation and test have 88,581 rows each. The GNN-only row evaluates the encoder's own classifier, which has less labelled training data than the tree models.
- Earlier unlabelled purchases can become neighbours during validation and testing. No same-second or future edges are allowed. Aggregate means freeze at validation. Rolling counts and independently supplied causal ratios update with previous events. The anonymized data is assumed available when scoring.
- Card, email and device codes are imperfect proxies. Missing keys and generic devices are excluded from the graph. Unseen categorical codes map to the LightGBM missing branch.
- Validation selects boosting rounds by average precision (AP) and thresholds by fraud F1. The secondary policy requires 75% validation precision. AP and ROC-AUC are threshold independent. Continuous scores are uncalibrated. Repeated development on the same test window warrants confirmation on a new period.
- Reproduction from the activated V3 environment uses python train_ieee.py and python -m pytest -q. The standalone model files require preprocessing and transaction history. The new route leaves the existing model registry and live prediction endpoint unchanged. The Windows launcher is for a single local development server only.

## Reference run on the bundled ZIP

The history features include 10-minute and seven-day counts, prior amount changes, email and device changes, and differences in count fields. Two grouping rules use card and address, with and without estimated start day. A first purchase never inherits another group's last timestamp. Both tree models use up to 1,000 rounds with early stopping.

| Model | Validation F1 | Test precision | Test recall | Test F1 | Test ROC-AUC | Test AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabular | 65.05% | 62.57% | 46.19% | 53.14% | 89.28% | 51.67% |
| GraphSAGE | 41.39% | 46.87% | 35.74% | 40.56% | 83.57% | 38.59% |
| Hybrid | 63.74% | 60.72% | 48.39% | 53.86% | 88.80% | 51.23% |

Validation selected Tabular. Hybrid detected 68 more frauds on the test period and raised 113 more false alarms. Rerun the experiment locally to regenerate the reports. These are measured research results on one historical period. The project does not install trained weights or update the deployed classifier.

## Quick start without training

After starting the app, choose **Pretrained GraphSAGE** in the administrator sidebar. Enter 3488959 or 3489068. This runs the network on demand using saved transaction features and the average of earlier neighbour features. The model never receives the actual fraud label. No upload, preprocessing or training is needed. This page is independent of the live prediction registry and the three-model comparison.

For a terminal check in the V3 Python environment, use `python sage_inference.py 3489068`. To recompute the entire test evaluation use `python sage_inference.py --evaluate`.

The checkpoint in pretrained/ was trained on all 413,378 training rows with seed 42. Validation selected epoch 6 by average precision, then selected the fraud F1 threshold. The CPU cache contains all 88,581 held-out feature vectors, neighbour means and separate evaluation labels. The network uses one mean GraphSAGE layer, so this cache is sufficient for inference within that graph. Arbitrary new payments require the matching feature pipeline and past graph context.

Optional reproduction only: `python train_graphsage_8gb.py` trains into sage8_results/. Running with `--export-graph` instead rebuilds the cache there. Keep matching weights and cache versions together. Never replace the bundled model with an untrusted checkpoint.

## Import an existing IEEE run without training again

Use the same Flask environment and database you normally use for your experiment history. START_V3.bat creates its own local demo database. Stop and restart your usual server after updating so Flask creates the import ledger.

1. Keep the original data/IEEE_clean.zip and the matching ieee_results/metrics.csv and ieee_results/scores.csv in the project root. Optional *_frontier.csv files must come from the same run.
2. Sign in as an administrator. Under View Results or IEEE-CIS comparison, click **Import Trained Experiments** once. Do not run training at the same time.
3. The application checks IDs and labels against the chronological test split, recomputes metrics and curves from scores, and stores three balanced experiment reports. The optional precision-target policy stays in each report. Validation metrics are supplied by the export. Older CSV files lack exact custom settings, so their protocol defaults are labelled. Updated training exports include run configuration.
4. Repeating an import of identical files reopens the saved records. IDs are allocated by your database. A mismatch cancels the whole batch. Report imports leave your active model unchanged. New IEEE purchases also require matching trained weights. No model weights or CSV files are uploaded to GitHub during import.

## Check an imported experiment as a user

Open **Test / Predict Data → Compare a test transaction**. Select the group containing your experiment IDs, enter a TransactionID from that run's scores.csv (for example 3488959), and click **Compare saved scores**. Each decision uses the original balanced threshold. Use Score a new transaction above it for new purchases.

The server archives verified exports under instance/ieee_scores at import. For older imports, look up an ID before retraining so the server can archive the matching files. If the original CSVs have already been overwritten, restore the matching pair from a backup. The app checks the fingerprint and refuses to substitute another run.

## Score an unknown purchase with all three IEEE models

Use the same environment and database as the import. The server needs data/IEEE_clean.zip plus the matching encoder.pt, Tabular.txt, Hybrid.txt, metrics.csv and scores.csv under ieee_results. Keep model files from a trusted local run. If weights are missing, restore that run or use Admin → Training Dataset → Train all three and save reports once. The models for fresh scoring correspond to the current files. Archived scores are only for historical lookup.

Open User → Test / Predict Data → Score a new transaction. Try amount 150, product W, seconds 60, card1 15066, addr1 299 and P_emaildomain gmail.com. Use dataset codes only. Click Score new purchase once. All three decisions appear in your personal prediction history.

Each example is independent. The server rebuilds features and the sparse graph over the chronological reference data, then scores a new node and checks 32 reference predictions against the export. This takes time and memory on a laptop. The history does not grow with submissions. Unknown categories map to missing, omitted C counts use training medians, and unavailable D/V inputs use the trainer's missing flags. Examples with limited inputs may be far outside the benchmark distribution. Scores are uncalibrated and for demonstration only.
