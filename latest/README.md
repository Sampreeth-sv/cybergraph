# CyberGraph: Hybrid Network Intrusion Detection with a Temporal Bipartite Graph

CyberGraph is a research prototype of a network intrusion detection system (NIDS). It turns packets into
NetFlow-style records, scores each flow with XGBoost and an autoencoder, fuses the two scores, and then adds
graph context from a Dynamic Bipartite Temporal GNN and a rule-based route layer called BARI. Results are
shown on a Flask dashboard with explanations (SHAP), MITRE ATT&CK technique labels and tiered alerts.

> Status: research prototype. Blocking is a dry run unless an administrator explicitly enables real firewall
> rules. See [Limitations](#limitations) before relying on any number below.

## Architecture

```
packets (Scapy) -> FlowExtractor -> 47 features -> FeatureSchemaValidator
                                                       |
                         +-----------------------------+---------------------------+
                         v                                                         v
                  XGBoost (P attack)                                 Autoencoder (reconstruction error)
                         +--------------------- Logistic-regression fusion ---------+
                                                       |  fusion_score
                                                       v
        OnlineGraphStream: HOST -> SERVICE graph of the last 500 flows
        Dynamic Bipartite Temporal GNN (bipartite convolution + GRU memory + edge classifier)
                                                       |  gnn_edge_risk
              combined_risk = max(fusion, gnn_edge_risk) only if base evidence exists, else fusion
                                                       |
        BARI (route novelty, deviation, progression, acceleration, persistence)
        Correlation engine (kill-chain stage) -> MITRE ATT&CK mapper -> SHAP explanation
                                                       |
                         Alert tiers -> incident database -> dry-run firewall -> dashboard
```

Alert tiers (`config/risk_thresholds.py`): below 0.35 is Level 1 (normal), 0.35 to 0.75 is Level 2
(suspicious), 0.75 or above is Level 3 (high risk).

### Components

| Component | Implementation |
| --- | --- |
| Supervised detector | `XGBClassifier`, 150 trees, depth 6, learning rate 0.1, trained on unscaled features |
| Anomaly detector | scikit-learn `MLPRegressor` autoencoder (layers 23, 11, 23) trained on benign flows only |
| Fusion | Logistic regression on `[xgb_prob, ae_score]`, balanced class weights |
| Graph model | `DynamicBipartiteTemporalGNN`: `HeteroBipartiteConv`, GRU node memory (size 32), `EdgeRiskClassifier` |
| BARI | Six sub-scores with fixed weights 0.20, 0.15, 0.20, 0.15, 0.10, 0.20 (rules and statistics, no neural network) |
| Attack type | Heuristic rules in `app.py` (`_classify_attack_type`); the models themselves are binary |
| MITRE mapping | T1046, T1110, T1498 from `datasets/mitre_attack_mapping.json`; T1059 is disabled because flows cannot show commands |

## Dataset

NF-UNSW-NB15-v3 (NetFlow version of UNSW-NB15), 2.36 million flows, benign plus nine attack families.

- Training and testing use a sample of 377,279 flows: every attack flow is kept and benign flows are
  down-sampled. TODO: add `scripts/make_sample.py` (seed 42) so this sample can be recreated.
- Data are sorted by flow start time. The first 75% (282,959 flows) train the models and the last 25%
  (94,320 flows) test them.
- 47 features are used. `MIN_TTL` and `MAX_TTL` were removed because the dataset's TTL values (benign 31 or 32,
  attack 254) do not match real traffic (64 or 128).

Download the full file with `python scripts/download_dataset.py`.

## Setup and run order

```bash
cd latest
pip install -r requirements.txt

python scripts/download_dataset.py         # places NF-UNSW-NB15-v3.csv in latest/
python train_xgboost_ae.py                 # XGBoost, autoencoder, scaler, fusion -> models/
python build_temporal_pipeline.py          # 8 temporal graph snapshots -> models/temporal_graph_dataset.pt
python train_temporal_gnn.py               # GNN weights and scalers -> models/, report -> outputs/
python run_offline_experiments.py          # five-configuration comparison -> outputs/experiment_results.json
python evaluate_bari_early_detection.py    # BARI ablation
python -m pytest tests/ -v

python app.py                              # dashboard; the console banner prints the URLs and the admin-token file
```

Do not run `train_models.py`, `train_gnn.py` or `train_fusion.py` from the old pipeline: they write files with the
same names as the current ones (`scaler.pkl`, `fusion_model.pkl`) and break the live scorer.

### Configuration (environment variables)

| Variable | Purpose |
| --- | --- |
| `CYBERGRAPH_ADMIN_TOKEN` | Administrator token (at least 32 characters); otherwise a token file is created |
| `CYBERGRAPH_CAPTURE_ENABLED` | Set to `0` to disable live capture and use offline replay |
| `CYBERGRAPH_CAPTURE_IFACE` | Network interface to capture on |
| `CYBERGRAPH_ACCESS_DB`, `CYBERGRAPH_INCIDENT_DB` | Paths of the SQLite databases |
| `CYBERGRAPH_COOKIE_SECURE` | Set to `0` for plain-HTTP testing |

Live capture needs administrator rights (Npcap on Windows).

## Results

Fill these from your own files after retraining. Do not copy numbers you have not generated.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Source file |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | TODO | TODO | TODO | TODO | TODO | `models/xgboost_ae_artifacts.json` |
| Autoencoder | TODO | TODO | TODO | TODO | n/a | `models/xgboost_ae_artifacts.json` |
| Fusion | TODO | TODO | TODO | TODO | TODO | `models/xgboost_ae_artifacts.json` |
| Temporal GNN (edges, snapshots 6 and 7) | TODO | TODO | TODO | TODO | TODO | `outputs/gnn_training_report.json` |

Ablation (XGBoost, fusion, GNN, GNN plus BARI): see `outputs/experiment_results.json`.

## Limitations

- **High scores reflect the dataset.** NF-UNSW-NB15 was generated in a testbed with very few hosts, and some
  features (packet-length and TTL values) act as shortcuts. Treat the numbers as evidence the pipeline works,
  not as production accuracy. Cross-dataset testing is future work.
- **Possible leakage.** The fusion model and the autoencoder's maximum error use data from the test period, the
  GNN's training snapshots contain XGBoost scores for flows XGBoost trained on, an absolute timestamp is an edge
  feature, and the BARI baseline is learned from all benign flows. A clean train, validation and test split with
  out-of-fold scores is planned.
- **Train/serve differences.** Live features come from Scapy and include corrections (52-byte minimum TCP packet
  length, rate caps, 100 ms duration floor). The GNN trains on windows of about 47,000 flows but scores a live
  window of 500 flows.
- **Attack types are heuristic**, not predicted by a trained multi-class model.
- **Latency.** The capture-latency field is a constant; only scoring time is measured.
- **Response.** Blocking is simulated by default. Real blocking uses Windows `netsh` or Linux `iptables` and needs
  administrator privileges.
- **Platform.** IPv4 only; interface selection is Windows-focused.

## Repository layout (`latest/`)

```
app.py                        Flask dashboard, API and detection loop
flow_extractor.py             packets to 47 NetFlow-style features
live_capture.py               Scapy capture and flush threads
train_xgboost_ae.py           features, split, XGBoost, autoencoder, fusion
build_temporal_pipeline.py    graph snapshots
train_temporal_gnn.py         GNN training and test
run_offline_experiments.py    model comparison
modules/                      traffic engine, schema validator, graph builder, GNN, BARI, correlation,
                              attack journey, MITRE mapper, explainability, alerts, firewall executor, auth
config/  database/  datasets/  settings, incident store, MITRE and threat data
tests/                        pytest suite
legacy/                       generation 1 (Random Forest, Keras autoencoder, static GAT); not used by the app
```

## License

MIT. See `LICENSE`.
