# CyberGraph — Viva Questions and Answers (Simple English)

All numbers in this file come from the project's own code and saved results.

**How to read this file:**
- ⚠ **HONEST ANSWER** means this is a weak point of the project. Examiners often find these, so say them yourself first. It makes you look honest and confident.
- Short answers are best. Say the first two lines, then stop and let them ask more.

---

## 0. Learn these 8 facts first

1. **Dataset:** NF-UNSW-NB15-v3. It has 377,279 network flows and 55 columns. We use 47 columns as features. About 66% of flows are normal and 34% are attacks.
2. **Data split:** by time, not random. The first 75% of time is for training (282,959 flows). The last 25% is for testing (94,320 flows).
3. **Models:** XGBoost (learns from labels) + Autoencoder (learns what normal looks like) + a Fusion layer (mixes both). On top of that: a Graph Neural Network (GNN) and a route score called BARI.
4. **XGBoost result on test data:** accuracy 99.99%, F1 0.9999. It made only 5 false alarms and missed only 1 attack.
5. **The autoencoder is from scikit-learn (`MLPRegressor`), not PyTorch.** The README says PyTorch, but the code does not. PyTorch is used only for the GNN.
6. **Risk levels:** below 0.35 = Normal, 0.35 to 0.75 = Suspicious, 0.75 and above = Critical. (The README says 0.70 in some places. The code uses 0.75.)
7. **The firewall only simulates blocking (dry-run) by default.** A real block needs an admin to approve.
8. **The 99.99% score does NOT prove it works on real networks.** The project's own investigation found why (see Section 6).

---

## 1. Project overview

**Q1. What is CyberGraph? (one minute answer)**
It is a system that watches network traffic and finds attacks in real time. It shows the results on a web dashboard. It can read live Wi-Fi packets, or replay a saved dataset. For each flow it gives a risk score, explains why, and can suggest a firewall rule to block the attacker. An admin must approve the block.

**Q2. What problem does it solve?**
Old tools like Snort only catch attacks they already know. CyberGraph uses machine learning to catch known attack types, and an autoencoder to notice behaviour that looks unusual. It also uses a graph, so it can see attacks that involve many machines at once. And it explains every alert.

**Q3. What is new in your project?**
It combines several ideas in one system: flow-level ML, a graph over time, a route-tracking score (BARI), and a safe approval system for devices. ⚠ Say "new combination", not "new algorithm". Every single part is an existing technique.

**Q4. Explain the architecture in simple steps.**
1. Traffic comes in (live packets or dataset).
2. The Flow Extractor turns packets into flows with 47 numbers each.
3. A graph is built: source machines on the left, services (port + protocol) on the right.
4. XGBoost, the autoencoder and the GNN each give a score.
5. The Fusion layer and rules turn them into one risk level.
6. SHAP explains the alert, and MITRE ATT&CK names the attack technique.
7. The Response engine suggests a firewall block.
8. The dashboard shows everything live.

**Q5. Why does the dashboard update live?**
Security staff must see attacks the moment they happen. The server pushes updates to the browser using Server-Sent Events (SSE), so the browser does not keep asking. If the stream breaks, the page falls back to asking every second.

---

## 2. Dataset and data cleaning

**Q6. Which dataset did you use and why?**
NF-UNSW-NB15-v3. It is a public, labelled dataset made from the UNSW-NB15 network captures, saved in NetFlow format. It has 9 attack types, and its format is close to what our live extractor can produce.

**Q7. Describe the dataset.**
- 377,279 flows and 55 columns.
- Normal flows: 249,586 (66.2%). Attack flows: 127,693 (33.8%).
- Attack types: Exploits 42,748; Fuzzers 33,816; Generic 19,651; Reconnaissance 17,074; DoS 5,980; Backdoor 4,659; Shellcode 2,381; Analysis 1,226; Worms 158.

**Q8. How did you clean the data? (be exact)**
The steps in `training/train_xgboost_ae.py` are:
- Made a simple label: 0 if the flow is "Benign", 1 for any attack.
- Forced every feature column to be a number. Bad values became NaN (missing).
- Replaced infinity values with NaN.
- Filled all NaN with 0.
- Converted to `float32` to save memory.
- Sorted the rows by time (`FLOW_START_MILLISECONDS`).
- Fitted the `StandardScaler` only on the training part, then used it on the test part. This avoids "leakage" (the model seeing test information).
- XGBoost uses the raw values (trees do not need scaling). The autoencoder uses the scaled values.

**Q9. Did you remove duplicates and outliers?**
⚠ **HONEST ANSWER:** No. I did not remove duplicates and I did not clip outliers. Missing and infinite values were filled with 0. XGBoost handles outliers well, and the autoencoder gets scaled data. A stricter cleaning step is future work.

**Q10. How did you pick the 47 features?**
I used the flow columns that a live packet tool can also calculate: ports, protocol, bytes, packets, TCP flags, durations, packet sizes, retransmissions, timing gaps, and some DNS/ICMP/FTP fields. I left out IP addresses and timestamps so the model cannot just memorise machines. I also removed two TTL columns (next question).

**Q11. Why did you remove MIN_TTL and MAX_TTL?**
In this dataset, normal traffic has TTL 31 or 32, and attacks have TTL 254. This happened because of how the dataset was created. It is not real attack behaviour. XGBoost relied 88.4% on these two columns. On real Wi-Fi (TTL 64 or 128), almost everything (about 99.7%) looked like an attack. So I removed them.

**Q12. The data is not balanced. What did you do?**
It is only a little unbalanced (34% attacks). XGBoost was trained normally. The Fusion layer uses `class_weight="balanced"`. The GNN uses `pos_weight` in its loss function.

**Q13. Why not a random train/test split?**
Network traffic follows time. A random split puts very similar flows in both train and test, so the score looks better than it is. A time-based split trains on the past and tests on the future, just like real use.

**Q14. How do live packets become the same 47 features?**
`flow_extractor.py` uses Scapy to group packets into two-way flows. A flow is finished when there are no new packets for 10 seconds, or after 60 seconds in total. It keeps at most 50,000 active flows, and removes the oldest ones, so memory does not grow forever.

**Q15. Is the live data the same as the dataset?**
⚠ **HONEST ANSWER:** Not exactly. The dataset was made by a tool called nProbe, which reads application data. Our live tool uses Scapy and guesses the protocol from the port. This difference is called "train/serve skew". The file `docs/feature_semantics_audit.md` rates each feature as A (same), B (depends on timing) or C (fragile).

---

## 3. Model training

**Q16. Explain the training steps.**
1. Load, clean and sort the data by time.
2. First 75% = train, last 25% = test.
3. Train XGBoost on the raw features.
4. Train the autoencoder only on normal training flows.
5. Train the Fusion layer on the XGBoost score and the autoencoder error.
6. Train the Temporal GNN on 8 graph snapshots.
7. Save the models together with a SHA-256 manifest (a fingerprint file).

**Q17. What settings did XGBoost use?**
150 trees, maximum depth 6, learning rate 0.1, subsample 0.8, colsample 0.8, seed 42. These are normal good defaults. ⚠ I did not run a hyper-parameter search.

**Q18. Why XGBoost?**
It is one of the best models for table-style data. It is fast (about a millisecond per flow). It does not need scaling. And SHAP can explain its decisions exactly.

**Q19. Explain the autoencoder in simple words.**
An autoencoder learns to copy its input through a small "bottleneck". I trained it only on normal traffic, so it gets good at copying normal flows. An attack looks different, so the copy is bad, and the error is high. High error means "this looks strange".
- Type: scikit-learn `MLPRegressor`. Layers: 47 → 23 → 11 → 23 → 47. ReLU, Adam, early stopping, 15 iterations.
- Alert threshold = the 99th percentile of the error on normal validation flows = **0.07498**.

**Q20. How good is the autoencoder?**
⚠ **HONEST ANSWER:** It is not strong. On test data: accuracy 75.5%, precision 97.7%, but recall only **47.9%**, and F1 0.643. So it rarely raises a false alarm, but it misses more than half the attacks. In the Fusion layer its weight is also small and negative (−0.33, while XGBoost is +14.76). On this dataset it adds almost nothing. Its purpose is to help with new, unseen behaviour, but I could not prove that.

**Q21. What does the Fusion layer do?**
It is a logistic regression with two inputs: the XGBoost probability and the autoencoder error (scaled between 0 and 1). It outputs one combined probability. It was trained on the first 70% of the test period and checked on the last 30%. Result: only 1 false alarm and 0 missed attacks.
⚠ Be aware: this means the meta-model used the later period for fitting, so these fusion numbers are a little optimistic.

**Q22. Explain the Temporal GNN in simple words.**
A GNN is a neural network that works on graphs. Ours has three parts:
1. A **bipartite convolution**: hosts and services send messages to each other.
2. A **GRU** (a memory unit): each node remembers what it did in earlier time snapshots.
3. An **edge classifier**: gives an attack probability for each host → service connection.

Settings: hidden size 32, Adam optimizer (learning rate 0.003), weighted BCE loss, 50 epochs.

**Q23. What is the graph and why is it bipartite?**
Left side = source hosts. Right side = services (port/protocol). Each flow is a line between them. Bipartite means lines only go from one side to the other. This makes patterns easy to see: many hosts hitting one service looks like DDoS; one host touching many services looks like a port scan.

**Q24. How did you split the graph data?**
There are 8 snapshots in time order (G0 to G7). Train on G0–G5 (282,959 flows). Test on G6–G7 (94,320 flows).
⚠ I do not have the GNN's final test numbers saved in the repo. Before the viva, run `python -m training.train_temporal_gnn` and read `outputs/gnn_training_report.json`, so you can quote them. (Check the script options first so you do not overwrite your production models by mistake.)

**Q25. What was the older GAT model, and why is it in `legacy/`?**
It was a static Graph Attention Network using host-level features (degrees, bytes, packets, port entropy, etc.).
⚠ **HONEST ANSWER:** The dataset has only **43 different IP addresses**. That means only about 4 attacker hosts and 35 normal hosts. A perfect score on a 10-host test set means nothing. It also failed my test with 8 attackers hitting one target. So I replaced it with the temporal edge-level GNN.

**Q26. What is BARI?**
BARI means Behavioural Attack-Route Intelligence. It learns how normal hosts move between services, and gives a score from 0 to 1 for each host's route. It uses six parts: Route Novelty (is this a new path?), Route Deviation, Attack-Surface Progression (moving to more sensitive services), Route Acceleration (moving fast), Route Persistence, and the GNN risk. Levels: below 0.35 normal, 0.35–0.65 worrying, 0.65 and above can make an alert Critical.

**Q27. How is a flow classified as Normal, Suspicious or Critical?**
There are three steps (in `app.py` and `modules/realtime_alert_engine.py`):

1. **Base score.** XGBoost probability + autoencoder error → Fusion layer → one score (`base_fusion`).
2. **Evidence check, then GNN.** The GNN can only raise the score if the ML models already see some evidence. Evidence means any one of these: XGBoost probability ≥ 0.70; or fusion score ≥ 0.35; or (autoencoder score ≥ 0.50 AND (XGBoost ≥ 0.40 or fusion ≥ 0.20)). If there is evidence, risk = the higher of the fusion score and the GNN risk. If not, risk = the fusion score. This stops one strange packet from being called Critical just because of the GNN's memory.
3. **Level:**
   - **Level 1 – Normal (green):** no evidence (XGBoost < 0.70, autoencoder < 0.50, and risk < 0.35).
   - **Level 2 – Suspicious (amber):** there is evidence, but risk < 0.75 and BARI < 0.65.
   - **Level 3 – Critical (red):** there is evidence, and risk ≥ 0.75 or BARI ≥ 0.65.

The limits are in `config/risk_thresholds.py`. BARI never changes the risk number. It can only push a Suspicious flow up to Critical.

**Q28. What happens when an attack is Critical? Is it blocked automatically?**
No. It creates a "critical attack" alert with the SHAP explanation, the attack path, and a *suggested* firewall rule. The block only runs for real if an admin approves. By default it is a dry-run. The system also never blocks the server itself or localhost. If a flow does not pass the evidence check or has risk below 0.75, it only gets an early warning, and the log says `[BLOCK SUPPRESSED]`.

**Q29. Why does Critical need "risk OR BARI"?**
Risk looks at one flow. BARI looks at the whole path of a host over time. A slow attacker may have flows that each look harmless, but their path (for example web ports, then remote desktop, then database) is clearly strange. Either signal can raise the level.

**Q30. Which metrics did you use and why?**
Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix. Also PR-AUC, calibration, and results per attack type (in `outputs/production_reference_metrics.json`). For security, recall (missed attacks) and false alarm rate matter more than accuracy.

**Q31. Can someone repeat your results?**
Yes. Seeds are fixed (42), the split is by time, models have a SHA-256 manifest, dependencies are pinned in `constraints.txt`, and there are 242 automated tests.

---

## 4. Explanations, MITRE and response

**Q32. How do you explain an alert?**
SHAP (a method that shows how much each feature pushed the decision) is used on XGBoost. For example `MIN_IP_PKT_LEN +6.72` means that feature pushed the score up strongly. The dashboard also shows the path from host to service in the graph.

**Q33. What is MITRE ATT&CK mapping?**
MITRE ATT&CK is a public list of attacker techniques. The project maps evidence to three of them: T1046 (network scanning), T1110 (brute force) and T1498 (denial of service). This part uses fixed rules, not machine learning.

**Q34. What does the response engine do?**
It creates the exact firewall command (`netsh advfirewall` on Windows, `iptables` on Linux). It is **dry-run by default**. A real block needs an admin session and a CSRF token. Protected addresses cannot be blocked. Every action is logged.

**Q35. Why is dry-run the default?**
An automatic block can cut off real users, or the server itself. Keeping a human in control, with logs, is the safe design.

---

## 5. Security of the system itself

**Q36. What does "zero-trust" mean in your project?**
Any new device that opens the dashboard is put in a "PENDING" list and can see nothing. An admin must approve it. Approved devices get a signed token (HMAC) that is tied to their IP address.

**Q37. How is the admin protected?**
- A secret admin token, compared in a safe way (constant-time).
- Session cookie with HttpOnly and SameSite=Strict.
- A CSRF token for every change request.
- **Login lockout:** 5 wrong tries in 5 minutes gives an HTTP 429 error.
- Security headers (CSP, X-Frame-Options, nosniff).
- The token is no longer printed in the terminal.

**Q38. How do you stop a fake model file?**
Before loading, every model's SHA-256 is checked against `model_manifest.json`. If it does not match, loading is refused. PyTorch files are loaded with `weights_only=True`.

**Q39. How do you stop XSS in reports?**
All text in reports is HTML-escaped. A test checks this.

**Q40. Why is it localhost-only by default?**
A security console should not be open to the network by accident. Set `CYBERGRAPH_HOST=0.0.0.0` only on a network you trust.

**Q41. What does your CI check?**
Bandit (security scan), flake8 (code errors), pip-audit (vulnerable libraries), a JavaScript syntax check, and pytest with coverage. Library versions are pinned.

---

## 6. The hard questions (prepare these well)

**Q42. "99.99% accuracy! Is that overfitting or a bug?"**
⚠ **HONEST ANSWER:** It is not a coding bug, but it also does not prove real-world quality. I found "shortcut learning": one feature, `MIN_IP_PKT_LEN`, gives 79% of XGBoost's importance, and a tiny tree using only that feature gets 0.995 AUC. In the dataset, flows with minimum packet length 52 are 0% attacks and length 40 are 100% attacks. That comes from the tools used to generate the traffic, not from real attack behaviour. So the benchmark cannot tell a good model from a shortcut. This is written in `docs/false_positive_investigation.md`.

**Q43. "How does it work on real traffic?"**
Real networks have traffic the dataset hardly has (only 33 IGMP flows, no QUIC flows). Early live tests gave false alarms; for example, normal DNS to 8.8.4.4 was shown as Critical. I reduced this by removing the TTL features, using a packet-size floor in the extractor, and adding the graph and BARI context. ⚠ But I do **not** have a big, labelled live test. That is the main future work.

**Q44. "Your packet-size floor hides port scans. Explain."**
The extractor raises the minimum TCP packet size to 52 bytes so normal TCP does not look like an attack. The side effect: a 30-port SYN scan scored 0.002 (0 of 30 caught) instead of 0.998 (30 of 30). It is a trade-off between false alarms and a blind spot. The graph and BARI parts are meant to cover scans.

**Q45. "What is the weakest part?"**
Generalisation. One lab dataset with generator tricks. Autoencoder recall of only 48%. The old GAT had too few hosts. Live and training features are not identical. And blocking is only a simulation by default.

**Q46. "What will you improve next?"**
1. Capture and label real traffic, then retrain.
2. Test on a second dataset (for example CIC-IDS2017).
3. Remove or transform the shortcut features and measure again.
4. Build a stronger autoencoder and set its threshold on real normal traffic.
5. Replace the in-memory state with a proper store so it can run on many processes.

**Q47. "Your README says the autoencoder is PyTorch."**
The README wording is old. The real autoencoder is scikit-learn's `MLPRegressor` in `training/train_xgboost_ae.py`. PyTorch is used for the GNN. (Fix that README line before the viva if you can.)

**Q48. "Is the Fusion layer trained on test data? Is that leakage?"**
It is trained on outputs from the later 25% of time, and checked on the last 30% of that part. The base models never saw that period. This is normal "stacking". But the test period is partly used to fit the meta-model, so the Fusion scores are slightly optimistic.

**Q49. "Why not LSTM or Transformer on raw packets?"**
They need much more labelled data and computing power, are harder to run live on a laptop, and are hard to explain. XGBoost is fast and explainable, and the GNN adds the graph view.

**Q50. "Can it find zero-day attacks?"**
⚠ Only partly. The autoencoder and BARI look for unusual behaviour, but the autoencoder caught only 48% of known attacks, and I did not test truly new attacks. Do not claim "zero-day detection" as proven.

**Q51. "How do you know live detection works?"**
I used `scripts/simulate_live_attacks.py` and `scripts/verify_audit_scenarios.py` to replay port scans, brute force and DoS and check the system reacts. There are also 242 tests. This proves the pipeline works, but it does not prove accuracy on real unseen attacks.

**Q52. "What did your tests cover?"**
Login and CSRF, device approval, firewall safety (tests are not allowed to touch the real firewall), the flow extractor, feature consistency (47 features in the same order everywhere), MITRE mapping, the GNN pipeline, dashboard JavaScript, a browser smoke test, and regression tests for bugs I found (stream headers, lock freezing).

---

## 7. Engineering questions

**Q53. What technology did you use?**
Python, Flask + Waitress (server), Scapy (packet capture), XGBoost, scikit-learn, PyTorch and PyTorch Geometric, SHAP, NetworkX, a JavaScript dashboard with Cytoscape, SQLite, pytest and GitHub Actions.

**Q54. Live mode vs dataset mode?**
If a real network adapter is active, it reads live packets. If not, it plays the last 25% of the dataset. The "Stream Offline Dataset" and "Replay Attack Scenario" buttons force those modes.

**Q55. How is the dashboard kept fast?**
A background worker runs the pipeline all the time and saves the latest state. The page gets updates by SSE. A mode button only changes the mode and wakes the worker, so the click returns in about 5 milliseconds. The live stream never holds the shared lock while sending data.

**Q56. How would you deploy it?**
Run it with Waitress behind an HTTPS reverse proxy. Set the secrets using environment variables. Keep it on a trusted network. Keep the firewall in dry-run unless an operator approves a block.

**Q57. What about privacy?**
It looks at flow details (IPs, ports, sizes, timing), not the message content. Still, it records who talks to whom, so access control, data retention and permission on shared networks matter.

---

## 8. Quick answers (memorise these)

- **What does it do?** It finds network attacks in real time using XGBoost, an autoencoder and a graph neural network. It explains each alert and suggests a firewall block that an admin must approve.
- **How was it trained?** NF-UNSW-NB15-v3, 47 features, a time-based 75/25 split. XGBoost with 150 trees and depth 6. An autoencoder trained on normal traffic only, with a 99th-percentile threshold. A logistic-regression Fusion layer. A temporal GNN over 8 snapshots.
- **How accurate is it?** About 99.99% F1 on the benchmark. But I know the benchmark has a shortcut feature, so I treat real-world accuracy as unproven.
- **How is Critical decided?** The ML models must show evidence first. Then Critical means risk ≥ 0.75 or BARI ≥ 0.65.
- **What are you proud of?** I found and wrote down my own model's problems honestly, the system has strong security of its own, and it has 242 automated tests.
