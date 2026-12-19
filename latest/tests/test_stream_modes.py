import pandas as pd

from app import _merge_threat_graph_window, select_stream_batch


def test_offline_stream_uses_only_the_offline_dataset():
    dataset = pd.DataFrame([
        {"label_enc": 0, "row": "benign-a"},
        {"label_enc": 1, "row": "attack-a"},
        {"label_enc": 0, "row": "benign-b"},
    ])

    source, buffer_count, records, next_position, replay_position = select_stream_batch(
        "offline", dataset, stream_position=1, batch_size=1
    )

    assert source == "OFFLINE DATASET STREAM (NF-UNSW-NB15)"
    assert [row["row"] for row in records] == ["attack-a"]
    assert buffer_count == 0
    assert next_position == 2
    assert replay_position == 0


def test_attack_replay_uses_only_attack_rows_and_never_live_flows():
    dataset = pd.DataFrame([
        {"label_enc": 0, "row": "benign-a"},
        {"label_enc": 1, "row": "attack-a"},
        {"label_enc": 1, "row": "attack-b"},
    ])
    captured = [{"row": "live-packet-flow"}]

    source, buffer_count, records, stream_position, replay_position = select_stream_batch(
        "attack",
        dataset,
        batch_size=2,
        captured_flows=captured,
        capture_available=True,
        capture_interface="Npcap Loopback Adapter",
    )

    assert source == "DATASET ATTACK REPLAY (NF-UNSW-NB15)"
    assert [row["row"] for row in records] == ["attack-a", "attack-b"]
    assert buffer_count == 0
    assert stream_position == 0
    assert replay_position == 0


def test_online_mode_does_not_fall_back_to_dataset_when_capture_is_unavailable():
    dataset = pd.DataFrame([{"label_enc": 0, "row": "offline-only"}])

    source, buffer_count, records, stream_position, replay_position = select_stream_batch(
        "normal",
        dataset,
        capture_available=False,
        capture_error="interface access denied",
    )

    assert source == "LIVE CAPTURE UNAVAILABLE (interface access denied)"
    assert records == []
    assert buffer_count == 0
    assert stream_position == 0
    assert replay_position == 0


def test_online_mode_uses_only_captured_flows_when_available():
    dataset = pd.DataFrame([{"label_enc": 0, "row": "offline-only"}])
    captured = [{"row": "captured-flow-1"}, {"row": "captured-flow-2"}]

    source, buffer_count, records, _, _ = select_stream_batch(
        "normal",
        dataset,
        batch_size=1,
        captured_flows=captured,
        capture_available=True,
        capture_interface="Tailscale",
    )

    assert source == "LIVE PACKET CAPTURE (Tailscale)"
    assert [row["row"] for row in records] == ["captured-flow-2"]
    assert buffer_count == 2


def test_graph_window_only_includes_events_from_the_active_source():
    events = [
        {
            "source_type": "LIVE_CAPTURE",
            "source_ip": "198.51.100.10",
            "destination_port": 443,
            "protocol": 6,
            "risk_score": 0.9,
        },
        {
            "source_type": "OFFLINE_DATASET",
            "source_ip": "203.0.113.20",
            "destination_port": 22,
            "protocol": 6,
            "risk_score": 0.9,
        },
    ]

    nodes, edges = _merge_threat_graph_window([], [], events, "LIVE_CAPTURE")

    assert {node["label"] for node in nodes} == {
        "EXT:198.51.100.10",
        "SERVICE:443/6",
    }
    assert [(edge["source_label"], edge["target_label"]) for edge in edges] == [
        ("EXT:198.51.100.10", "443/6")
    ]


def test_attack_replay_with_benign_context_preserves_chronological_progression():
    dataset = pd.DataFrame([
        {"label_enc": 0, "row": "benign-0", "FLOW_START_MILLISECONDS": 100},
        {"label_enc": 0, "row": "benign-1", "FLOW_START_MILLISECONDS": 200},
        {"label_enc": 1, "row": "attack-0", "FLOW_START_MILLISECONDS": 300},
        {"label_enc": 0, "row": "benign-2", "FLOW_START_MILLISECONDS": 400},
        {"label_enc": 1, "row": "attack-1", "FLOW_START_MILLISECONDS": 500},
    ])

    source, _, records, _, next_pos = select_stream_batch(
        "attack",
        dataset,
        replay_position=0,
        batch_size=5,
        include_benign_context=True,
    )

    assert source == "DATASET ATTACK REPLAY (NF-UNSW-NB15)"
    # With batch_size=5, replay starts 1 benign flow before the first attack (index 2).
    assert [r["row"] for r in records] == [
        "benign-1", "attack-0", "benign-2", "attack-1"
    ]
    assert next_pos == 0


def test_dataset_graph_window_shows_normal_alongside_attacks_while_live_hides_normal():
    events = [
        {
            "source_type": "OFFLINE_DATASET",
            "source_ip": "59.166.0.2",
            "destination_port": 80,
            "protocol": 6,
            "risk_score": 0.001,
            "level": "Level 1 — Normal",
        },
        {
            "source_type": "OFFLINE_DATASET",
            "source_ip": "175.45.176.3",
            "destination_port": 520,
            "protocol": 17,
            "risk_score": 0.999,
            "level": "Level 3 — High Risk",
        },
    ]

    ds_nodes, ds_edges = _merge_threat_graph_window([], [], events, "OFFLINE_DATASET")
    labels = {n["label"]: n["color"] for n in ds_nodes}
    assert labels["EXT:59.166.0.2"] == "external"
    assert labels["EXT:175.45.176.3"] == "critical"
    edge_colors = {(e["source_label"], e["target_label"]): e["color"] for e in ds_edges}
    assert edge_colors[("EXT:59.166.0.2", "80/6")] == "normal"
    assert edge_colors[("EXT:175.45.176.3", "520/17")] == "critical"


def test_classify_attack_type_distinguishes_behavioral_categories():
    from app import _classify_attack_type

    assert _classify_attack_type({
        "xgb_prob": 0.01, "ae_score": 0.001, "fusion_score": 0.01,
        "dst_port": 443, "pkt_count": 10, "byte_count": 2000, "duration": 500,
    }) == "Normal"
    assert _classify_attack_type({
        "xgb_prob": 0.99, "ae_score": 0.01, "fusion_score": 0.99,
        "dst_port": 80, "pkt_count": 1000, "byte_count": 60000, "duration": 500,
    }) == "DoS"
    assert _classify_attack_type({
        "xgb_prob": 0.99, "ae_score": 0.01, "fusion_score": 0.99,
        "dst_port": 22, "pkt_count": 2, "byte_count": 120, "duration": 20,
    }) == "Reconnaissance"
    assert _classify_attack_type({
        "xgb_prob": 0.99, "ae_score": 0.01, "fusion_score": 0.99,
        "dst_port": 4444, "pkt_count": 12, "byte_count": 900, "duration": 500,
    }) == "Backdoor"
    assert _classify_attack_type({
        "xgb_prob": 0.99, "ae_score": 0.80, "fusion_score": 0.99,
        "dst_port": 80, "pkt_count": 20, "byte_count": 4000, "duration": 500,
    }) == "Fuzzer"
    assert _classify_attack_type({
        "xgb_prob": 0.99, "ae_score": 0.01, "fusion_score": 0.99,
        "dst_port": 80, "pkt_count": 20, "byte_count": 4000, "duration": 500,
    }) == "Exploits"


def test_alert_engine_corroboration_and_five_risk_tiers(monkeypatch):
    from modules.realtime_alert_engine import RealtimeAlertEngine

    engine = RealtimeAlertEngine(enable_real_blocking=False)
    monkeypatch.setattr(
        engine, "_safe_xai_explain", lambda **_k: {"status": "XAI_UNAVAILABLE"}
    )

    def _eval(xgb, fus, ae_norm=0.001, ae_mse=0.005, ae_thr=0.075, gnn=0.0, bari=0.2):
        flow = {
            "src_ip": "175.45.176.1", "dst_ip": "149.171.126.1",
            "dst_port": 80, "protocol": 6, "timestamp": 1_700_000_000_000,
            "byte_count": 1000, "pkt_count": 10, "duration": 100,
            "xgb_prob": xgb, "ae_score": ae_norm, "ae_mse": ae_mse,
            "ae_threshold": ae_thr, "fusion_score": fus, "raw_features": [],
        }
        return engine.process_flow_eval(
            flow, risk_score=max(fus, gnn) if xgb >= 0.7 else fus,
            bari_res={"bari_score": bari}, gnn_edge_risk=gnn,
        )

    assert _eval(0.01, 0.01, bari=0.2)["risk_tier"] == "NORMAL"
    assert _eval(0.01, 0.01, bari=0.45)["risk_tier"] == "LOW"
    r_med = _eval(0.45, 0.45, bari=0.4)
    assert r_med["level"] == "Level 2 — Suspicious / Emerging" and r_med["risk_tier"] == "MEDIUM"
    r_high = _eval(0.99, 0.99, gnn=0.0, bari=0.4)
    assert r_high["level"] == "Level 2 — Suspicious / Emerging" and r_high["risk_tier"] == "HIGH"
    r_crit = _eval(0.99, 0.99, gnn=0.95, bari=0.70)
    assert r_crit["level"] == "Level 3 — High Risk" and r_crit["risk_tier"] == "CRITICAL"
