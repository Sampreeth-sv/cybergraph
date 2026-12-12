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
