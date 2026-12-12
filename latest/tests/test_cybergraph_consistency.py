"""
test_cybergraph_consistency.py
==============================
End-to-end verification of requirements A through O:
  A. Level-1 flow -> non-red graph edge
  B. Level-2 flow -> yellow/orange (suspicious) graph edge
  C. Level-3 flow -> red (critical) graph edge
  D. Level-3 graph edge -> Level-3 counter increments
  E. Level-3 incident -> Threat Feed entry
  F. Level-3 incident -> SHAP association
  G. Level-1 flow cannot create a red edge
  H. private 192.168.x.x endpoint -> LAN_ENDPOINT (Untrusted LAN), not EXTERNAL
  I. public IP -> EXTERNAL
  J. approved viewer with no traffic -> node only, no fabricated edges
  K. blocked IP -> static BLOCKED state and suppressed active edges
  L. malformed TCP/UDP flow records are fixed rather than merely suppressed
  M. Wi-Fi capture is automatically selected without a dashboard interface dropdown
  N. server IP changes dynamically without breaking SERVER identification
  O. service aggregation stays within the visible limit
"""

import copy
import time
import pytest

import app as app_module
import live_capture
from app import (
    _run_pipeline_cycle,
    classify_network_endpoint,
    format_endpoint_label,
    get_server_local_ip,
    set_network_profile_override,
    VISIBLE_SERVICE_LIMIT,
    state_lock,
    shared_state,
)
from modules.auth_manager import AuthManager
from modules.bipartite_graph_builder import BipartiteGraphBuilder
from train_xgboost_ae import FEATURE_COLS

ADMIN_TOKEN = "test-admin-token-with-at-least-32-characters"


def _make_flow(src_ip="192.168.0.6", dst_ip="203.0.113.1", dst_port=443, protocol=6, label=0):
    if label == 0 and app_module.df_stream_pool is not None:
        benign = app_module.df_stream_pool[app_module.df_stream_pool["label_enc"] == 0]
        base = benign.iloc[0].to_dict() if len(benign) > 0 else {c: 0.0 for c in FEATURE_COLS}
    else:
        base = {c: 0.0 for c in FEATURE_COLS}
    base["L4_DST_PORT"] = float(dst_port)
    base["PROTOCOL"] = float(protocol)
    base["label_enc"] = float(label)
    base["_src_ip"] = src_ip
    base["_dst_ip"] = dst_ip
    base["_source_type"] = "LIVE_CAPTURE"
    return base


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("CYBERGRAPH_CAPTURE_ENABLED", "0")
    monkeypatch.setenv("CYBERGRAPH_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("CYBERGRAPH_ACCESS_DB", str(tmp_path / "access.db"))
    monkeypatch.setenv("CYBERGRAPH_INCIDENT_DB", str(tmp_path / "incidents.db"))
    monkeypatch.setenv("CYBERGRAPH_COOKIE_SECURE", "0")
    monkeypatch.setattr(app_module, "auth_manager", AuthManager())
    monkeypatch.setattr(app_module, "_access_control_store", None)
    monkeypatch.setattr(app_module, "_incident_database", None)
    app_module.app.config.update(TESTING=True)

    with state_lock:
        app_module._authorized_monitored_devices.clear()
        app_module._pending_device_requests.clear()
        app_module._discovered_lan_hosts.clear()
        app_module._blocked_ips.clear()
        app_module._incident_external_nodes.clear()
        shared_state["evals"] = []
        shared_state["graph_nodes"] = []
        shared_state["graph_edges"] = []

    set_network_profile_override({
        "local_ip": "192.168.0.6",
        "local_subnet": "192.168.0.0/24",
        "default_gateway": "192.168.0.1",
    })
    app_module.init_engines()
    yield
    set_network_profile_override(None)


def test_A_G_level1_flow_produces_non_red_edge_and_never_red(monkeypatch):
    monkeypatch.setattr(
        app_module.alert_engine,
        "process_flow_eval",
        lambda flow_rec, **kwargs: {
            "level": "Level 1 — Normal",
            "risk_category": "BENIGN",
            "risk_score": 0.95,  # high raw risk should NOT override Level 1
            "action": "ALLOW_AND_MONITOR",
            "source_host": f"HOST:{flow_rec['src_ip']}",
            "target_service": f"SERVICE:{flow_rec['dst_port']}/{flow_rec['protocol']}",
            "timestamp": flow_rec["timestamp"],
            "badge_color": "#10b981",
            "summary": "Benign",
        },
    )
    flow = _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=443, protocol=6, label=0)
    _run_pipeline_cycle(batch_override=[flow], batch_source="LIVE_CAPTURE")

    with state_lock:
        edges = copy.deepcopy(shared_state["graph_edges"])
        stats = copy.deepcopy(shared_state["stats"])

    assert stats["level3_critical"] == 0
    assert len(edges) >= 1
    for edge in edges:
        assert edge["color"] == "normal"
        assert edge["level"] == "NORMAL"
        assert edge["color"] != "critical"


def test_B_level2_flow_produces_suspicious_yellow_orange_edge(monkeypatch):
    monkeypatch.setattr(
        app_module.alert_engine,
        "process_flow_eval",
        lambda flow_rec, **kwargs: {
            "level": "Level 2 — Suspicious / Emerging",
            "risk_category": "EARLY_WARNING_THREAT",
            "risk_score": 0.55,
            "action": "EARLY_WARNING_SOC_ALERT",
            "source_host": f"HOST:{flow_rec['src_ip']}",
            "target_service": f"SERVICE:{flow_rec['dst_port']}/{flow_rec['protocol']}",
            "timestamp": flow_rec["timestamp"],
            "badge_color": "#f59e0b",
            "xai_explanation": {"shap_top_features": [("IN_BYTES", 0.12)]},
            "summary": "Suspicious",
        },
    )
    flow = _make_flow(src_ip="198.51.100.10", dst_ip="192.168.0.6", dst_port=22, protocol=6, label=1)
    _run_pipeline_cycle(batch_override=[flow], batch_source="LIVE_CAPTURE")

    with state_lock:
        edges = copy.deepcopy(shared_state["graph_edges"])
        stats = copy.deepcopy(shared_state["stats"])

    assert stats["level2_suspicious"] >= 1
    assert stats["level3_critical"] == 0
    assert any(e["color"] == "suspicious" and e["level"] == "SUSPICIOUS" for e in edges)
    assert all(e["color"] != "critical" for e in edges)


def test_C_D_E_F_level3_flow_edge_counter_feed_and_shap(monkeypatch):
    monkeypatch.setattr(
        app_module.alert_engine,
        "process_flow_eval",
        lambda flow_rec, **kwargs: {
            "level": "Level 3 — High Risk",
            "risk_category": "CRITICAL_ATTACK_THREAT",
            "risk_score": 0.94,
            "action": "CRITICAL_ALERT_RECOMMENDED_BLOCK",
            "source_host": f"EXTERNAL:{flow_rec['src_ip']}",
            "target_service": f"SERVICE:{flow_rec['dst_port']}/{flow_rec['protocol']}",
            "timestamp": flow_rec["timestamp"],
            "badge_color": "#ef4444",
            "xai_explanation": {
                "shap_available": True,
                "shap_top_features": [("L4_DST_PORT", 0.42), ("IN_PKTS", 0.21)],
            },
            "summary": "Critical attack",
        },
    )
    flow = _make_flow(src_ip="198.51.100.44", dst_ip="192.168.0.6", dst_port=4444, protocol=6, label=1)
    _run_pipeline_cycle(batch_override=[flow], batch_source="LIVE_CAPTURE")

    with state_lock:
        edges = copy.deepcopy(shared_state["graph_edges"])
        evals = copy.deepcopy(shared_state["evals"])
        stats = copy.deepcopy(shared_state["stats"])

    assert stats["level3_critical"] >= 1
    assert any(e["color"] == "critical" and e["level"] == "CRITICAL" for e in edges)
    l3_evals = [ev for ev in evals if "Level 3" in str(ev.get("level", ""))]
    assert len(l3_evals) >= 1
    assert l3_evals[0]["incident_id"]
    assert l3_evals[0]["shap_available"] is True
    assert l3_evals[0]["shap_incident_id"] == l3_evals[0]["incident_id"]


def test_H_I_private_lan_vs_public_external_classification():
    assert classify_network_endpoint("192.168.0.2") == "LAN_ENDPOINT"
    assert classify_network_endpoint("192.168.0.4") == "LAN_ENDPOINT"
    assert format_endpoint_label("192.168.0.2") == "LAN:192.168.0.2"
    assert classify_network_endpoint("8.8.8.8") == "EXTERNAL"
    assert format_endpoint_label("8.8.8.8") == "EXTERNAL:8.8.8.8"


def test_J_approved_viewer_with_no_traffic_has_node_only_no_edges():
    req = app_module.process_client_request("192.168.0.25", device_token="viewer-idle-tok", auto_register=True)
    app_module.approve_device_request(req["request_id"])

    _run_pipeline_cycle(batch_override=[], batch_source="LIVE_CAPTURE")

    with state_lock:
        nodes = copy.deepcopy(shared_state["graph_nodes"])
        edges = copy.deepcopy(shared_state["graph_edges"])

    viewer_nodes = [n for n in nodes if n["label"] == "192.168.0.25"]
    assert len(viewer_nodes) == 1
    assert viewer_nodes[0]["subtype"] == "APPROVED_VIEWER"
    assert not [e for e in edges if e["source_label"] == "192.168.0.25"]


def test_K_blocked_ip_static_node_and_suppressed_edges(monkeypatch):
    monkeypatch.setattr(
        app_module.alert_engine,
        "process_flow_eval",
        lambda flow_rec, **kwargs: {
            "level": "Level 3 — High Risk",
            "risk_category": "CRITICAL_ATTACK_THREAT",
            "risk_score": 0.96,
            "action": "CRITICAL_ALERT_RECOMMENDED_BLOCK",
            "source_host": f"EXTERNAL:{flow_rec['src_ip']}",
            "target_service": f"SERVICE:{flow_rec['dst_port']}/{flow_rec['protocol']}",
            "timestamp": flow_rec["timestamp"],
            "badge_color": "#ef4444",
            "xai_explanation": {"shap_top_features": [("IN_PKTS", 0.3)]},
            "summary": "Critical attack",
        },
    )
    with state_lock:
        app_module._blocked_ips["198.51.100.77"] = {
            "timestamp": time.time(),
            "incident_id": "INC-TEST-BLOCK",
            "level": "Level 3 — High Risk",
            "dry_run": True,
        }

    flow = _make_flow(src_ip="198.51.100.77", dst_ip="192.168.0.6", dst_port=4444, protocol=6, label=1)
    _run_pipeline_cycle(batch_override=[flow], batch_source="LIVE_CAPTURE")

    with state_lock:
        nodes = copy.deepcopy(shared_state["graph_nodes"])
        edges = copy.deepcopy(shared_state["graph_edges"])
        stats = copy.deepcopy(shared_state["stats"])

    assert any(n["label"] == "BLOCKED:198.51.100.77" and n["type"] == "BLOCKED" for n in nodes)
    assert not any("198.51.100.77" in e["source_label"] for e in edges)
    assert stats["level3_critical"] == 0


def test_L_malformed_tcp_udp_protocol_strings_normalized():
    builder = BipartiteGraphBuilder()
    assert builder.make_service_id(443, "TCP") == "SERVICE:443/6"
    assert builder.make_service_id(53, "UDP") == "SERVICE:53/17"
    builder.add_flow(
        src_ip="192.168.0.6",
        dst_ip="8.8.8.8",
        dst_port=53,
        protocol="UDP",
        timestamp=time.time() * 1000.0,
        flow_id=1,
    )
    assert "SERVICE:53/17" in builder.service_nodes


def test_M_wifi_capture_auto_selected_and_no_dashboard_dropdown(monkeypatch):
    html = app_module.HTML_TEMPLATE
    assert "<select" not in html.lower()
    assert "LIVE WI-FI CAPTURE" in html

    monkeypatch.setattr(live_capture, "_get_scapy_ifaces_list", lambda: [])
    monkeypatch.setattr(
        live_capture,
        "_get_windows_physical_ifaces",
        lambda: [
            {
                "npcap_name": r"\Device\NPF_{ETH-1}",
                "friendly_name": "Ethernet",
                "description": "Realtek PCIe GbE",
                "ipv4": "192.168.0.6",
                "guid": "{ETH-1}",
            },
            {
                "npcap_name": r"\Device\NPF_{WIFI-1}",
                "friendly_name": "Wi-Fi",
                "description": "Intel(R) Wi-Fi 6 AX201",
                "ipv4": "192.168.0.6",
                "guid": "{WIFI-1}",
            },
        ],
    )
    selected = live_capture.detect_active_interface()
    assert selected == r"\Device\NPF_{WIFI-1}"


def test_N_dynamic_server_ip_change_preserves_server_identification():
    assert get_server_local_ip() == "192.168.0.6"
    set_network_profile_override({
        "local_ip": "192.168.1.42",
        "local_subnet": "192.168.1.0/24",
        "default_gateway": "192.168.1.1",
    })
    assert get_server_local_ip() == "192.168.1.42"
    _run_pipeline_cycle(batch_override=[], batch_source="LIVE_CAPTURE")
    with state_lock:
        nodes = copy.deepcopy(shared_state["graph_nodes"])
    srv_nodes = [n for n in nodes if n.get("is_server")]
    assert len(srv_nodes) == 1
    assert srv_nodes[0]["label"] == "192.168.1.42"
    assert srv_nodes[0]["subtype"] == "SERVER"


def test_O_service_aggregation_stays_within_visible_limit():
    flows = [
        _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=5000 + i, protocol=6, label=0)
        for i in range(20)
    ]
    _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")
    with state_lock:
        nodes = copy.deepcopy(shared_state["graph_nodes"])
    svc_nodes = [n for n in nodes if n.get("type") == "SERVICE"]
    assert len(svc_nodes) <= VISIBLE_SERVICE_LIMIT
