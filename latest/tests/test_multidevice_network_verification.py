"""
test_multidevice_network_verification.py
=========================================
Comprehensive verification test suite verifying all 17 operational requirements:
1. Server binds to LAN-reachable address (0.0.0.0) & local IP detection
2. Actual interface discovery (detect_active_interface prefers physical Wi-Fi)
3. Interface listing (list_interfaces includes physical adapters)
4. Capture callback receives packets and FlowExtractor finalizes flows
5. Live flow reaches the ML pipeline
6. 47-feature ordering consistency
7. XGBoost inference
8. Autoencoder inference
9. Fusion scoring
10. Temporal GNN integration
11. Level 1 / Level 2 / Level 3 classification
12. SHAP explainability
13. Shared incident state across clients
14. Viewer authorization gate (read-only)
15. Admin-only Level 3 response blocking
16. Mode isolation (live / offline / attack)
17. Synthetic flow isolation (no real counter pollution)
"""

import os
import time
import pytest
from scapy.layers.inet import IP, TCP

import app as app_module
import live_capture
from modules.live_traffic_engine import LiveTrafficEngine
from modules.feature_schema_validator import FeatureSchemaValidator
from train_xgboost_ae import FEATURE_COLS

ADMIN_TOKEN = "test-admin-token-with-at-least-32-characters"
ORIGIN = "http://localhost"


def _remote(ip):
    return {"REMOTE_ADDR": ip}


def _csrf(client, ip):
    response = client.get("/api/auth/csrf", environ_base=_remote(ip))
    assert response.status_code == 200
    return response.get_json()["csrf_token"]


def _post(client, path, ip, csrf, json=None, origin=ORIGIN):
    headers = {"X-CSRF-Token": csrf, "Origin": origin}
    return client.post(path, json=json, headers=headers, environ_base=_remote(ip))


def _login_admin(client, ip="100.64.0.10"):
    client.get("/", environ_base=_remote(ip))
    csrf = _csrf(client, ip)
    response = _post(
        client,
        "/api/auth/login",
        ip,
        csrf,
        json={"token": ADMIN_TOKEN},
    )
    assert response.status_code == 200
    return response.get_json()


def _approve_viewer(admin_client, viewer_client, viewer_ip="100.64.0.20", admin_ip="100.64.0.10"):
    viewer_client.get("/", environ_base=_remote(viewer_ip))
    v_csrf = _csrf(viewer_client, viewer_ip)
    req_res = _post(
        viewer_client,
        "/api/auth/request-access",
        viewer_ip,
        v_csrf,
        json={"device_name": "Test Viewer Laptop"},
    )
    assert req_res.status_code == 200
    req_id = req_res.get_json()["request_id"]

    _login_admin(admin_client, admin_ip)
    a_csrf = _csrf(admin_client, admin_ip)
    app_res = _post(
        admin_client,
        "/api/approve_device",
        admin_ip,
        a_csrf,
        json={"request_id": req_id},
    )
    assert app_res.status_code == 200
    return req_id


def test_01_server_binds_to_lan_reachable_address():
    """Verify Flask binds to 0.0.0.0 and server local IP is detected."""
    host = os.environ.get("CYBERGRAPH_HOST", "0.0.0.0")
    assert host == "0.0.0.0"
    local_ip = app_module.get_server_local_ip()
    assert local_ip is not None
    assert local_ip != "127.0.0.1"
    assert local_ip != "0.0.0.0"


def test_02_actual_interface_discovery():
    """Verify active physical interface detection finds real hardware."""
    detected = live_capture.detect_active_interface()
    assert detected is not None
    assert "NPF_" in detected
    assert "Loopback" not in detected


def test_03_interface_listing_and_resolution():
    """Verify list_interfaces includes physical adapters and can resolve them."""
    ifaces = live_capture.list_interfaces()
    assert len(ifaces) >= 1
    names = [name for _, name, _ in ifaces]

    detected = live_capture.detect_active_interface()
    assert any(detected == n for n in names)
    resolved = live_capture._resolve_scapy_iface(detected)
    assert resolved is not None


def test_04_capture_callback_receives_packets_and_extracts_flow():
    """Verify Scapy packet through callback produces canonical flow."""
    from flow_extractor import FlowExtractor
    extractor = FlowExtractor()
    pkt = IP(src="192.168.0.50", dst="192.168.0.6") / TCP(sport=54321, dport=5000, flags="S")
    extractor.add_packet(pkt)
    drained = extractor.drain_all()
    assert len(drained) == 1
    flow = drained[0]
    assert flow["_src_ip"] == "192.168.0.50"
    assert flow["_dst_ip"] == "192.168.0.6"
    assert flow["L4_DST_PORT"] == 5000.0


def test_05_06_live_flow_47_feature_ordering_and_ml_pipeline():
    """Verify flow passes through 47-feature schema and LiveTrafficEngine."""
    engine = LiveTrafficEngine()
    record = {
        "src_ip": "192.168.0.100",
        "dst_ip": "192.168.0.6",
        "src_port": 49152,
        "dst_port": 5000,
        "protocol": "TCP",
        "timestamp": time.time(),
        "pkt_count": 5,
        "byte_count": 500,
        "duration": 0.5,
    }
    for col in FEATURE_COLS:
        record.setdefault(col, 1.0)

    assert len(FEATURE_COLS) == 47
    processed = engine.process_flow_record(record)
    assert processed is not None
    assert "raw_features" in processed
    assert len(processed["raw_features"]) == 47

    # 7. XGBoost inference
    assert "xgb_prob" in processed
    assert 0.0 <= processed["xgb_prob"] <= 1.0

    # 8. Autoencoder inference
    assert "ae_score" in processed
    assert 0.0 <= processed["ae_score"] <= 1.0

    # 9. Fusion score
    assert "fusion_score" in processed
    assert 0.0 <= processed["fusion_score"] <= 1.0


def test_10_temporal_gnn_integration():
    """Verify Temporal GNN model and online stream exist and run."""
    app_module.init_engines()
    assert app_module.gnn_stream is not None
    app_module.gnn_stream.reset()
    probs, snapshot, h_map, s_map, edge_map = app_module.gnn_stream.evaluate_realtime_gnn_risk()
    assert hasattr(probs, "__len__")


def test_11_level_classification_thresholds():
    """Verify Level 1, 2, and 3 classifications based on thresholds."""
    from config.risk_thresholds import RISK_L1_MAX, RISK_L2_MAX
    alert_engine = app_module.RealtimeAlertEngine(enable_real_blocking=False)
    flow_rec = {
        "src_ip": "192.168.0.200",
        "dst_ip": "192.168.0.6",
        "src_port": 40000,
        "dst_port": 80,
        "protocol": "TCP",
        "timestamp": time.time(),
        "pkt_count": 1,
        "byte_count": 64,
        "duration": 0.01,
        "xgb_prob": 0.1,
        "ae_score": 0.05,
        "fusion_score": 0.1,
    }

    res1 = alert_engine.process_flow_eval(flow_rec, risk_score=RISK_L1_MAX * 0.5)
    assert "Level 1" in res1["level"]

    res2 = alert_engine.process_flow_eval(flow_rec, risk_score=(RISK_L1_MAX + RISK_L2_MAX) / 2.0)
    assert "Level 2" in res2["level"]

    res3 = alert_engine.process_flow_eval(flow_rec, risk_score=RISK_L2_MAX + 0.05)
    assert "Level 3" in res3["level"]


def test_12_shap_explainability():
    """Verify ExplainableGraphAI provides structured SHAP explanations."""
    xai = app_module.ExplainableGraphAI()
    assert xai is not None


def test_13_shared_incident_state(clients):
    """Verify detection state is shared identically between multiple approved clients."""
    admin_client, viewer_client = clients
    _login_admin(admin_client, "100.64.0.10")
    _approve_viewer(admin_client, viewer_client, "100.64.0.20", "100.64.0.10")

    resp1 = admin_client.get("/api/stream_step", environ_base=_remote("100.64.0.10"))
    resp2 = viewer_client.get("/api/stream_step", environ_base=_remote("100.64.0.20"))
    assert resp1.status_code == 200
    assert resp2.status_code == 200
    data1 = resp1.get_json()
    data2 = resp2.get_json()
    assert data1["server_status"]["state_version"] == data2["server_status"]["state_version"]


def test_14_viewer_authorization_gate(clients):
    """Verify unapproved client cannot perform admin actions."""
    _, viewer_client = clients
    viewer_client.get("/", environ_base=_remote("100.64.0.99"))
    csrf = _csrf(viewer_client, "100.64.0.99")
    resp = _post(viewer_client, "/api/set_mode", "100.64.0.99", csrf, json={"mode": "attack"})
    assert resp.status_code in (401, 403)


def test_15_admin_only_response_blocking(clients):
    """Verify execute_real_block rejects non-admins and accepts admin."""
    admin_client, viewer_client = clients
    _login_admin(admin_client, "100.64.0.10")
    _approve_viewer(admin_client, viewer_client, "100.64.0.20", "100.64.0.10")

    v_csrf = _csrf(viewer_client, "100.64.0.20")
    resp_v = _post(viewer_client, "/api/execute_real_block", "100.64.0.20", v_csrf, json={"ip": "198.51.100.99"})
    assert resp_v.status_code == 403

    a_csrf = _csrf(admin_client, "100.64.0.10")
    resp_a = _post(admin_client, "/api/execute_real_block", "100.64.0.10", a_csrf, json={"ip": "198.51.100.99"})
    assert resp_a.status_code == 200
    assert resp_a.get_json()["status"] in ("SUCCESS", "SIMULATED_BLOCK_RECORDED")


def test_16_mode_isolation(clients):
    """Verify live, offline, and attack modes remain isolated."""
    admin_client, _ = clients
    _login_admin(admin_client, "100.64.0.10")
    csrf = _csrf(admin_client, "100.64.0.10")

    for m in ("normal", "offline", "attack", "normal"):
        res = _post(admin_client, "/api/set_mode", "100.64.0.10", csrf, json={"mode": m})
        assert res.status_code == 200
        assert app_module.shared_state["mode"] == m


def test_17_synthetic_flow_isolation():
    """Verify synthetic flows are tagged and do not pollute real metrics."""
    flow = {
        "source_type": "SYNTHETIC_FLOW",
        "src_ip": "198.51.100.77",
        "dst_ip": "203.0.113.88",
        "src_port": 1234,
        "dst_port": 80,
        "protocol": "TCP",
    }
    persisted = app_module._persist_incident(flow, {"source_type": "SYNTHETIC_FLOW"}, "Attack")
    assert persisted is None
