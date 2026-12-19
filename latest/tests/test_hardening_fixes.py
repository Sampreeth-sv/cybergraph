"""
tests/test_hardening_fixes.py
==============================
Regression tests for all project-wide security, ML integrity, concurrency,
firewall, and dashboard fixes.
"""

import json
import time
import pytest
import app as app_module
from app import app, get_admin_token, shared_state, state_lock
from modules.auth_manager import (
    generate_signed_device_token,
    verify_signed_device_token,
    hash_device_token,
)
from modules.firewall_response_executor import FirewallResponseExecutor
from modules.realtime_alert_engine import RealtimeAlertEngine


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _login_admin(client):
    from routes import auth_routes
    auth_routes._login_failures.clear()
    r = client.post("/api/auth/login", json={"token": get_admin_token()})
    assert r.status_code == 200
    return {"X-CSRF-Token": r.get_json()["csrf_token"]}


def test_unauthenticated_remote_rejected_on_all_sensitive_endpoints(client):
    remote = {"REMOTE_ADDR": "192.168.1.240"}
    for path in (
        "/api/device_requests",
        "/api/verify_blocked?ip=1.2.3.4",
        "/api/threat_priorities",
        "/api/simulate_attack_path",
        "/api/stream_step",
        "/api/export_report",
    ):
        res = client.get(path, environ_base=remote)
        assert res.status_code == 401, f"Expected 401 for remote {path}, got {res.status_code}"


def test_device_requests_never_exposes_raw_signed_device_token(client):
    raw_tok = generate_signed_device_token("10.160.36.188")
    req = app_module.process_client_request(client_ip="10.160.36.188", device_token=raw_tok)
    assert req["device_id"] == hash_device_token(raw_tok)
    assert req["device_id"] != raw_tok

    res = client.get("/api/device_requests", headers={"X-Admin-Token": get_admin_token()})
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert raw_tok not in body


def test_proxy_spoofing_and_untrusted_proxy_loopback_bypass_blocked(client, monkeypatch):
    # Direct LAN client spoofing X-Forwarded-For: 127.0.0.1 is rejected even when CYBERGRAPH_TRUST_PROXY=1
    monkeypatch.setenv("CYBERGRAPH_TRUST_PROXY", "1")
    res = client.get(
        "/api/stream_step",
        headers={"X-Forwarded-For": "127.0.0.1"},
        environ_base={"REMOTE_ADDR": "192.168.1.55"},
    )
    assert res.status_code == 401

    # Trusted loopback proxy forwarding an external client IP is evaluated as that external IP (401)
    res_fwd = client.get(
        "/api/stream_step",
        headers={"X-Forwarded-For": "198.51.100.77"},
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )
    assert res_fwd.status_code == 401

    # Loopback request carrying X-Forwarded-For without CYBERGRAPH_TRUST_PROXY=1 is rejected
    monkeypatch.delenv("CYBERGRAPH_TRUST_PROXY", raising=False)
    res_untrusted = client.get(
        "/api/stream_step",
        headers={"X-Forwarded-For": "198.51.100.77"},
        environ_base={"REMOTE_ADDR": "127.0.0.1"},
    )
    assert res_untrusted.status_code == 401


def test_logout_requires_csrf_when_session_active(client):
    headers = _login_admin(client)
    res_fail = client.post("/api/auth/logout")
    assert res_fail.status_code == 403
    res_ok = client.post("/api/auth/logout", headers=headers)
    assert res_ok.status_code == 200


def test_auto_admin_bypass_disabled_in_production(client, monkeypatch):
    monkeypatch.setenv("CYBERGRAPH_TEST_AUTO_ADMIN", "1")
    monkeypatch.setenv("CYBERGRAPH_ENV", "production")
    res = client.post("/api/set_mode", json={"mode": "offline"})
    assert res.status_code == 403


def test_expired_signed_device_token_rejected():
    tok = generate_signed_device_token("10.0.0.5")
    assert verify_signed_device_token(tok, "10.0.0.5") is True
    parts = tok.split(".")
    expired = f"{parts[0]}.1000000.{parts[2]}"
    assert verify_signed_device_token(expired, "10.0.0.5") is False


def test_stream_step_etag_304_and_invalid_simulate_port(client):
    res1 = client.get("/api/stream_step")
    assert res1.status_code == 200
    etag = res1.headers.get("ETag")
    assert etag
    res2 = client.get("/api/stream_step", headers={"If-None-Match": etag})
    assert res2.status_code == 304

    bad_port = client.get("/api/simulate_attack_path?port=notaport")
    assert bad_port.status_code == 400


def test_realtime_alert_engine_no_fabricated_attack_chain_ip():
    eng = RealtimeAlertEngine(enable_real_blocking=False)
    flow_rec = {
        "src_ip": "198.51.100.10",
        "dst_ip": "10.0.0.2",
        "dst_port": 443,
        "protocol": 6,
        "timestamp": time.time(),
        "byte_count": 5000.0,
        "pkt_count": 50.0,
        "duration": 100.0,
        "xgb_prob": 0.99,
        "ae_score": 0.85,
        "fusion_score": 0.98,
    }
    res = eng.process_flow_eval(flow_rec, risk_score=0.98, snapshot=None)
    assert "EXTERNAL:10.40.85.10" not in res.get("bipartite_attack_chain", [])


def test_firewall_rate_limit_rotation_and_state_persistence(tmp_path):
    audit_path = tmp_path / "fw_audit.jsonl"
    fw = FirewallResponseExecutor(mode="dry-run", audit_log_path=str(audit_path), max_blocks_per_minute=2)
    fw.MAX_AUDIT_LOG_BYTES = 200  # small limit to exercise rotation
    r1 = fw.execute_block("203.0.113.10")
    r2 = fw.execute_block("203.0.113.11")
    r3 = fw.execute_block("203.0.113.12")
    assert r1["status"] == "SIMULATED_BLOCK_RECORDED"
    assert r2["status"] == "SIMULATED_BLOCK_RECORDED"
    assert r3["execution_mode"] == "RATE_LIMITED"
    assert (tmp_path / "fw_audit.jsonl.1").exists()


def test_alert_triage_and_csv_export(client):
    headers = _login_admin(client)
    res_t = client.post(
        "/api/alerts/triage",
        json={"action": "acknowledge", "key": "HOST:10.0.0.1|SERVICE:80/6|Level 2"},
        headers=headers,
    )
    assert res_t.status_code == 200
    assert "HOST:10.0.0.1|SERVICE:80/6|Level 2" in res_t.get_json()["acknowledged"]

    res_csv = client.get("/api/export_report?format=csv")
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.content_type
    assert "Timestamp,Level,RiskScore" in res_csv.get_data(as_text=True)


def test_dashboard_css_and_capture_default_safe(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "justify-space-between" not in html
    assert "chart-flow-volume" in html
    assert "health-capture" in html
    assert app_module._is_lab_capture_enabled() is False
