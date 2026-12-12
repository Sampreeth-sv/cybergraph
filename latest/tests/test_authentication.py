import pytest

import app as app_module
from modules.access_control import AccessControlStore
from modules.auth_manager import AuthManager
from modules.firewall_response_executor import FirewallResponseExecutor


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


def _request_viewer(client, ip, name="Team member"):
    client.get("/", environ_base=_remote(ip))
    csrf = _csrf(client, ip)
    response = _post(
        client,
        "/api/auth/request-access",
        ip,
        csrf,
        json={"device_name": name},
    )
    assert response.status_code == 200
    return response.get_json()["request_id"], csrf


def test_admin_login_creates_expiring_session(clients):
    admin, _ = clients
    _login_admin(admin)

    status = admin.get("/api/auth/status", environ_base=_remote("100.64.0.10"))
    assert status.get_json()["role"] == "admin"

    logout_csrf = _csrf(admin, "100.64.0.10")
    logout = _post(admin, "/api/auth/logout", "100.64.0.10", logout_csrf)
    assert logout.status_code == 200
    assert admin.get(
        "/api/auth/status", environ_base=_remote("100.64.0.10")
    ).get_json()["authenticated"] is False


def test_unauthorized_apis_and_token_headers_are_denied(clients):
    visitor, _ = clients
    response = visitor.get(
        "/api/stream_step",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        environ_base=_remote("100.64.0.20"),
    )
    assert response.status_code == 401
    assert visitor.get(
        "/api/device_requests", environ_base=_remote("100.64.0.20")
    ).status_code == 401
    assert visitor.get(
        "/api/testing/health", environ_base=_remote("100.64.0.20")
    ).status_code == 401


def test_every_sensitive_api_route_requires_viewer_authorization(clients):
    visitor, _ = clients
    for rule in app_module.app.url_map.iter_rules():
        if not rule.rule.startswith("/api/"):
            continue
        if rule.rule in app_module._AUTH_PUBLIC_PATHS:
            continue
        path = rule.rule
        if "<" in path:
            path = path.replace("<src_ip>", "198.51.100.10")
        response = visitor.get(path, environ_base=_remote("100.64.0.25"))
        assert response.status_code in (401, 403), (
            f"{path} returned {response.status_code} without an approved viewer"
        )


def test_login_rate_limit_and_session_expiry(monkeypatch):
    manager = AuthManager()
    monkeypatch.setenv("CYBERGRAPH_ADMIN_TOKEN", ADMIN_TOKEN)
    for _ in range(manager.LOGIN_MAX_ATTEMPTS):
        result, _ = manager.login("wrong-token", "100.64.0.30", now=1000)
        assert result is None

    result, retry_after = manager.login(ADMIN_TOKEN, "100.64.0.30", now=1001)
    assert result is None
    assert retry_after > 0

    result, _ = manager.login(ADMIN_TOKEN, "100.64.0.31", now=1000)
    assert result is not None
    assert manager.get_session(result["session_token"], now=1000) is not None
    assert manager.get_session(
        result["session_token"],
        now=result["expires_at"] + 1,
    ) is None


def test_viewer_approval_is_persistent_and_admin_only(clients):
    viewer, admin = clients
    request_id, viewer_csrf = _request_viewer(viewer, "100.64.0.40", "Analyst laptop")
    _login_admin(admin, "100.64.0.41")

    requests = admin.get(
        "/api/device_requests", environ_base=_remote("100.64.0.41")
    ).get_json()
    assert requests["pending_requests"][0]["request_id"] == request_id
    assert "device_id" not in requests["pending_requests"][0]

    admin_csrf = _csrf(admin, "100.64.0.41")
    approved = _post(
        admin,
        "/api/approve_device",
        "100.64.0.41",
        admin_csrf,
        json={"request_id": request_id},
    )
    assert approved.status_code == 200

    status = viewer.get(
        "/api/auth/status", environ_base=_remote("100.64.0.40")
    ).get_json()
    assert status["authenticated"] is True
    assert status["role"] == "viewer"

    inventory = viewer.get(
        "/api/device_requests", environ_base=_remote("100.64.0.40")
    ).get_json()
    assert len(inventory["authorized_devices"]) == 1
    assert inventory["pending_requests"] == []

    denied = _post(
        viewer,
        "/api/approve_device",
        "100.64.0.40",
        viewer_csrf,
        json={"request_id": "unknown"},
    )
    assert denied.status_code == 403

    store = app_module.get_access_control_store()
    device_id = approved.get_json()["approved_device"]["device_id"]
    assert store.get_device(device_id) is not None
    assert AccessControlStore(store.database_path).get_device(device_id) is not None


def test_multiple_viewers_share_current_detection_and_incident_history(
    clients, monkeypatch
):
    viewer_one, admin = clients
    viewer_two = app_module.app.test_client()
    request_one, _ = _request_viewer(viewer_one, "100.64.0.80", "Analyst one")
    request_two, _ = _request_viewer(viewer_two, "100.64.0.81", "Analyst two")
    _login_admin(admin, "100.64.0.82")
    admin_csrf = _csrf(admin, "100.64.0.82")
    for request_id in (request_one, request_two):
        response = _post(
            admin,
            "/api/approve_device",
            "100.64.0.82",
            admin_csrf,
            json={"request_id": request_id},
        )
        assert response.status_code == 200

    detection = {
        "source_type": "LIVE_CAPTURE",
        "source_ip": "100.64.0.80",
        "source_port": 50123,
        "destination_ip": "100.64.0.1",
        "destination_port": 5000,
        "protocol": 6,
        "source_host": "EXTERNAL:100.64.0.80",
        "target_service": "SERVICE:5000/6",
        "attack_type": "Exploits",
        "level": "Level 3 — High Risk",
        "flow_identity": "flow-one",
        "risk_score": 0.92,
        "summary": "Shared model detection",
    }
    import time as _time
    app_module.shared_state["evals"] = app_module._merge_shared_events(
        [], [detection], now=_time.time()
    )
    incident_id = app_module._persist_incident(
        {
            "timestamp": 1_000_000_000_000,
            "src_ip": "100.64.0.80",
            "dst_ip": "100.64.0.1",
            "src_port": 50123,
            "dst_port": 5000,
            "protocol": 6,
            "pkt_count": 8,
            "byte_count": 4096,
            "duration": 120,
            "xgb_prob": 0.92,
            "ae_score": 0.75,
            "fusion_score": 0.91,
            "source_type": "LIVE_CAPTURE",
        },
        detection,
        "Exploits",
    )
    monkeypatch.setattr(app_module, "init_engines", lambda: None)

    snapshots = [
        client.get("/api/stream_step", environ_base=_remote(ip)).get_json()
        for client, ip in (
            (viewer_one, "100.64.0.80"),
            (viewer_two, "100.64.0.81"),
            (viewer_one, "100.64.0.80"),
        )
    ]
    assert snapshots[0]["evals"] == snapshots[1]["evals"] == snapshots[2]["evals"]
    assert snapshots[0]["evals"][0]["level"] == "Level 3 — High Risk"
    assert viewer_one.get(
        "/api/testing/health", environ_base=_remote("100.64.0.80")
    ).status_code == 200

    incident_responses = [
        client.get("/api/incidents", environ_base=_remote(ip))
        for client, ip in (
            (viewer_one, "100.64.0.80"),
            (viewer_two, "100.64.0.81"),
        )
    ]
    assert all(response.status_code == 200 for response in incident_responses)
    assert incident_responses[0].get_json()["incidents"] == incident_responses[1].get_json()["incidents"]
    assert incident_responses[0].get_json()["incidents"][0]["incident_id"] == incident_id

    viewer_csrf = _csrf(viewer_one, "100.64.0.80")
    for path, payload in (
        ("/api/set_mode", {"mode": "offline"}),
        ("/api/capture", {"action": "stop"}),
        ("/api/testing/synthetic_flows", {"flows": []}),
        ("/api/execute_real_block", {"ip": "198.51.100.10"}),
        ("/api/unblock_ip", {"ip": "198.51.100.10"}),
    ):
        denied = _post(
            viewer_one,
            path,
            "100.64.0.80",
            viewer_csrf,
            json=payload,
        )
        assert denied.status_code == 403
    assert viewer_one.get(
        "/api/capture/interfaces", environ_base=_remote("100.64.0.80")
    ).status_code == 403


def test_admin_response_is_dry_run_audited_and_shared_with_viewers(
    clients, monkeypatch
):
    viewer, admin = clients
    request_id, _ = _request_viewer(viewer, "100.64.0.83")
    _login_admin(admin, "100.64.0.84")
    admin_csrf = _csrf(admin, "100.64.0.84")
    _post(
        admin,
        "/api/approve_device",
        "100.64.0.84",
        admin_csrf,
        json={"request_id": request_id},
    )
    incident_id = app_module._persist_incident(
        {
            "timestamp": 1_000_000_000_010,
            "src_ip": "198.51.100.20",
            "dst_ip": "203.0.113.20",
            "src_port": 45000,
            "dst_port": 443,
            "protocol": 6,
            "pkt_count": 10,
            "byte_count": 5000,
            "duration": 300,
            "xgb_prob": 0.9,
            "ae_score": 0.7,
            "fusion_score": 0.85,
            "source_type": "LIVE_CAPTURE",
        },
        {
            "source_type": "LIVE_CAPTURE",
            "level": "Level 3 — High Risk",
            "risk_score": 0.91,
            "xai_explanation": {
                "status": "test",
                "shap_available": True,
                "shap_status": "available",
                "shap_top_features": [["Flow Duration", 0.42]],
            },
        },
        "Exploits",
    )
    other_incident_id = app_module._persist_incident(
        {
            "timestamp": 1_000_000_000_011,
            "src_ip": "198.51.100.20",
            "dst_ip": "203.0.113.21",
            "src_port": 45001,
            "dst_port": 80,
            "protocol": 6,
            "pkt_count": 4,
            "byte_count": 512,
            "duration": 120,
            "xgb_prob": 0.4,
            "ae_score": 0.2,
            "fusion_score": 0.45,
            "source_type": "LIVE_CAPTURE",
        },
        {
            "source_type": "LIVE_CAPTURE",
            "level": "Level 2 — Suspicious / Emerging",
            "risk_score": 0.45,
        },
        "Unknown",
    )
    app_module.shared_state["evals"] = [{
        "source_ip": "198.51.100.20",
        "incident_id": incident_id,
        "level": "Level 3 — High Risk",
    }]
    monkeypatch.setattr(app_module, "init_engines", lambda: None)
    monkeypatch.setattr(
        app_module,
        "fw_executor",
        FirewallResponseExecutor(enable_real_blocking=False),
    )

    blocked = _post(
        admin,
        "/api/execute_real_block",
        "100.64.0.84",
        admin_csrf,
        json={"ip": "198.51.100.20", "incident_id": incident_id},
    )
    assert blocked.status_code == 200
    assert blocked.get_json()["status"] == "SIMULATED_BLOCK_RECORDED"
    assert blocked.get_json()["execution_mode"] == "SIMULATED_MEMORY_ONLY"
    assert blocked.get_json()["audit"]["audit_persisted"] is True
    actions = viewer.get(
        "/api/stream_step", environ_base=_remote("100.64.0.83")
    ).get_json()["response_actions"]
    assert actions[0]["action"] == "BLOCK"
    assert actions[0]["ip_address"] == "198.51.100.20"
    assert actions[0]["incident_id"] == incident_id
    assert actions[0]["success"] is True
    shared_events = viewer.get(
        "/api/stream_step", environ_base=_remote("100.64.0.83")
    ).get_json()["evals"]
    assert shared_events[0]["response_status"] == "SIMULATED_BLOCK_RECORDED"
    assert shared_events[0]["response_execution_mode"] == "SIMULATED_MEMORY_ONLY"
    persisted_actions = app_module.get_incident_database().query_response_actions()
    assert persisted_actions[0]["action"] == "BLOCK"
    assert persisted_actions[0]["execution_mode"] == "SIMULATED_MEMORY_ONLY"
    persisted_incident = app_module.get_incident_database().get_incident(incident_id)
    assert persisted_incident["response_status"] == "acknowledged"
    assert persisted_incident["response_action"] == "BLOCK:SIMULATED_BLOCK_RECORDED"
    assert app_module.get_incident_database().get_incident(
        other_incident_id
    )["response_status"] == "open"
    viewer_incidents = viewer.get(
        "/api/incidents", environ_base=_remote("100.64.0.83")
    ).get_json()["incidents"]
    viewer_incident = next(
        incident for incident in viewer_incidents
        if incident["incident_id"] == incident_id
    )
    assert viewer_incident["xai_explanation"]["shap_top_features"] == [
        ["Flow Duration", 0.42]
    ]


def test_admin_capture_controls_require_explicit_interface(clients, monkeypatch):
    admin, viewer = clients
    request_id, _ = _request_viewer(viewer, "100.64.0.85")
    _login_admin(admin, "100.64.0.86")
    admin_csrf = _csrf(admin, "100.64.0.86")
    _post(
        admin,
        "/api/approve_device",
        "100.64.0.86",
        admin_csrf,
        json={"request_id": request_id},
    )
    monkeypatch.setattr(app_module, "init_engines", lambda: None)
    monkeypatch.setattr(
        app_module,
        "get_capture_interfaces",
        lambda: [(0, "npcap-guid", "Npcap Loopback Adapter")],
    )
    capture_state = {
        "running": False,
        "selected_interface": None,
        "last_error": "",
    }

    def start_capture(iface):
        capture_state.update(running=True, selected_interface=iface)

    def stop_capture():
        capture_state["running"] = False

    monkeypatch.setattr(app_module, "start_capture", start_capture)
    monkeypatch.setattr(app_module, "stop_capture", stop_capture)
    monkeypatch.setattr(
        app_module,
        "get_capture_status",
        lambda: dict(capture_state),
    )
    interfaces = admin.get(
        "/api/capture/interfaces", environ_base=_remote("100.64.0.86")
    )
    assert interfaces.get_json()["interfaces"][0]["description"] == "Npcap Loopback Adapter"

    missing_interface = _post(
        admin,
        "/api/capture",
        "100.64.0.86",
        admin_csrf,
        json={"action": "start"},
    )
    assert missing_interface.status_code == 400
    started = _post(
        admin,
        "/api/capture",
        "100.64.0.86",
        admin_csrf,
        json={"action": "start", "interface": "Npcap Loopback Adapter"},
    )
    assert started.status_code == 200
    assert started.get_json()["capture"]["running"] is True
    assert started.get_json()["capture"]["selected_interface"] == "Npcap Loopback Adapter"
    stopped = _post(
        admin,
        "/api/capture",
        "100.64.0.86",
        admin_csrf,
        json={"action": "stop"},
    )
    assert stopped.status_code == 200
    assert stopped.get_json()["capture"]["running"] is False


def test_dashboard_event_retention_tracks_repeated_detections_by_severity():
    initial = [{
        "source_type": "LIVE_CAPTURE",
        "source_ip": "192.0.2.10",
        "source_port": 51000,
        "destination_ip": "192.0.2.20",
        "destination_port": 443,
        "protocol": 6,
        "level": "Level 3 — High Risk",
        "flow_identity": "flow-one",
        "event_id": "shared-id",
        "first_seen_at": 100,
        "last_seen_at": 100,
        "occurrences": 1,
    }]
    repeated = dict(initial[0], risk_score=0.95)
    updated = app_module._merge_shared_events(initial, [repeated], now=110)
    assert len(updated) == 1
    assert updated[0]["event_id"] == "shared-id"
    assert updated[0]["occurrences"] == 1
    assert updated[0]["first_seen_at"] == 100
    assert updated[0]["last_seen_at"] == 100
    next_flow = dict(repeated, flow_identity="flow-two")
    updated = app_module._merge_shared_events(updated, [next_flow], now=110)
    assert updated[0]["occurrences"] == 2
    assert updated[0]["last_seen_at"] == 110
    graph_nodes, graph_edges = app_module._merge_threat_graph_window(
        [], [], updated, "LIVE_CAPTURE"
    )
    assert {node["label"] for node in graph_nodes} == {
        "EXT:192.0.2.10",
        "SERVICE:443/6",
    }
    assert graph_edges[0]["risk"] == 0.95
    expired = app_module._merge_shared_events(updated, [], now=186)
    assert expired == []
    assert app_module._merge_threat_graph_window(
        [], [], expired, "LIVE_CAPTURE"
    ) == ([], [])


def test_admin_can_reject_and_revoke_viewer_devices(clients):
    viewer, admin = clients
    request_id, _ = _request_viewer(viewer, "100.64.0.42")
    _login_admin(admin, "100.64.0.43")
    admin_csrf = _csrf(admin, "100.64.0.43")

    rejected = _post(
        admin,
        "/api/reject_device",
        "100.64.0.43",
        admin_csrf,
        json={"request_id": request_id},
    )
    assert rejected.status_code == 200
    assert all(
        req["request_id"] != request_id
        for req in admin.get(
            "/api/device_requests", environ_base=_remote("100.64.0.43")
        ).get_json()["pending_requests"]
    )

    request_id, _ = _request_viewer(viewer, "100.64.0.42")
    approved = _post(
        admin,
        "/api/approve_device",
        "100.64.0.43",
        admin_csrf,
        json={"request_id": request_id},
    )
    device_id = approved.get_json()["approved_device"]["device_id"]
    revoked = _post(
        admin,
        "/api/revoke_device",
        "100.64.0.43",
        admin_csrf,
        json={"device_id": device_id},
    )
    assert revoked.status_code == 200
    assert viewer.get(
        "/api/auth/status", environ_base=_remote("100.64.0.42")
    ).get_json()["authenticated"] is False


def test_viewer_forget_device_revokes_its_persistent_approval(clients):
    viewer, admin = clients
    request_id, viewer_csrf = _request_viewer(viewer, "100.64.0.44")
    _login_admin(admin, "100.64.0.45")
    admin_csrf = _csrf(admin, "100.64.0.45")
    approved = _post(
        admin,
        "/api/approve_device",
        "100.64.0.45",
        admin_csrf,
        json={"request_id": request_id},
    ).get_json()["approved_device"]

    forgotten = _post(
        viewer,
        "/api/auth/logout",
        "100.64.0.44",
        viewer_csrf,
    )
    assert forgotten.status_code == 200
    assert app_module.get_access_control_store().get_device(
        approved["device_id"]
    ) is None
    assert viewer.get(
        "/api/auth/status", environ_base=_remote("100.64.0.44")
    ).get_json()["authenticated"] is False


def test_csrf_and_origin_are_required_for_mutations(clients):
    admin, _ = clients
    _login_admin(admin, "100.64.0.50")
    denied = admin.post(
        "/api/set_mode",
        json={"mode": "offline"},
        environ_base=_remote("100.64.0.50"),
    )
    assert denied.status_code == 403

    csrf = _csrf(admin, "100.64.0.50")
    cross_origin = _post(
        admin,
        "/api/set_mode",
        "100.64.0.50",
        csrf,
        json={"mode": "offline"},
        origin="https://attacker.example",
    )
    assert cross_origin.status_code == 403
    legacy_get = admin.get(
        "/api/set_mode?mode=offline",
        environ_base=_remote("100.64.0.50"),
    )
    assert legacy_get.status_code == 405


def test_approval_limit_is_four_active_viewer_devices(tmp_path):
    store = AccessControlStore(tmp_path / "device-limit.db")
    assert store.MAX_VIEWER_DEVICES == 4
    for index in range(store.MAX_VIEWER_DEVICES):
        store.approve(
            "device-token-{}".format(index),
            "100.64.0.{}".format(70 + index),
            "Viewer {}".format(index),
        )

    with pytest.raises(ValueError, match="maximum of four"):
        store.approve("fifth-device-token", "100.64.0.74", "Viewer 5")


def test_device_approval_expiration_and_revocation(tmp_path):
    store = AccessControlStore(tmp_path / "devices.db")
    approval = store.approve("opaque-device-token", "100.64.0.60", "Viewer", now=100)
    assert store.get_by_token("opaque-device-token", now=101) is not None
    assert store.get_by_token(
        "opaque-device-token",
        now=approval["expires_at"] + 1,
    ) is None

    approval = store.approve("another-device-token", "100.64.0.61", "Viewer", now=200)
    assert store.revoke(approval["device_id"]) is True
    assert store.get_by_token("another-device-token", now=201) is None
def test_export_report_is_admin_only(clients, monkeypatch):
    viewer, admin = clients

    request_id, _ = _request_viewer(
        viewer, "100.64.0.90", "Report viewer"
    )
    _login_admin(admin, "100.64.0.91")

    admin_csrf = _csrf(admin, "100.64.0.91")
    approved = _post(
        admin,
        "/api/approve_device",
        "100.64.0.91",
        admin_csrf,
        json={"request_id": request_id},
    )
    assert approved.status_code == 200

    monkeypatch.setattr(app_module, "init_engines", lambda: None)

    viewer_response = viewer.get(
        "/api/export_report",
        environ_base=_remote("100.64.0.90"),
    )
    assert viewer_response.status_code == 403

    admin_response = admin.get(
        "/api/export_report",
        environ_base=_remote("100.64.0.91"),
    )
    assert admin_response.status_code == 200
    assert admin_response.mimetype == "text/html"

def test_pipeline_diag_is_admin_only(clients, monkeypatch):
    viewer, admin = clients

    request_id, _ = _request_viewer(
        viewer, "100.64.0.92", "Diagnostic viewer"
    )
    _login_admin(admin, "100.64.0.93")

    admin_csrf = _csrf(admin, "100.64.0.93")
    approved = _post(
        admin,
        "/api/approve_device",
        "100.64.0.93",
        admin_csrf,
        json={"request_id": request_id},
    )
    assert approved.status_code == 200

    monkeypatch.setattr(app_module, "init_engines", lambda: None)

    viewer_response = viewer.get(
        "/api/pipeline_diag",
        environ_base=_remote("100.64.0.92"),
    )
    assert viewer_response.status_code == 403

    admin_response = admin.get(
        "/api/pipeline_diag",
        environ_base=_remote("100.64.0.93"),
    )
    assert admin_response.status_code == 200
    assert admin_response.is_json
    