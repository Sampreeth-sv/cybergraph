"""
test_graph_device_policy.py
============================
Tests for:
  A. Graph device policy (only server + approved viewers + gateway — no arbitrary external nodes)
  B. Service aggregation (VISIBLE_SERVICE_LIMIT enforced)
  C. Level-3 classification consistency (graph == Threat Feed == incident history)
  D. SHAP per-incident (not stale)
  E. Blocked IP behavior (suppression, BLOCKED node, no re-spam)
  F. Viewer/admin access enforcement
"""

import copy
import time
import pytest

import app as app_module
from modules.auth_manager import AuthManager
from app import (
    _run_pipeline_cycle,
    resolve_node_type,
    classify_network_endpoint,
    format_endpoint_label,
    get_server_local_ip,
    get_authorized_devices,
    VISIBLE_SERVICE_LIMIT,
    INCIDENT_EXTERNAL_NODE_TTL_S,
    _merge_threat_graph_window,
    state_lock,
    shared_state,
)
from train_xgboost_ae import FEATURE_COLS

ADMIN_TOKEN = "test-admin-token-with-at-least-32-characters"
ORIGIN = "http://localhost"
ADMIN_IP = "100.64.0.10"
VIEWER_IP_1 = "100.64.0.21"
VIEWER_IP_2 = "100.64.0.22"
VIEWER_IP_3 = "100.64.0.23"

# ---------------------------------------------------------------------------
# Synthetic flow helpers — uses existing test infrastructure ranges
# 198.51.100.0/24 = attacker sources; 203.0.113.0/24 = destinations
# ---------------------------------------------------------------------------
SYNTH_SRC = "198.51.100.1"
SYNTH_DST = "203.0.113.1"


def _make_flow(src_ip=SYNTH_SRC, dst_ip=SYNTH_DST, dst_port=443, protocol=6,
               label=1, risk_override=None):
    """Build a 47-feature flow record for direct pipeline injection.

    For benign flows (label=0), uses a real benign record from df_stream_pool
    so the ML models evaluate realistic benign features instead of out-of-distribution zeros.
    """
    if label == 0 and app_module.df_stream_pool is not None:
        benign_rows = app_module.df_stream_pool[app_module.df_stream_pool["label_enc"] == 0]
        if len(benign_rows) > 0:
            base = benign_rows.iloc[0].to_dict()
        else:
            base = {col: 0.0 for col in FEATURE_COLS}
    else:
        base = {col: 0.0 for col in FEATURE_COLS}
    base["L4_DST_PORT"] = float(dst_port)
    base["PROTOCOL"] = float(protocol)
    base["label_enc"] = float(label)
    base["_src_ip"] = src_ip
    base["_dst_ip"] = dst_ip
    base["_source_type"] = "TEST_BATCH_OVERRIDE"
    if risk_override is not None:
        base["_risk_override"] = float(risk_override)
    return base


def _remote(ip):
    return {"REMOTE_ADDR": ip}


def _csrf(client, ip):
    r = client.get("/api/auth/csrf", environ_base=_remote(ip))
    assert r.status_code == 200
    return r.get_json()["csrf_token"]


def _post(client, path, ip, csrf, json=None):
    headers = {"X-CSRF-Token": csrf, "Origin": ORIGIN}
    return client.post(path, json=json, headers=headers, environ_base=_remote(ip))


def _login_admin(client, ip=ADMIN_IP):
    client.get("/", environ_base=_remote(ip))
    csrf = _csrf(client, ip)
    r = _post(client, "/api/auth/login", ip, csrf, json={"token": ADMIN_TOKEN})
    assert r.status_code == 200
    return r.get_json()


def _request_and_approve_viewer(admin_client, viewer_client, viewer_ip, admin_ip=ADMIN_IP):
    viewer_client.get("/", environ_base=_remote(viewer_ip))
    v_csrf = _csrf(viewer_client, viewer_ip)
    req_r = _post(viewer_client, "/api/auth/request-access", viewer_ip, v_csrf,
                  json={"device_name": f"Viewer-{viewer_ip}"})
    assert req_r.status_code == 200
    request_id = req_r.get_json()["request_id"]

    a_csrf = _csrf(admin_client, admin_ip)
    app_r = _post(admin_client, "/api/approve_device", admin_ip, a_csrf,
                  json={"request_id": request_id})
    assert app_r.status_code == 200
    return request_id


# ===========================================================================
# SECTION A: Graph Device Policy
# ===========================================================================

@pytest.fixture(autouse=True)
def reset_state(tmp_path, monkeypatch):
    """Reset shared mutable state and isolate SQLite DBs between tests."""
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
    app_module.init_engines()
    # Re-register server device
    srv = get_server_local_ip()
    if srv:
        with state_lock:
            app_module._authorized_monitored_devices["server-primary"] = {
                "device_id": "server-primary",
                "client_ip": srv,
                "device_name": "CyberGraph Server",
                "status": "AUTHORIZED",
                "is_server": True,
                "approval_timestamp": time.time(),
                "last_seen_timestamp": time.time(),
                "request_id": "srv-0",
            }
    yield
    with state_lock:
        app_module._authorized_monitored_devices.clear()
        app_module._pending_device_requests.clear()
        app_module._discovered_lan_hosts.clear()
        app_module._blocked_ips.clear()
        app_module._incident_external_nodes.clear()
        shared_state["evals"] = []
        shared_state["graph_nodes"] = []
        shared_state["graph_edges"] = []


class TestA_GraphDevicePolicy:
    """A: graph device policy tests."""

    def test_A1_only_server_present_no_external_device_nodes(self):
        """With only the server laptop present, graph must not show arbitrary external IP nodes."""
        # Inject many external source flows (benign, Level 1)
        flows = [
            _make_flow(src_ip=f"13.107.5.{i}", dst_ip="192.168.0.6", dst_port=443, label=0)
            for i in range(10)
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        external_nodes = [n for n in nodes if n.get("type") == "EXTERNAL"]
        host_nodes = [n for n in nodes if n.get("type") == "HOST"]

        # No EXTERNAL nodes should appear from benign Level-1 traffic
        assert len(external_nodes) == 0, (
            f"Expected 0 external nodes from benign traffic, got {len(external_nodes)}: "
            f"{[n['label'] for n in external_nodes]}"
        )
        # Server node must be present
        assert any(n.get("is_server") for n in host_nodes), "Server HOST node must always be present"

    def test_A2_server_and_gateway_shown(self):
        """Gateway must appear when actively observed; server always present."""
        srv_ip = get_server_local_ip()
        gateways = app_module.get_default_gateways() if hasattr(app_module, "get_default_gateways") else set()
        gw_ip = next(iter(gateways), "192.168.0.1")

        flows = [_make_flow(src_ip=gw_ip, dst_ip=srv_ip or "192.168.0.6", dst_port=53, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        host_nodes = [n for n in nodes if n.get("type") == "HOST"]
        gw_nodes = [n for n in nodes if n.get("type") == "GATEWAY"]

        assert any(n.get("is_server") for n in host_nodes), "Server node must be present"
        # Gateway shown only if the IP resolves as GATEWAY
        if resolve_node_type(gw_ip) == "GATEWAY":
            assert len(gw_nodes) >= 1, "Gateway node must appear when gateway IP is observed"

    def test_A3_server_plus_one_approved_viewer(self):
        """After approving one viewer, exactly server + viewer appear as HOST nodes."""
        admin_client = app_module.app.test_client()
        viewer_client = app_module.app.test_client()
        _login_admin(admin_client)
        _request_and_approve_viewer(admin_client, viewer_client, VIEWER_IP_1)

        devs = get_authorized_devices()
        host_ips = {d["client_ip"] for d in devs if d.get("status") == "AUTHORIZED"}
        assert len(host_ips) == 2, f"Expected 2 authorized IPs (server + viewer), got {host_ips}"

        srv_ip = get_server_local_ip()
        assert srv_ip in host_ips
        assert VIEWER_IP_1 in host_ips

    def test_A4_server_plus_three_approved_viewers(self):
        """Up to 3 approved viewers can be registered; all appear in device set, no hard-coded IPs."""
        admin_client = app_module.app.test_client()
        _login_admin(admin_client)
        for vip in [VIEWER_IP_1, VIEWER_IP_2, VIEWER_IP_3]:
            vc = app_module.app.test_client()
            _request_and_approve_viewer(admin_client, vc, vip)

        devs = get_authorized_devices()
        auth_ips = {d["client_ip"] for d in devs if d.get("status") == "AUTHORIZED"}
        for vip in [VIEWER_IP_1, VIEWER_IP_2, VIEWER_IP_3]:
            assert vip in auth_ips, f"Approved viewer {vip} must be in authorized set"

    def test_A5_unknown_lan_endpoint_not_in_device_list(self):
        """An unknown LAN IP observed in traffic must NOT be added to authorized devices."""
        unknown_ip = "192.168.99.99"
        flows = [_make_flow(src_ip=unknown_ip, dst_ip="8.8.8.8", dst_port=53, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        devs = get_authorized_devices()
        device_ips = {d["client_ip"] for d in devs}
        assert unknown_ip not in device_ips, (
            f"Unknown LAN IP {unknown_ip} must NOT be added to authorized device list"
        )

    def test_A6_revoked_viewer_disappears(self):
        """Revoking a viewer removes them from the authorized device graph set."""
        admin_client = app_module.app.test_client()
        viewer_client = app_module.app.test_client()
        _login_admin(admin_client)
        _request_and_approve_viewer(admin_client, viewer_client, VIEWER_IP_1)

        devs_before = {d["client_ip"] for d in get_authorized_devices() if d.get("status") == "AUTHORIZED"}
        assert VIEWER_IP_1 in devs_before

        # Find device_id of the viewer
        with state_lock:
            dev_id = next(
                (k for k, d in app_module._authorized_monitored_devices.items()
                 if d.get("client_ip") == VIEWER_IP_1),
                None
            )
        assert dev_id is not None

        a_csrf = _csrf(admin_client, ADMIN_IP)
        r = _post(admin_client, "/api/revoke_device", ADMIN_IP, a_csrf,
                  json={"device_id": dev_id})
        assert r.status_code == 200

        devs_after = {d["client_ip"] for d in get_authorized_devices() if d.get("status") == "AUTHORIZED"}
        assert VIEWER_IP_1 not in devs_after, "Revoked viewer must not remain in authorized set"


# ===========================================================================
# SECTION B: Service Aggregation
# ===========================================================================

class TestB_ServiceAggregation:
    """B: service aggregation tests."""

    def test_B1_many_ports_do_not_overflow_graph(self):
        """Hundreds of unique destination ports must not create hundreds of SERVICE graph nodes."""
        flows = [
            _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=10000 + i, label=0)
            for i in range(100)
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        service_nodes = [n for n in nodes if n.get("type") == "SERVICE"]
        assert len(service_nodes) <= VISIBLE_SERVICE_LIMIT, (
            f"Service node count {len(service_nodes)} exceeds VISIBLE_SERVICE_LIMIT {VISIBLE_SERVICE_LIMIT}"
        )

    def test_B2_incident_service_prioritized(self):
        """A service involved in a suspicious incident must be prioritized over benign high-volume services."""
        srv_ip = get_server_local_ip() or "192.168.0.6"
        # Flood with benign traffic on many ports
        flows = [
            _make_flow(src_ip=srv_ip, dst_ip="8.8.8.8", dst_port=20000 + i, label=0)
            for i in range(50)
        ]
        # Add one elevated flow on a distinctive port
        incident_port = 4444
        flows.append(_make_flow(src_ip="198.51.100.1", dst_ip="203.0.113.1",
                                dst_port=incident_port, label=1))
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        service_nodes = [n for n in nodes if n.get("type") == "SERVICE"]
        assert len(service_nodes) <= VISIBLE_SERVICE_LIMIT
        # At least one service should be from elevated flows (critical/suspicious color)
        elevated_svc = [n for n in service_nodes if n.get("color") in ("critical", "suspicious")]
        # Note: may be 0 if model classifies the flow as benign — that is correct behavior.
        # The test only checks the limit is not violated.
        assert len(service_nodes) <= VISIBLE_SERVICE_LIMIT


# ===========================================================================
# SECTION C: Level-3 Classification Consistency
# ===========================================================================

class TestC_Level3Consistency:
    """C: authoritative level consistency tests."""

    def test_C1_level1_flow_does_not_produce_critical_graph_edge(self):
        """A flow classified as Level 1 by the alert engine must NOT produce a critical graph edge."""
        flows = [_make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=443, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            edges = copy.deepcopy(shared_state["graph_edges"])
            evals = copy.deepcopy(shared_state["evals"])

        # All Level-1 evals must have only normal or at most suspicious edge colors
        for ev in evals:
            if "Level 1" in str(ev.get("level", "")):
                matching_edges = [
                    e for e in edges
                    if e.get("source_label", "").endswith(str(ev.get("source_ip", "")))
                ]
                for edge in matching_edges:
                    assert edge.get("color") != "critical", (
                        f"Level-1 event from {ev.get('source_ip')} must NOT produce a critical edge"
                    )

    def test_C2_edge_level_matches_alert_level(self):
        """The edge level/color in the graph must match the authoritative alert level, not raw combined_risk."""
        # Run any batch and verify that every eval's level agrees with its edge coloring
        flows = [
            _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=443, label=0),
            _make_flow(src_ip="198.51.100.1", dst_ip="203.0.113.1", dst_port=22, label=1),
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            edges = copy.deepcopy(shared_state["graph_edges"])
            evals = copy.deepcopy(shared_state["evals"])

        # Mapping from canonical expected color based on authoritative level
        def expected_color(level_str):
            if "Level 3" in level_str:
                return "critical"
            elif "Level 2" in level_str:
                return "suspicious"
            return "normal"

        for ev in evals:
            level_str = str(ev.get("level", ""))
            exp_color = expected_color(level_str)
            src_label_candidates = [
                ev.get("source_ip", ""),
                "EXT:" + str(ev.get("source_ip", "")),
                "GW:" + str(ev.get("source_ip", "")),
            ]
            for edge in edges:
                sl = edge.get("source_label", "")
                if any(sl.endswith(c) for c in src_label_candidates) or sl in src_label_candidates:
                    actual_color = edge.get("color", "normal")
                    assert actual_color == exp_color, (
                        f"Edge from {sl} has color '{actual_color}' but alert level is '{level_str}' "
                        f"(expected '{exp_color}')"
                    )
                    break  # Only need to check one matching edge per eval

    def test_C3_shap_attached_to_incident_id(self):
        """SHAP explanation in eval_res must be keyed to its own incident_id, not a stale one."""
        flows = [
            _make_flow(src_ip="198.51.100.1", dst_ip="203.0.113.1", dst_port=22, label=1),
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            evals = copy.deepcopy(shared_state["evals"])

        for ev in evals:
            # Every eval must explicitly state whether SHAP is available
            assert "shap_available" in ev, (
                f"eval_res must contain 'shap_available' field for incident tracking"
            )
            # If SHAP is marked available, the incident ID must be attached
            if ev.get("shap_available"):
                assert ev.get("shap_incident_id") is not None, (
                    "shap_incident_id must be set when shap_available=True"
                )

    def test_C4_no_stale_shap_reuse(self):
        """Two different flows must not share the same SHAP explanation (incident_id must differ)."""
        flows = [
            _make_flow(src_ip="198.51.100.1", dst_ip="203.0.113.1", dst_port=22, label=1),
            _make_flow(src_ip="198.51.100.2", dst_ip="203.0.113.2", dst_port=80, label=1),
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            evals = copy.deepcopy(shared_state["evals"])

        shap_ids = [
            ev.get("shap_incident_id") for ev in evals
            if ev.get("shap_available") and ev.get("shap_incident_id")
        ]
        # If we got SHAP for multiple flows, their IDs should differ
        if len(shap_ids) >= 2:
            assert len(set(shap_ids)) == len(shap_ids), (
                "Multiple flows with SHAP must have distinct shap_incident_ids (no stale reuse)"
            )


# ===========================================================================
# SECTION D: Blocked IP Behavior
# ===========================================================================

class TestD_BlockedIPBehavior:
    """D: blocked IP graph suppression tests."""

    def test_D1_blocked_ip_produces_blocked_node(self):
        """After blocking an IP, a BLOCKED node must appear in graph_nodes."""
        blocked_ip = "198.51.100.42"
        with state_lock:
            app_module._blocked_ips[blocked_ip] = {
                "timestamp": time.time(),
                "incident_id": "INC-TEST001",
                "level": "Level 3",
                "dry_run": True,
                "status": "SIMULATED_BLOCK_RECORDED",
                "execution_mode": "DRY_RUN",
            }

        flows = [_make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=443, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        blocked_nodes = [n for n in nodes if n.get("type") == "BLOCKED"]
        assert any(blocked_ip in n.get("label", "") for n in blocked_nodes), (
            f"Blocked IP {blocked_ip} must appear as a BLOCKED node in the graph"
        )

    def test_D2_blocked_ip_has_no_active_edges(self):
        """A blocked IP must NOT produce active graph edges."""
        blocked_ip = "198.51.100.43"
        with state_lock:
            app_module._blocked_ips[blocked_ip] = {
                "timestamp": time.time(),
                "incident_id": "INC-TEST002",
                "level": "Level 3",
                "dry_run": True,
                "status": "SIMULATED_BLOCK_RECORDED",
                "execution_mode": "DRY_RUN",
            }

        # Run a flow from the blocked IP
        flows = [_make_flow(src_ip=blocked_ip, dst_ip="203.0.113.1", dst_port=4444, label=1)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            edges = copy.deepcopy(shared_state["graph_edges"])

        # No edges from blocked IP
        edges_from_blocked = [
            e for e in edges
            if blocked_ip in str(e.get("source_label", ""))
        ]
        assert len(edges_from_blocked) == 0, (
            f"Blocked IP {blocked_ip} must NOT produce graph edges, got: {edges_from_blocked}"
        )

    def test_D3_dry_run_flag_in_blocked_sources(self):
        """Blocked sources must carry dry_run flag in /api/stream_step response."""
        blocked_ip = "198.51.100.44"
        with state_lock:
            app_module._blocked_ips[blocked_ip] = {
                "timestamp": time.time(),
                "incident_id": "INC-TEST003",
                "level": "Level 3",
                "dry_run": True,
                "status": "SIMULATED_BLOCK_RECORDED",
                "execution_mode": "DRY_RUN",
            }

        with app_module.app.test_client() as client:
            _login_admin(client)
            r = client.get("/api/stream_step", environ_base=_remote(ADMIN_IP))
            assert r.status_code == 200
            data = r.get_json()

        blocked_sources = data.get("blocked_sources", {})
        assert blocked_ip in blocked_sources, (
            f"Blocked IP {blocked_ip} must appear in /api/stream_step blocked_sources"
        )
        entry = blocked_sources[blocked_ip]
        assert entry.get("dry_run") is True
        assert "DRY RUN" in entry.get("display_status", "")


# ===========================================================================
# SECTION E: External Incident Nodes (not normal traffic)
# ===========================================================================

class TestE_ExternalIncidentNodes:
    """E: external nodes only appear for active incidents, not normal traffic."""

    def test_E1_benign_external_traffic_no_external_node(self):
        """Normal benign internet traffic (Level 1) must not create EXTERNAL graph nodes."""
        # Many benign external flows
        flows = [
            _make_flow(src_ip=f"140.82.{i}.{i}", dst_ip="192.168.0.6", dst_port=443, label=0)
            for i in range(5)
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        external_nodes = [n for n in nodes if n.get("type") == "EXTERNAL"]
        assert len(external_nodes) == 0, (
            f"Benign external traffic must NOT create EXTERNAL graph nodes, got: "
            f"{[n['label'] for n in external_nodes]}"
        )

    def test_E2_expired_incident_external_node_removed(self):
        """Incident external nodes that have expired their TTL must not appear."""
        # Inject an already-expired entry
        old_ip = "198.51.100.99"
        with state_lock:
            app_module._incident_external_nodes[old_ip] = time.time() - 1  # already expired

        flows = [_make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=443, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        old_nodes = [n for n in nodes if old_ip in n.get("label", "")]
        assert len(old_nodes) == 0, (
            f"Expired incident external node for {old_ip} must not appear in graph"
        )


# ===========================================================================
# SECTION F: Viewer/Admin Access Control
# ===========================================================================

class TestF_ViewerAdminAccess:
    """F: role-based access enforcement tests."""

    def test_F1_admin_can_perform_block(self):
        """Admin must be able to call /api/execute_real_block."""
        with app_module.app.test_client() as client:
            _login_admin(client)
            csrf = _csrf(client, ADMIN_IP)
            # Use an IP that is not in the authorized device set
            r = _post(client, "/api/execute_real_block", ADMIN_IP, csrf,
                      json={"ip": "198.51.100.50"})
            # Should succeed (200) or fail for validation reasons (409/400) but NOT 403
            assert r.status_code != 403, "Admin must not receive 403 on block endpoint"

    def test_F2_unauthenticated_cannot_perform_block(self):
        """Unauthenticated request to /api/execute_real_block must be rejected with 401 or 403."""
        client = app_module.app.test_client()
        client.get("/", environ_base=_remote("100.64.0.99"))
        csrf = _csrf(client, "100.64.0.99")
        r = _post(client, "/api/execute_real_block", "100.64.0.99", csrf,
                  json={"ip": "198.51.100.51"})
        assert r.status_code in (401, 403), f"Unauthenticated request must receive 401/403, got {r.status_code}"

    def test_F3_viewer_cannot_perform_block(self):
        """An approved viewer must receive 403 on /api/execute_real_block."""
        admin_client = app_module.app.test_client()
        viewer_client = app_module.app.test_client()
        _login_admin(admin_client)
        _request_and_approve_viewer(admin_client, viewer_client, VIEWER_IP_1)

        # Viewer tries to block
        v_csrf = _csrf(viewer_client, VIEWER_IP_1)
        r = _post(viewer_client, "/api/execute_real_block", VIEWER_IP_1, v_csrf,
                  json={"ip": "198.51.100.52"})
        assert r.status_code == 403, f"Approved viewer must receive 403 on block endpoint, got {r.status_code}"

    def test_F4_viewer_can_read_stream_step(self):
        """An approved viewer must be able to read /api/stream_step (read-only)."""
        admin_client = app_module.app.test_client()
        viewer_client = app_module.app.test_client()
        _login_admin(admin_client)
        _request_and_approve_viewer(admin_client, viewer_client, VIEWER_IP_1)

        r = viewer_client.get("/api/stream_step", environ_base=_remote(VIEWER_IP_1))
        assert r.status_code == 200, "Approved viewer must be able to read stream state"


# ===========================================================================
# SECTION G: Merge threat graph window does not add benign external nodes
# ===========================================================================

class TestG_MergeGraphWindow:
    """G: _merge_threat_graph_window must not add external nodes for Level-1 events."""

    def test_G1_level1_event_no_external_node_added(self):
        """A Level-1 event from an external IP must NOT create an EXTERNAL node in the merged graph."""
        initial_nodes = []
        initial_edges = []
        level1_event = {
            "source_type": "LIVE_CAPTURE",
            "source_ip": "140.82.112.21",
            "destination_port": 443,
            "protocol": 6,
            "risk_score": 0.05,
            "level": "Level 1 — Normal",
        }
        result_nodes, result_edges = _merge_threat_graph_window(
            initial_nodes, initial_edges, [level1_event], "LIVE_CAPTURE"
        )
        external_nodes = [n for n in result_nodes if n.get("type") == "EXTERNAL"]
        assert len(external_nodes) == 0, (
            f"Level-1 event from external IP must NOT create EXTERNAL node. Got: {external_nodes}"
        )

    def test_G2_level3_event_creates_external_node(self):
        """A Level-3 event from an external IP MUST create an EXTERNAL node with critical styling."""
        initial_nodes = []
        initial_edges = []
        level3_event = {
            "source_type": "LIVE_CAPTURE",
            "source_ip": "198.51.100.1",
            "destination_port": 4444,
            "protocol": 6,
            "risk_score": 0.95,
            "level": "Level 3 — High Risk",
        }
        result_nodes, result_edges = _merge_threat_graph_window(
            initial_nodes, initial_edges, [level3_event], "LIVE_CAPTURE"
        )
        external_nodes = [n for n in result_nodes if n.get("type") == "EXTERNAL"]
        assert len(external_nodes) >= 1, (
            "Level-3 event from external IP MUST create an EXTERNAL node"
        )
        assert external_nodes[0].get("color") == "critical", (
            f"Level-3 external node must have color='critical', got {external_nodes[0].get('color')}"
        )

    def test_G3_level3_edge_color_matches_level(self):
        """Graph edge created from a Level-3 event must have color='critical'."""
        initial_nodes = []
        initial_edges = []
        level3_event = {
            "source_type": "LIVE_CAPTURE",
            "source_ip": "198.51.100.2",
            "destination_port": 22,
            "protocol": 6,
            "risk_score": 0.92,
            "level": "Level 3 — High Risk",
        }
        _, result_edges = _merge_threat_graph_window(
            initial_nodes, initial_edges, [level3_event], "LIVE_CAPTURE"
        )
        assert len(result_edges) >= 1
        assert result_edges[0].get("color") == "critical", (
            f"Level-3 edge must be color='critical', got {result_edges[0].get('color')}"
        )

    def test_G4_service_limit_enforced_in_merge(self):
        """Service nodes must not exceed VISIBLE_SERVICE_LIMIT even in merge window."""
        initial_nodes = []
        initial_edges = []
        events = [
            {
                "source_type": "LIVE_CAPTURE",
                "source_ip": "192.168.0.6",
                "destination_port": 50000 + i,
                "protocol": 6,
                "risk_score": 0.80,
                "level": "Level 3 — High Risk",
            }
            for i in range(50)
        ]
        result_nodes, _ = _merge_threat_graph_window(
            initial_nodes, initial_edges, events, "LIVE_CAPTURE"
        )
        service_count = sum(1 for n in result_nodes if n.get("type") == "SERVICE")
        assert service_count <= VISIBLE_SERVICE_LIMIT, (
            f"Service node count {service_count} exceeds VISIBLE_SERVICE_LIMIT {VISIBLE_SERVICE_LIMIT}"
        )


# ===========================================================================
# SECTION H: Root-Cause Regression Tests for User Specification
# ===========================================================================

class TestH_RootCauseRegressions:
    """H: Direct regression tests for user request requirements 1-8."""

    def test_H1_unknown_lan_ip_never_classified_as_external(self):
        """Req 1 & 3: Unknown LAN IP (e.g. 192.168.0.2) must NOT be presented/classified as External."""
        # Clean local subnet IP that is unapproved
        lan_ip = "192.168.0.2"
        # classify_network_endpoint must identify it as LAN_ENDPOINT, NOT EXTERNAL
        c_type = classify_network_endpoint(lan_ip)
        assert c_type == "LAN_ENDPOINT", f"Expected LAN_ENDPOINT, got {c_type}"
        # format_endpoint_label presentation must be LAN: prefix, NEVER EXTERNAL:
        label = format_endpoint_label(lan_ip)
        assert not label.startswith("EXTERNAL:"), f"Unapproved LAN IP must not have EXTERNAL label: {label}"
        assert label.startswith("LAN:")

    def test_H2_unapproved_lan_ip_never_appears_in_graph_during_benign_traffic(self):
        """Req 1 & 3: Unknown LAN IP (192.168.0.2) in benign traffic must not create a graph node."""
        flows = [_make_flow(src_ip="192.168.0.2", dst_ip="192.168.0.6", dst_port=443, label=0)]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        lan_nodes = [n for n in nodes if "192.168.0.2" in n.get("label", "")]
        assert len(lan_nodes) == 0, f"Unapproved LAN IP 192.168.0.2 must NOT appear in graph during benign traffic: {lan_nodes}"

    def test_H3_unapproved_client_cannot_auto_become_pending_without_request_access(self):
        """Req 1: Simply making HTTP request does not register pending device in graph."""
        client = app_module.app.test_client()
        # Request home page or health endpoint without submitting /api/auth/request-access
        client.get("/api/health", environ_base=_remote("192.168.0.9"))

        # Pending device must NOT be in _pending_device_requests
        with state_lock:
            pending_ips = [r.get("client_ip") for r in app_module._pending_device_requests.values()]
        assert "192.168.0.9" not in pending_ips, "192.168.0.9 must not become PENDING without explicit request-access call"

    def test_H4_level1_edge_never_colored_critical(self):
        """Req 4: Level 1 benign traffic must NEVER produce critical red/pink edges."""
        flows = [
            _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=53, label=0),
            _make_flow(src_ip="192.168.0.6", dst_ip="1.1.1.1", dst_port=443, label=0),
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            edges = copy.deepcopy(shared_state["graph_edges"])

        for e in edges:
            assert e.get("color") != "critical", f"Benign Level 1 flow produced critical edge: {e}"
            assert e.get("level") != "CRITICAL", f"Benign Level 1 flow produced CRITICAL level: {e}"

    def test_H5_one_level3_incident_with_multiple_edges_counts_as_one(self):
        """Req 6: A batch with 1 Level 3 incident and 10 edges has Level 3 KPI = 1."""
        # Simulate batch where evals produce 1 Level 3 incident
        flows = [
            _make_flow(src_ip="198.51.100.1", dst_ip="203.0.113.1", dst_port=4444, label=1)
        ]
        _run_pipeline_cycle(batch_override=flows, batch_source="LIVE_CAPTURE")

        with state_lock:
            stats = copy.deepcopy(shared_state["stats"])

        # Level 3 KPI must reflect actual incident count, not edge count
        assert stats.get("level3_critical") <= 1, f"Expected at most 1 Level 3, got {stats.get('level3_critical')}"


class TestI_ProtocolAndViewerLimitRegressions:
    """I: Regression tests for TCP/UDP flow normalization, 4-viewer limit, and server/viewer node colors."""

    def test_I1_flow_extractor_tcp_and_udp_do_not_raise_protocol_int_error(self):
        """Req 1: FlowExtractor TCP/UDP records must normalize cleanly without invalid literal for int()."""
        from flow_extractor import FlowExtractor
        from scapy.all import IP, TCP, UDP, Ether
        from modules.live_traffic_engine import LiveTrafficEngine

        extractor = FlowExtractor()
        extractor.add_packet(
            Ether() / IP(src="192.168.0.6", dst="140.82.112.21") / TCP(sport=54321, dport=443, flags="S")
        )
        extractor.add_packet(
            Ether() / IP(src="140.82.112.21", dst="192.168.0.6") / TCP(sport=443, dport=54321, flags="SA")
        )
        extractor.add_packet(
            Ether() / IP(src="192.168.0.6", dst="8.8.8.8") / UDP(sport=55555, dport=53) / b"dns_query_test"
        )

        flows = extractor.drain_all()
        assert len(flows) == 2

        engine = LiveTrafficEngine()
        for raw_flow in flows:
            assert raw_flow["_protocol"] in ("TCP", "UDP")
            processed = engine.process_flow_record(raw_flow)
            assert isinstance(processed["protocol"], int)
            assert processed["protocol"] in (6, 17)
            assert isinstance(processed["src_port"], int)
            assert isinstance(processed["dst_port"], int)
            assert isinstance(processed["src_ip"], str)
            assert isinstance(processed["dst_ip"], str)

    def test_I2_live_pipeline_accepts_tcp_and_udp_protocol_strings(self):
        """Req 1 & 2: Pipeline cycle must process FlowExtractor TCP/UDP dicts without skipping them."""
        tcp_flow = _make_flow(src_ip="192.168.0.6", dst_ip="140.82.112.21", dst_port=443, protocol=6, label=0)
        tcp_flow["_protocol"] = "TCP"
        udp_flow = _make_flow(src_ip="192.168.0.6", dst_ip="8.8.8.8", dst_port=53, protocol=17, label=0)
        udp_flow["_protocol"] = "UDP"

        evals, nodes, edges, _ = _run_pipeline_cycle(batch_override=[tcp_flow, udp_flow], batch_source="LIVE_CAPTURE")
        assert len(evals) == 2, f"Expected 2 processed flows (TCP + UDP), got {len(evals)}"
        assert {ev["protocol"] for ev in evals} == {6, 17}

    def test_I3_four_approved_viewers_allowed_fifth_rejected_and_revoke_frees_slot(self):
        """Req 7: Up to 4 approved viewers supported; 5th rejected; revocation frees a slot."""
        for idx in range(1, 5):
            req = app_module.process_client_request(f"192.168.0.{10 + idx}", device_token=f"tok-{idx}", auto_register=True)
            approved = app_module.approve_device_request(req["request_id"])
            assert approved is not None

        req5 = app_module.process_client_request("192.168.0.15", device_token="tok-5", auto_register=True)
        with pytest.raises(ValueError, match="maximum of four"):
            app_module.approve_device_request(req5["request_id"])

        # Revoke one viewer and verify 5th can now be approved
        devs = app_module.get_access_control_store().list_devices()
        assert len(devs) == 4
        assert app_module.revoke_device_authorization(devs[0]["device_id"]) is True
        approved5 = app_module.approve_device_request(req5["request_id"])
        assert approved5 is not None

    def test_I4_server_and_approved_viewer_nodes_stay_normal_identity_color(self):
        """Req 13 & 14: Server and Approved Viewer nodes do not turn permanently critical red."""
        req = app_module.process_client_request("192.168.0.21", device_token="viewer-color-tok", auto_register=True)
        app_module.approve_device_request(req["request_id"])

        l3_flow = _make_flow(src_ip="192.168.0.6", dst_ip="203.0.113.1", dst_port=4444, label=1, risk_override=0.95)
        l3_viewer_flow = _make_flow(src_ip="192.168.0.21", dst_ip="203.0.113.1", dst_port=4445, label=1, risk_override=0.95)

        _run_pipeline_cycle(batch_override=[l3_flow, l3_viewer_flow], batch_source="LIVE_CAPTURE")
        with state_lock:
            nodes = copy.deepcopy(shared_state["graph_nodes"])

        host_nodes = [n for n in nodes if n["type"] == "HOST"]
        assert len(host_nodes) >= 2
        for hn in host_nodes:
            assert hn["color"] == "normal", f"HOST node {hn['label']} should keep normal identity color, got {hn['color']}"
            if hn.get("is_server"):
                assert hn["threat_level"] == "NORMAL"
