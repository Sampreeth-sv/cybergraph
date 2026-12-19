"""
routes/stream_routes.py
=======================
Modular Flask Blueprint for Live Traffic Ingestion, Graph State Stream, and MITRE Mapping.
"""

import copy
import logging
from flask import Blueprint, request, jsonify, make_response
from modules.auth_manager import (
    verify_csrf_protection,
    verify_admin_request,
    verify_read_viewer_access,
)
from training.train_xgboost_ae import FEATURE_COLS

logger = logging.getLogger(__name__)

stream_bp = Blueprint("stream_bp", __name__)


def _get_app_context():
    import sys
    if "__main__" in sys.modules and hasattr(sys.modules["__main__"], "mitre_mapper"):
        return sys.modules["__main__"]
    import app as main_app
    return main_app


@stream_bp.route("/api/stream_step", methods=["GET"])
def stream_step():
    """Returns a read-only snapshot of the shared server state (Viewer Access Protected, ETag cached)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if not verify_read_viewer_access(main_app.is_device_token_authorized):
        return jsonify({"status": "ERROR", "message": "Unauthorized: Viewer access required"}), 401
    with main_app.state_lock:
        ver = main_app.shared_state.get("state_version", 0)
        etag = f'W/"cg-v{ver}"'
        if request.headers.get("If-None-Match") == etag:
            return ("", 304, {"ETag": etag, "Cache-Control": "no-cache"})
        snapshot = copy.deepcopy(main_app.shared_state)
    resp = make_response(jsonify(snapshot))
    resp.headers["ETag"] = etag
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@stream_bp.route("/api/stream_events", methods=["GET"])
def stream_events():
    """Server-Sent Events (SSE) stream providing real-time push updates (Viewer Access Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if hasattr(main_app, "_stream_events_impl"):
        return main_app._stream_events_impl()
    return main_app.stream_events()


@stream_bp.route("/api/pipeline_diag", methods=["GET"])
def pipeline_diag():
    """Returns the last processed live flows with diagnostic breakdown (Viewer Access Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if not verify_read_viewer_access(main_app.is_device_token_authorized):
        return jsonify({"status": "ERROR", "message": "Unauthorized: Viewer access required"}), 401
    from modules.live_traffic_engine import get_diag_flows_snapshot
    flows = get_diag_flows_snapshot()
    return jsonify({
        "description": "Last live flows processed through the ML pipeline",
        "flows": flows,
        "flow_count": len(flows),
    })


@stream_bp.route("/api/pipeline_explain", methods=["GET"])
def pipeline_explain():
    """Returns the last flow's pipeline step breakdown and SHAP explanation (Viewer Access Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if not verify_read_viewer_access(main_app.is_device_token_authorized):
        return jsonify({"status": "ERROR", "message": "Unauthorized: Viewer access required"}), 401

    state = dict(main_app._last_pipeline_state)
    explain_state = dict(main_app._last_explain_state)

    xai_report = None
    if explain_state and "raw_feat_1d" in explain_state:
        try:
            xai_report = main_app.xai_engine.explain_flow_edge(
                edge_attr=explain_state["edge_attr"],
                risk_score=explain_state["risk_score"],
                source_host=explain_state["source_host"],
                target_service=explain_state["target_service"],
                raw_feat_1d=explain_state["raw_feat_1d"],
                xgb_model=explain_state["xgb_model"],
                feature_cols=FEATURE_COLS,
            )
        except Exception:
            pass

    mitre_explanations = []
    if state.get("mitre_mappings_count", 0) > 0:
        mitre_explanations.append(f"{state['mitre_mappings_count']} MITRE ATT&CK technique(s) mapped from behavioral evidence")

    return jsonify({
        "pipeline_state": state,
        "xai_explanation": xai_report,
        "mitre_explanations": mitre_explanations,
        "bari_context": {
            "route_string": "N/A (per-flow data)",
            "status": "BARI contextual enrichment active",
        }
    })


@stream_bp.route("/api/set_mode", methods=["POST"])
def set_mode():
    """Switch pipeline operating mode (CSRF & Admin Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()

    csrf_ok, csrf_err = verify_csrf_protection()
    if not csrf_ok:
        return jsonify({"status": "ERROR", "message": f"Forbidden: {csrf_err}"}), 403

    if not verify_admin_request():
        logger.warning(f"[SECURITY 403] Unauthorized set_mode attempt from client IP: {request.remote_addr}")
        return jsonify({"status": "ERROR", "message": "Forbidden: Administrative access required"}), 403

    data = request.get_json(silent=True) or {}
    mode = data.get("mode") or request.args.get("mode")
    if not mode or mode not in ("normal", "attack", "offline"):
        mode = "normal"

    with main_app.state_lock:
        main_app.shared_state["mode"] = mode
        main_app.shared_state["state_version"] += 1
        v = main_app.shared_state["state_version"]

    logger.info(f"[GLOBAL MODE CHANGE] Server mode set to '{mode}' (state_version={v})")
    if not main_app.request_immediate_cycle():
        try:
            main_app._run_pipeline_cycle()
        except Exception as exc:
            logger.warning(f"Immediate cycle execution warning on mode change: {exc}")

    return jsonify({"status": "SUCCESS", "mode": mode, "state_version": v})


@stream_bp.route("/api/alerts/triage", methods=["POST"])
def triage_alert():
    """Persist alert acknowledge or false-positive triage state on the server (CSRF & Admin Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()

    csrf_ok, csrf_err = verify_csrf_protection()
    if not csrf_ok:
        return jsonify({"status": "ERROR", "message": f"Forbidden: {csrf_err}"}), 403
    if not verify_admin_request():
        return jsonify({"status": "ERROR", "message": "Forbidden: Administrative access required"}), 403

    data = request.get_json(silent=True) or {}
    action = str(data.get("action", "")).strip().lower()
    key = str(data.get("key", "")).strip()
    if action not in ("acknowledge", "false_positive", "clear") or not key:
        return jsonify({"status": "ERROR", "message": "Invalid triage action or missing key"}), 400

    res = main_app.record_alert_triage(action=action, key=key)
    return jsonify({"status": "SUCCESS", **res})


@stream_bp.route("/api/mitre_mappings", methods=["GET"])
def mitre_mappings():
    """Returns all supported MITRE ATT&CK technique mappings and metadata."""
    main_app = _get_app_context()
    main_app.init_engines()
    mapper = main_app.mitre_mapper
    supported = []
    for tech_id in mapper.get_supported_techniques():
        info = mapper.get_technique_info(tech_id)
        supported.append({
            "technique_id": info.technique_id,
            "technique_name": info.technique_name,
            "tactic": info.tactic,
            "description": info.description,
            "required_confidence_threshold": info.required_confidence_threshold,
            "evidence_weights": info.evidence_weights,
            "behavioral_indicators": info.behavioral_indicators,
        })
    return jsonify({
        "supported_techniques": supported,
        "unsupported_count": 17,
        "mapping_method": "evidence-based deterministic rules",
        "confidence_formula": "confidence = weighted evidence match × model confidence damping",
        "separation_of_concerns": "MITRE provides ATT&CK contextualization; XGBoost/AE/GNN/BARI detect and score behavior",
    })


@stream_bp.route("/api/threat_priorities", methods=["GET"])
def threat_priorities():
    """Returns ranked threat priority queue from Attack Journey Engine (Viewer Access Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if not verify_read_viewer_access(main_app.is_device_token_authorized):
        return jsonify({"status": "ERROR", "message": "Unauthorized: Viewer access required"}), 401
    priorities = main_app.attack_journey_engine.get_top_threat_priorities(limit=10)
    for p in priorities:
        src_ip = p["source_ip"]
        correlation_report = main_app.correlation_engine._build_report(src_ip)
        mappings = main_app.mitre_mapper.map_flow_to_techniques(
            flow_record={"src_ip": src_ip},
            bari_result={},
            correlation_result=correlation_report,
            attack_journey={"journey_path": [], "attack_objective": {}}
        )
        p["mitre_techniques"] = [
            {
                "technique_id": m["technique_id"],
                "technique_name": m["technique_name"],
                "confidence": m["confidence"]
            }
            for m in mappings
        ]
    return jsonify({
        "priorities": priorities,
        "mitre_supported": ["T1046", "T1110", "T1498"],
        "total_active_threats": len(priorities),
    })


@stream_bp.route("/api/simulate_attack_path", methods=["GET"])
def simulate_attack_path():
    """Defensive 'What-If' Attack Path Simulator (Viewer Access Protected)."""
    main_app = _get_app_context()
    main_app.init_engines()
    if not verify_read_viewer_access(main_app.is_device_token_authorized):
        return jsonify({"status": "ERROR", "message": "Unauthorized: Viewer access required"}), 401
    start_host = request.args.get("host", "10.0.0.21")
    try:
        target_port = int(request.args.get("port", 3306))
        if not (1 <= target_port <= 65535):
            raise ValueError("port out of range")
    except (TypeError, ValueError):
        return jsonify({"status": "ERROR", "message": "Invalid port parameter (must be 1..65535)"}), 400
    strategy = request.args.get("strategy", "lateral_movement")
    sim = main_app.attack_journey_engine.simulate_attack_path(
        start_host=start_host, target_port=target_port,
        strategy=strategy, bari_engine=main_app.bari_engine
    )
    return jsonify(sim)
