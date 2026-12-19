"""
app.py
======
CYBERGRAPH COMMAND CENTER — Explainable AI Network Threat Detection & Response
Complete Implementation with Server-Authoritative Pipeline & Real-Time Synchronization
"""

import os
import json
import time
import random
import math
import logging
import copy
import threading
import uuid
import secrets
import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import Dict, Optional, List, Tuple
import numpy as np
from flask import Flask, render_template_string, jsonify, request, Response, g, make_response
from config.risk_thresholds import (
    RISK_L1_MAX,
    RISK_L2_MAX,
    XGB_PROB_HIGH,
    AE_SCORE_HIGH,
)
import socket
import torch
import joblib
import ipaddress
from modules.live_traffic_engine import LiveTrafficEngine
from modules.online_graph_stream import OnlineGraphStream
from modules.realtime_alert_engine import RealtimeAlertEngine
from modules.dynamic_temporal_gnn import DynamicBipartiteTemporalGNN
from modules.feature_schema_validator import FeatureSchemaValidator
from modules.firewall_response_executor import FirewallResponseExecutor
from modules.correlation_engine import CorrelationEngine
from modules.bari_engine import BARIEngine
from modules.attack_journey_engine import AttackJourneyEngine
from modules.explainable_graph_ai import ExplainableGraphAI
from modules.mitre_attack_mapper import MITREAttackMapper
from modules.auth_manager import AuthManager
from modules.access_control import AccessControlStore
from database.incident_db import IncidentDatabase
from train_xgboost_ae import FEATURE_COLS, load_dataset
from live_capture import (
    start_capture,
    stop_capture,
    live_flows,
    capture_status,
    get_capture_status,
    list_interfaces as get_capture_interfaces,
    record_capture_error,
    detect_active_interface as get_auto_interface,
)

def debug_edge_decision(source_host, target_service,
                        xgb_prob, ae_score, fusion_score,
                        gnn_edge_risk, final_risk, final_tier):
    try:
        print(
            "\n"
            "================ CYBERGRAPH EDGE DIAGNOSTIC ================\n"
            f"Source       : {source_host}\n"
            f"Target       : {target_service}\n"
            f"XGBoost      : {float(xgb_prob):.6f}\n"
            f"Autoencoder  : {float(ae_score):.6f}\n"
            f"Fusion       : {float(fusion_score):.6f}\n"
            f"GNN Edge     : {float(gnn_edge_risk):.6f}\n"
            f"Final Risk   : {float(final_risk):.6f}\n"
            f"Final Tier   : {final_tier}\n"
            "-------------------------------------------------------------\n"
            f"BASE ML      : {'BENIGN' if float(fusion_score) < 0.35 else 'ELEVATED'}\n"
            f"GNN          : {'HIGH' if float(gnn_edge_risk) >= 0.75 else 'NORMAL'}\n"
            "=============================================================\n"
        )
    except Exception as e:
        print(f"[EDGE DIAG ERROR] {e}")

logger = logging.getLogger(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
GNN_MODEL_PATH = os.path.join(MODELS_DIR, "dynamic_temporal_gnn.pt")
SCALERS_PATH = os.path.join(MODELS_DIR, "gnn_scalers.pkl")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
auth_manager = AuthManager()
_access_control_store = None
_access_control_lock = threading.Lock()
_synthetic_inference_pipeline = None
_synthetic_inference_lock = threading.Lock()
_incident_database = None
_incident_database_lock = threading.Lock()
_AUTH_PUBLIC_PATHS = {
    "/api/auth/status",
    "/api/auth/csrf",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/request-access",
    "/api/health",
}
_ADMIN_ONLY_PATHS = {
    "/api/set_mode",
    "/api/capture",
    "/api/capture/interfaces",
    "/api/approve_device",
    "/api/reject_device",
    "/api/revoke_device",
    "/api/execute_real_block",
    "/api/unblock_ip",
    "/api/export_report",
    "/api/testing/synthetic_flows",
    "/api/pipeline_diag",
}

_EVENT_VISIBILITY_SECONDS = {
    "Level 1": 15,
    "Level 2": 45,
    "Level 3": 75,
}
_MAX_SHARED_EVENTS = 500
_MAX_RESPONSE_ACTIONS = 100


def get_access_control_store():
    global _access_control_store
    if _access_control_store is None:
        with _access_control_lock:
            if _access_control_store is None:
                database_path = os.environ.get(
                    "CYBERGRAPH_ACCESS_DB",
                    os.path.join(HERE, "data", "access_control.db"),
                )
                _access_control_store = AccessControlStore(database_path)
    return _access_control_store


def get_incident_database():
    global _incident_database
    if _incident_database is None:
        with _incident_database_lock:
            if _incident_database is None:
                database_path = os.environ.get(
                    "CYBERGRAPH_INCIDENT_DB",
                    os.path.join(HERE, "data", "incidents.db"),
                )
                _incident_database = IncidentDatabase(database_path)
    return _incident_database


def _event_visibility_seconds(event):
    level = str(event.get("level", ""))
    for prefix, duration in _EVENT_VISIBILITY_SECONDS.items():
        if prefix in level:
            return duration
    return _EVENT_VISIBILITY_SECONDS["Level 1"]


def _detection_flow_identity(flow_record):
    features = flow_record.get("raw_features")
    if hasattr(features, "tolist"):
        features = features.tolist()
    identity = [
        flow_record.get("source_type"),
        flow_record.get("src_ip"),
        flow_record.get("src_port"),
        flow_record.get("dst_ip"),
        flow_record.get("dst_port"),
        flow_record.get("protocol"),
        features,
    ]
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _merge_shared_events(existing_events, new_events, now=None):
    """Keep a bounded, shared threat feed with severity-appropriate visibility."""
    now = time.time() if now is None else float(now)
    retained = {}
    for event in existing_events:
        last_seen = float(event.get("last_seen_at", event.get("first_seen_at", now)))
        if now - last_seen <= _event_visibility_seconds(event):
            key = (
                event.get("source_type"),
                event.get("source_ip"),
                event.get("source_port"),
                event.get("destination_ip"),
                event.get("destination_port"),
                event.get("protocol"),
                event.get("level"),
            )
            retained[key] = event

    for incoming in new_events:
        event = copy.deepcopy(incoming)
        key = (
            event.get("source_type"),
            event.get("source_ip"),
            event.get("source_port"),
            event.get("destination_ip"),
            event.get("destination_port"),
            event.get("protocol"),
            event.get("level"),
        )
        current = retained.get(key)
        if current:
            event["event_id"] = current["event_id"]
            event["first_seen_at"] = current["first_seen_at"]
            for response_field in (
                "response_action",
                "response_status",
                "response_execution_mode",
                "response_actor_role",
            ):
                if response_field in current:
                    event[response_field] = current[response_field]
            same_flow = (
                event.get("flow_identity")
                and event.get("flow_identity") == current.get(
                    "last_flow_identity", current.get("flow_identity")
                )
            )
            event["occurrences"] = int(current.get("occurrences", 1)) + (
                0 if same_flow else 1
            )
            if same_flow:
                event["last_seen_at"] = current.get("last_seen_at", now)
            else:
                event["last_seen_at"] = now
        else:
            event["event_id"] = uuid.uuid4().hex
            event["first_seen_at"] = now
            event["occurrences"] = 1
            event["last_seen_at"] = now
        event["last_flow_identity"] = event.get("flow_identity")
        retained[key] = event

    ordered = sorted(
        retained.values(),
        key=lambda event: float(event.get("last_seen_at", 0)),
        reverse=True,
    )
    return ordered[:_MAX_SHARED_EVENTS]


def _severity_tier(level_str) -> int:
    """Map authoritative alert level string to numeric rank (0=L1, 1=L2, 2=L3)."""
    txt = str(level_str or "")
    if "Level 3" in txt or txt == "CRITICAL":
        return 2
    if "Level 2" in txt or txt == "SUSPICIOUS":
        return 1
    return 0


def _merge_threat_graph_window(graph_nodes, graph_edges, events, source_type):
    """Keep retained threat relationships visible in the shared graph window.

    IMPORTANT: Only events that are Level 2 or Level 3 contribute external/untrusted LAN source nodes.
    Level-1 (benign) events do NOT add external or untrusted LAN nodes.
    Edge and node coloring always uses the authoritative level from the finalized event.
    """
    nodes = copy.deepcopy(graph_nodes)
    edges = copy.deepcopy(graph_edges)
    node_by_label = {node["label"]: node for node in nodes}
    edge_by_pair = {
        (edge["source_label"], edge["target_label"]): edge
        for edge in edges
    }

    for event in events:
        if event.get("source_type") != source_type:
            continue
        source_ip = event.get("source_ip")
        destination_port = event.get("destination_port")
        protocol = event.get("protocol")
        if not source_ip or destination_port is None or protocol is None:
            continue

        # Suppress blocked IPs from retained graph edges
        if source_ip in _blocked_ips:
            continue

        # Classify private RFC1918 LAN IPs as LAN_ENDPOINT, never EXTERNAL
        node_type = classify_network_endpoint(source_ip)
        raw_level = event.get("level")
        risk = float(event.get("risk_score", 0.0))

        if raw_level is not None:
            event_level = str(raw_level)
            is_l3 = "Level 3" in event_level
            is_l2 = "Level 2" in event_level
        else:
            is_l3 = risk >= RISK_L2_MAX
            is_l2 = (not is_l3) and (risk >= RISK_L1_MAX)

        is_elevated = is_l3 or is_l2
        is_dataset_source = source_type in ("OFFLINE_DATASET", "DATASET_REPLAY")
        if node_type in ("EXTERNAL", "LAN_ENDPOINT") and not is_elevated and not is_dataset_source:
            continue  # do NOT add external or unknown LAN nodes for benign Level-1 live traffic

        if node_type == "HOST":
            source_label = source_ip
        elif node_type == "GATEWAY":
            source_label = "GW:" + source_ip
        elif node_type == "PENDING":
            source_label = "PENDING:" + source_ip
        elif node_type == "LAN_ENDPOINT":
            source_label = "LAN:" + source_ip
        else:
            source_label = "EXT:" + source_ip

        service_label = "{}/{}".format(destination_port, protocol)
        service_node_label = "SERVICE:" + service_label

        # Use authoritative level string to derive color (not re-derived from raw risk)
        if is_l3:
            threat_level, color, tier = "CRITICAL", "critical", 2
        elif is_l2:
            threat_level, color, tier = "SUSPICIOUS", "suspicious", 1
        else:
            threat_level, color, tier = "NORMAL", "normal", 0

        source_node = node_by_label.get(source_label)
        is_srv = bool(node_type == "HOST" and source_ip == get_server_local_ip())
        subtype = "SERVER" if is_srv else ("APPROVED_VIEWER" if node_type == "HOST" else node_type)
        node_color = color
        if node_type == "PENDING" and threat_level == "NORMAL":
            threat_level, node_color = "SUSPICIOUS", "suspicious"
        elif node_type == "GATEWAY" and threat_level == "NORMAL":
            node_color = "gateway"
        elif node_type == "EXTERNAL" and threat_level == "NORMAL":
            node_color = "external"

        if source_node is None:
            source_node = {
                "label": source_label,
                "type": node_type,
                "subtype": subtype,
                "is_server": is_srv,
                "threat_level": threat_level,
                "color": node_color,
                "max_risk": risk,
            }
            nodes.append(source_node)
            node_by_label[source_label] = source_node
        elif (tier, risk) > (_severity_tier(source_node.get("threat_level")), float(source_node.get("max_risk", 0.0))):
            source_node.update({
                "max_risk": risk,
                "threat_level": threat_level,
                "color": node_color,
            })

        # Only add a service node if we are within the visible service limit and not already present
        existing_svc = node_by_label.get(service_label) or node_by_label.get(service_node_label)
        current_service_count = sum(1 for n in nodes if n.get("type") == "SERVICE")
        if existing_svc is None and current_service_count < VISIBLE_SERVICE_LIMIT:
            service_node = {
                "label": service_node_label,
                "type": "SERVICE",
                "subtype": "SERVICE",
                "is_server": False,
                "threat_level": threat_level if is_elevated else "NORMAL",
                "color": color if is_elevated else "service",
                "max_risk": risk if is_elevated else 0.0,
            }
            nodes.append(service_node)
            node_by_label[service_node_label] = service_node
        elif existing_svc is not None and is_elevated and (tier, risk) > (_severity_tier(existing_svc.get("threat_level")), float(existing_svc.get("max_risk", 0.0))):
            existing_svc.update({
                "threat_level": threat_level,
                "color": color,
                "max_risk": risk,
            })

        edge_key = (source_label, service_label)
        edge = edge_by_pair.get(edge_key)
        if edge is None:
            edge = {
                "source_label": source_label,
                "target_label": service_label,
                "risk": risk,
                "level": threat_level,
                "color": color,
            }
            edges.append(edge)
            edge_by_pair[edge_key] = edge
        elif (tier, risk) > (_severity_tier(edge.get("level")), float(edge.get("risk", 0.0))):
            edge.update({"risk": risk, "level": threat_level, "color": color})

    edges.sort(key=lambda edge: (_severity_tier(edge.get("level")), float(edge.get("risk", 0.0))), reverse=True)
    return nodes, edges[:25]


def _persist_incident(flow_record, event, attack_type):
    """Persist real and dataset detections, excluding isolated synthetic tests."""
    if event.get("source_type") == "SYNTHETIC_FLOW" or "Level 1" in event.get("level", ""):
        return None

    timestamp = float(flow_record.get("timestamp", time.time() * 1000))
    signature = "|".join(str(value) for value in (
        event.get("source_type"),
        flow_record.get("src_ip"),
        flow_record.get("src_port"),
        flow_record.get("dst_ip"),
        flow_record.get("dst_port"),
        flow_record.get("protocol"),
        timestamp,
        event.get("level"),
        event.get("flow_identity", ""),
    ))
    incident_id = "INC-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:24]
    database = get_incident_database()
    if database.get_incident(incident_id):
        return incident_id

    is_level_3 = "Level 3" in event.get("level", "")
    risk_score = float(event.get("risk_score", 0.0))
    severity = "Critical" if is_level_3 and risk_score >= 0.9 else (
        "High" if is_level_3 else "Medium"
    )
    event_time = datetime.fromtimestamp(
        timestamp / 1000.0 if timestamp > 1e11 else timestamp,
        tz=timezone.utc,
    ).isoformat()
    try:
        database.create_incident(
            incident_id=incident_id,
            src_ip=str(flow_record.get("src_ip", "unknown")),
            dst_ip=str(flow_record.get("dst_ip", "unknown")),
            src_port=flow_record.get("src_port"),
            dst_port=flow_record.get("dst_port"),
            protocol=str(flow_record.get("protocol", "")),
            pkt_count=flow_record.get("pkt_count"),
            byte_count=flow_record.get("byte_count"),
            duration=flow_record.get("duration"),
            attack_type=attack_type,
            rf_prediction=int(float(flow_record.get("xgb_prob", 0.0)) >= XGB_PROB_HIGH),
            rf_confidence=float(flow_record.get("xgb_prob", 0.0)),
            ae_score=float(flow_record.get("ae_score", 0.0)),
            gnn_score=float(event.get("risk_score", 0.0)),
            final_risk_score=risk_score,
            severity=severity,
            explanation=event.get("xai_explanation"),
            attack_chain=" -> ".join(event.get("bipartite_attack_chain", [])),
            response_action=event.get("action"),
            response_status="open",
            event_timestamp=event_time,
            raw_details={
                "source_type": event.get("source_type"),
                "level": event.get("level"),
                "risk_category": event.get("risk_category"),
                "source_ip": flow_record.get("src_ip"),
                "destination_ip": flow_record.get("dst_ip"),
                "source_port": flow_record.get("src_port"),
                "destination_port": flow_record.get("dst_port"),
                "protocol": flow_record.get("protocol"),
                "model_confidence": {
                    "xgb_probability": flow_record.get("xgb_prob"),
                    "autoencoder_score": flow_record.get("ae_score"),
                    "fusion_score": flow_record.get("fusion_score"),
                    "final_risk": risk_score,
                },
            },
        )
    except sqlite3.IntegrityError:
        if database.get_incident(incident_id):
            return incident_id
        raise
    return incident_id


def _record_response_action(action, ip_address, result, incident_id=None):
    succeeded = result.get("status") in {
        "SIMULATED_BLOCK_RECORDED",
        "REAL_FIREWALL_RULE_APPLIED",
        "UNBLOCKED_SUCCESS",
    }
    audit_record = {
        "timestamp": time.time(),
        "action": action,
        "ip_address": ip_address,
        "status": result.get("status", "UNKNOWN"),
        "execution_mode": result.get("execution_mode", "UNKNOWN"),
        "success": succeeded,
        "message": result.get("message", ""),
        "actor_role": "ADMIN",
    }
    if incident_id:
        audit_record["incident_id"] = incident_id
        audit_record["message"] = "{} (incident {})".format(
            audit_record["message"], incident_id
        )
    with state_lock:
        shared_state["response_actions"] = (
            [audit_record] + shared_state["response_actions"]
        )[:_MAX_RESPONSE_ACTIONS]
        for event in shared_state["evals"]:
            if event.get("source_ip") != ip_address:
                continue
            if incident_id and event.get("incident_id") != incident_id:
                continue
            event["response_action"] = action
            event["response_status"] = audit_record["status"]
            event["response_execution_mode"] = audit_record["execution_mode"]
            event["response_actor_role"] = "ADMIN"
        shared_state["state_version"] += 1

    logger.info(
        "[ADMIN RESPONSE AUDIT] action=%s ip=%s status=%s mode=%s",
        action,
        ip_address,
        audit_record["status"],
        audit_record["execution_mode"],
    )
    try:
        database = get_incident_database()
        audit_record["action_id"] = database.record_response_action(audit_record)
        audit_record["audit_persisted"] = True
    except Exception:
        audit_record["audit_persisted"] = False
        logger.exception("Could not persist administrator response audit entry.")

    try:
        database = get_incident_database()
        for incident in database.query_incidents(limit=1000):
            if incident_id and incident["incident_id"] != incident_id:
                continue
            if ip_address in (incident.get("src_ip"), incident.get("dst_ip")):
                database.update_response(
                    incident["incident_id"],
                    response_action="{}:{}".format(action, audit_record["status"]),
                    response_status="acknowledged" if succeeded and action == "BLOCK" else "open",
                )
    except Exception:
        logger.exception("Could not update incident response state for %s.", ip_address)
    return audit_record


def get_synthetic_inference_pipeline():
    global _synthetic_inference_pipeline
    if _synthetic_inference_pipeline is None:
        with _synthetic_inference_lock:
            if _synthetic_inference_pipeline is None:
                from modules.synthetic_inference import SyntheticInferencePipeline
                _synthetic_inference_pipeline = SyntheticInferencePipeline(MODELS_DIR)
    return _synthetic_inference_pipeline


def _secure_cookies_enabled():
    return os.environ.get("CYBERGRAPH_COOKIE_SECURE", "").strip().lower() in (
        "1", "true", "yes"
    )


def _csrf_valid():
    csrf_cookie = request.cookies.get("cybergraph_csrf", "")
    csrf_header = request.headers.get("X-CSRF-Token", "")
    session = getattr(g, "auth_session", None)
    expected = session.get("csrf_token") if session else csrf_cookie
    if not csrf_cookie or not csrf_header or not expected:
        return False
    if not (
        secrets.compare_digest(csrf_cookie, csrf_header)
        and secrets.compare_digest(csrf_header, expected)
    ):
        return False

    origin = request.headers.get("Origin")
    if origin:
        from urllib.parse import urlsplit
        parsed_origin = urlsplit(origin)
        if parsed_origin.netloc.lower() != request.host.lower():
            return False
        if parsed_origin.scheme not in ("http", "https"):
            return False
    if request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
        return False
    return True

# --- Server-Authoritative Shared State & Thread Lock ---
state_lock = threading.RLock()
_gnn_lock = threading.Lock()
pipeline_thread_started = False
stream_cursor = 0
attack_stream_cursor = 0

shared_state = {
    "state_version": 1,
    "server_timestamp": time.time(),
    "mode": os.environ.get("CYBERGRAPH_MODE", "normal").lower() if os.environ.get("CYBERGRAPH_MODE", "").lower() in ("normal", "attack", "offline") else "normal",
    "stats": {
        "total_flows": 0,
        "level1_normal": 0,
        "level2_suspicious": 0,
        "level3_critical": 0,
        "active_hosts": 0,
        "active_services": 0,
        "real_os_rules_applied": 0,
        "current_data_source": "INITIALIZING NETWORK MONITOR...",
        "current_risk": 0.05,
        "peak_risk": 0.05,
        "risk_history": [0.05],
        "last_latency_ms": {"capture": 1.25, "feature_prep": 0.65, "gnn_infer": 6.80, "total": 8.70},
        "live_buffer_count": 0,
    },
    "latencies": {"capture": 1.25, "feature_prep": 0.65, "gnn_infer": 6.80, "total": 8.70},
    "pipeline_metrics": {
        "xgb_prob": 0.001,
        "ae_score": 0.012,
        "fusion_score": 0.001,
        "gnn_risk": 0.01,
        "final_tier": "BENIGN",
    },
    "evals": [],
    "synthetic_evals": [],
    "response_actions": [],
    "synthetic_status": {
        "processed_flows": 0,
        "last_processed_at": None,
    },
    "source_metrics": {},
    "latest_event_id": 0,
    "graph_nodes": [],
    "graph_edges": [],
    "correlation_intel": [],
    "dataset_stats": {
        "packets": 0,
        "flows": 0,
        "risk_tiers": {"NORMAL": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
        "predicted_categories": {},
        "dataset_categories": {},
        "active_l2_window": 0,
        "active_l3_window": 0,
    },
    "server_status": {
        "capture_active": False,
        "processing_thread_alive": False,
        "capture": dict(capture_status),
        "last_packet_time": None,
        "last_processing_time": None,
        "state_version": 1,
        "active_clients": 1,
    },
}

traffic_engine = None
alert_engine = None
fw_executor = None
df_stream_pool = None
gnn_stream = None
_active_gnn_source_type = None
correlation_engine = None
bari_engine = None
attack_journey_engine = None
mitre_mapper = None
xai_engine = None

# --- Per-flow state for pipeline explanation ---
_last_pipeline_state = {}
_last_explain_state = {}
_recent_event_history = []

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Monitored Devices Registry & Access Request Queue
# ---------------------------------------------------------------------------
_authorized_monitored_devices: Dict[str, dict] = {}
_pending_device_requests: Dict[str, dict] = {}
_discovered_lan_hosts: set = set()  # set of explicitly authorized/confirmed LAN host IPs
_capture_initialized: bool = False

# ---------------------------------------------------------------------------
# Blocked IPs: application-level set used for graph suppression and
# incident deduplication suppression. These are IPs that an admin has
# explicitly blocked; they are suppressed from normal graph visualization
# and new incident creation within the suppression window.
# ---------------------------------------------------------------------------
_blocked_ips: Dict[str, dict] = {}  # ip -> {timestamp, incident_id, level, dry_run}
_BLOCK_SUPPRESSION_WINDOW_S = 300   # seconds to suppress new incidents from same blocked IP

# ---------------------------------------------------------------------------
# Graph display policy constants
# ---------------------------------------------------------------------------
# External/unknown endpoints are NEVER shown as device nodes in the main graph.
# Only SERVER, APPROVED_VIEWERS, and GATEWAY are persistent device nodes.
# External IPs may appear temporarily only when they are the direct source of
# an active Level-2 or Level-3 incident (incident_external_sources set, TTL-based).
VISIBLE_SERVICE_LIMIT = 8          # max service nodes shown on main graph
INCIDENT_EXTERNAL_NODE_TTL_S = 90  # seconds an incident-sourced external node stays visible
_incident_external_nodes: Dict[str, float] = {}  # ip -> expiry_timestamp


def init_engines():
    global traffic_engine, alert_engine, fw_executor, df_stream_pool, gnn_stream
    global correlation_engine, bari_engine, attack_journey_engine, mitre_mapper, xai_engine
    global pipeline_thread_started, _capture_initialized

    if traffic_engine is None:
        traffic_engine = LiveTrafficEngine()
        alert_engine = RealtimeAlertEngine(enable_real_blocking=False)
        fw_executor = FirewallResponseExecutor(enable_real_blocking=False)
        correlation_engine = CorrelationEngine()
        bari_engine = BARIEngine()
        attack_journey_engine = AttackJourneyEngine()
        mitre_mapper = MITREAttackMapper()
        xai_engine = ExplainableGraphAI()

        df_full = load_dataset()
        df_stream_pool = df_full.iloc[int(len(df_full) * 0.75):].reset_index(drop=True)

        if os.path.exists(GNN_MODEL_PATH) and os.path.exists(SCALERS_PATH):
            scalers = joblib.load(SCALERS_PATH)
            gnn_model = DynamicBipartiteTemporalGNN(
                host_dim=8, service_dim=8, edge_dim=9, hidden_dim=32
            )
            gnn_model.load_state_dict(torch.load(GNN_MODEL_PATH, weights_only=True))
            gnn_stream = OnlineGraphStream(gnn_model, scalers)

            # Learn BARI benign baseline from training data
            df_benign = df_full[df_full["label_enc"] == 0][["IPV4_SRC_ADDR", "L4_DST_PORT", "PROTOCOL"]]
            bari_engine.learn_normal_baseline(df_benign)

        capture_enabled = os.environ.get(
            "CYBERGRAPH_CAPTURE_ENABLED", "1"
        ).strip().lower() not in ("0", "false", "no")
        capture_iface = (
            os.environ.get("CYBERGRAPH_CAPTURE_IFACE", "").strip()
            or get_auto_interface()
        )
        if capture_enabled:
            if capture_iface:
                try:
                    start_capture(iface=capture_iface)
                    _capture_initialized = True
                    logger.info(
                        "Live packet capture auto-started on interface: %s", capture_iface
                    )
                except Exception as exc:
                    capture_status["errors"] += 1
                    capture_status["selected_interface"] = capture_iface
                    capture_status["last_error"] = str(exc)
                    logger.error("Live capture initialization failed: %s", exc)
                    _capture_initialized = False
            else:
                capture_status["running"] = False
                capture_status["iface"] = None
                capture_status["last_error"] = (
                    "Capture auto-detection found no physical interface."
                )
                _capture_initialized = False
        else:
            capture_status["running"] = False
            capture_status["iface"] = os.environ.get("CYBERGRAPH_CAPTURE_IFACE", "").strip() or None
            capture_status["last_error"] = (
                "Capture disabled by CYBERGRAPH_CAPTURE_ENABLED."
            )
            _capture_initialized = False

        if capture_enabled:
            capture_snapshot = get_capture_status()
            with state_lock:
                shared_state["server_status"]["capture"] = capture_snapshot
                shared_state["server_status"]["capture_active"] = bool(
                    capture_snapshot.get("running")
                )
                shared_state["server_status"]["capture_available"] = bool(
                    capture_snapshot.get("running")
                )

        sync_network_state(force_scan=False)

        if not pipeline_thread_started:
            t = threading.Thread(target=_pipeline_worker, daemon=True, name="GlobalPipelineThread")
            t.start()
            pipeline_thread_started = True
            logger.info("Server-authoritative global pipeline thread launched.")


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CYBERGRAPH COMMAND CENTER — Explainable AI NIDS</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-obsidian: #070a11;
            --panel-bg: rgba(15, 23, 42, 0.85);
            --panel-border: rgba(51, 65, 85, 0.6);
            --neon-cyan: #00f0ff;
            --electric-purple: #b026ff;
            --emerald-green: #00ff9d;
            --warning-amber: #ffb700;
            --critical-crimson: #ff0055;
            --mitre-blue: #4fc3f7;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-obsidian);
            color: var(--text-main);
            overflow-x: hidden;
            background-image:
                radial-gradient(circle at 15% 15%, rgba(0, 240, 255, 0.05) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(176, 38, 255, 0.05) 0%, transparent 40%);
            min-height: 100vh; padding-bottom: 20px;
        }

        header {
            display: flex; justify-space-between; align-items: center;
            padding: 12px 24px; background: rgba(11, 17, 32, 0.9); backdrop-filter: blur(20px);
            border-bottom: 1px solid rgba(0, 240, 255, 0.2); position: sticky; top: 0; z-index: 1000;
        }

        .brand-container { display: flex; align-items: center; gap: 12px; }
        .brand-badge {
            width: 38px; height: 38px; background: linear-gradient(135deg, var(--neon-cyan), var(--electric-purple));
            border-radius: 8px; display: flex; align-items: center; justify-content: center;
            font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 20px; color: #000;
            box-shadow: 0 0 15px rgba(0, 240, 255, 0.4);
        }

        h1 {
            font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 700;
            background: linear-gradient(90deg, #ffffff, var(--neon-cyan));
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }

        .sub-tag { font-size: 11px; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }

        .data-source-badge {
            font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
            padding: 6px 12px; border-radius: 6px; background: rgba(0, 240, 255, 0.1);
            border: 1px solid var(--neon-cyan); color: var(--neon-cyan); display: inline-flex; align-items: center; gap: 8px;
        }

        .dashboard-container { padding: 16px; display: flex; flex-direction: column; gap: 16px; }

        /* KPI Cards Grid */
        .kpi-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 10px; }
        .kpi-tile { background: var(--panel-bg); border: 1px solid var(--panel-border); border-radius: 10px; padding: 10px 12px; backdrop-filter: blur(10px); }
        .kpi-caption { font-size: 9px; color: var(--text-muted); text-transform: uppercase; font-weight: 600; }
        .kpi-value { font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 700; margin-top: 4px; }

        /* Main Screen Layout */
        .main-grid { display: grid; grid-template-columns: 320px 1fr 400px; gap: 16px; align-items: start; }
        .glass-panel {
            background: var(--panel-bg); backdrop-filter: blur(16px);
            border: 1px solid var(--panel-border); border-radius: 12px; padding: 16px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        }

        .panel-heading {
            display: flex; justify-space-between; align-items: center;
            margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid var(--panel-border);
        }

        .panel-title {
            font-family: 'Space Grotesk', sans-serif; font-size: 12px; font-weight: 700;
            text-transform: uppercase; color: var(--text-muted); display: flex; align-items: center; gap: 8px;
        }

        .title-accent { width: 4px; height: 12px; background: var(--neon-cyan); border-radius: 2px; }

        .cyber-btn {
            background: linear-gradient(135deg, var(--neon-cyan), #0284c7); color: #000;
            font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 11px;
            text-transform: uppercase; border: none; padding: 8px 12px; border-radius: 6px;
            cursor: pointer; width: 100%; margin-top: 6px; transition: all 0.2s ease;
        }
        .cyber-btn:hover { transform: translateY(-2px); box-shadow: 0 4px 15px rgba(0, 240, 255, 0.4); }

        .attack-btn { background: linear-gradient(135deg, var(--critical-crimson), #b91c1c); color: white; }
        .export-btn { background: linear-gradient(135deg, var(--emerald-green), #047857); color: #000; margin-top: 0; padding:6px 12px; width:auto; }
        .real-fw-btn { background: linear-gradient(135deg, var(--warning-amber), #d97706); color: #000; margin-top: 8px; font-size: 10px; }
        .unblock-btn { background: linear-gradient(135deg, var(--emerald-green), #059669); color: #000; margin-top: 6px; font-size: 10px; }

        .canvas-wrapper {
            position: relative; width: 100%; height: 750px; border-radius: 8px; overflow: hidden;
            background: radial-gradient(circle at center, #0b1120 0%, #050811 100%);
            border: 1px solid rgba(0, 240, 255, 0.15);
        }
        #graph-canvas { width: 100%; height: 100%; display: block; cursor: pointer; }

        .radar-sweep {
            position: absolute; top: 0; left: 0; width: 100%; height: 100%;
            border-radius: 8px; pointer-events: none;
            background: conic-gradient(from 0deg at 50% 50%, rgba(0, 240, 255, 0.08) 0deg, transparent 60deg, transparent 360deg);
            animation: sweep 6s linear infinite;
        }
        @keyframes sweep { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }

        .legend-box {
            position: absolute; bottom: 10px; left: 10px; background: rgba(7, 10, 17, 0.85);
            padding: 6px 12px; border-radius: 6px; border: 1px solid var(--panel-border);
            font-family: 'JetBrains Mono', monospace; font-size: 9px; display: flex; gap: 12px;
        }
        .legend-item { display: flex; align-items: center; gap: 4px; }
        .legend-dot { width: 8px; height: 8px; border-radius: 50%; }

        .threat-feed { display: flex; flex-direction: column; gap: 10px; overflow-y: auto; height: 750px; }

        @media (max-width: 1200px) {
            .main-grid { grid-template-columns: 1fr; }
            .canvas-wrapper { height: 550px; }
            .threat-feed { height: 450px; }
        }
        .threat-card {
            background: rgba(15, 23, 42, 0.6); border-left: 4px solid var(--text-muted);
            border-radius: 6px; padding: 12px; font-size: 11px;
        }
        .threat-card.lvl-1 { border-left-color: var(--emerald-green); }
        .threat-card.lvl-2 { border-left-color: var(--warning-amber); background: rgba(255, 183, 0, 0.04); }
        .threat-card.lvl-3 { border-left-color: var(--critical-crimson); background: rgba(255, 0, 85, 0.08); }
        .threat-card.synthetic { box-shadow: inset 0 0 0 1px rgba(0, 240, 255, 0.3); }

        /* MITRE ATT&CK Card Styles */
        .mitre-section {
            margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(79, 195, 247, 0.2);
        }
        .mitre-badge {
            display: inline-block; background: rgba(79, 195, 247, 0.15);
            border: 1px solid var(--mitre-blue); border-radius: 4px;
            font-family: 'JetBrains Mono', monospace; font-size: 9px;
            color: var(--mitre-blue); padding: 2px 6px; margin: 2px;
        }
        .mitre-confidence {
            font-family: 'JetBrains Mono', monospace; font-size: 10px;
            color: var(--emerald-green); font-weight: 700;
        }
        .mitre-rationale {
            font-family: 'JetBrains Mono', monospace; font-size: 9px;
            color: var(--text-muted); margin-top: 4px; line-height: 1.4;
        }

        .why-attack-box {
            font-family: 'JetBrains Mono', monospace; background: rgba(0, 0, 0, 0.8);
            border: 1px solid rgba(0, 240, 255, 0.3); border-radius: 6px; padding: 8px;
            margin-top: 6px; font-size: 10px; color: #a5f3fc;
        }

        .why-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; color: var(--neon-cyan); margin-bottom: 4px; text-transform: uppercase; }

        .cmd-box {
            font-family: 'JetBrains Mono', monospace; background: #000; color: var(--emerald-green);
            padding: 6px; border-radius: 4px; font-size: 9px; margin-top: 4px; word-break: break-all;
        }

        .sparkline-canvas { width: 100%; height: 45px; margin-top: 4px; border-radius: 6px; background: rgba(0,0,0,0.4); }

        /* Secondary Row Layout */
        .secondary-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }

        .stat-table { width: 100%; border-collapse: collapse; font-family: 'JetBrains Mono', monospace; font-size: 10px; }
        .stat-table td, .stat-table th { padding: 5px 8px; border-bottom: 1px solid rgba(255,255,255,0.05); text-align: left; }
        .stat-table th { color: var(--text-muted); text-transform: uppercase; font-size: 9px; }

        /* System Health Grid */
        .health-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }
        .health-pill { background: rgba(15, 23, 42, 0.6); border: 1px solid var(--panel-border); border-radius: 6px; padding: 6px 8px; font-family: 'JetBrains Mono', monospace; font-size: 9px; display: flex; align-items: center; justify-content: space-between; }
        .health-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--emerald-green); box-shadow: 0 0 6px var(--emerald-green); }

        /* Node Inspector Modal Drawer */
        .drawer-modal {
            display: none; position: fixed; top: 80px; right: 20px; width: 320px;
            background: rgba(15, 23, 42, 0.95); backdrop-filter: blur(20px);
            border: 1px solid var(--neon-cyan); border-radius: 10px; padding: 14px;
            box-shadow: 0 0 25px rgba(0, 240, 255, 0.3); z-index: 2000;
            font-family: 'JetBrains Mono', monospace; font-size: 10px;
        }
        .drawer-close { float: right; cursor: pointer; color: var(--critical-crimson); font-weight: 700; }
        .auth-overlay {
            position: fixed; inset: 0; z-index: 5000; display: flex; align-items: center;
            justify-content: center; padding: 20px; background: rgba(3, 7, 18, 0.96);
        }
        .auth-card {
            width: min(440px, 100%); padding: 24px; border: 1px solid var(--neon-cyan);
            border-radius: 12px; background: #0b1120; box-shadow: 0 0 30px rgba(0, 240, 255, 0.16);
        }
        .auth-card input {
            width: 100%; margin: 8px 0; padding: 10px; color: var(--text-main);
            background: #050811; border: 1px solid var(--panel-border); border-radius: 6px;
        }
        .auth-message { min-height: 18px; color: var(--warning-amber); font-size: 11px; }
        body.viewer .admin-only { display: none !important; }
        button:disabled { opacity: .45; cursor: not-allowed; }
        #auth-role { font: 10px 'JetBrains Mono', monospace; color: var(--neon-cyan); }
    </style>
</head>
<body>

    <div id="access-gate" class="auth-overlay">
        <div class="auth-card">
            <h2 style="margin-top:0; color:var(--neon-cyan);">CYBERGRAPH ACCESS</h2>
            <div id="auth-message" class="auth-message">Checking this device's approval status…</div>
            <label for="admin-token">Administrator token</label>
            <input id="admin-token" type="password" autocomplete="current-password" maxlength="512">
            <button class="cyber-btn" onclick="loginAdmin()">Administrator sign in</button>
            <hr style="border-color:var(--panel-border); margin:18px 0;">
            <label for="viewer-device-name">View-only device name</label>
            <input id="viewer-device-name" type="text" maxlength="80" placeholder="Team member device">
            <button class="cyber-btn" onclick="requestViewerAccess()">Request viewer access</button>
            <button class="cyber-btn" onclick="refreshAuthStatus()">Check approval</button>
        </div>
    </div>

    <header>
        <div class="brand-container">
            <div class="brand-badge">C</div>
            <div>
                <h1>CYBERGRAPH COMMAND CENTER</h1>
                <div class="sub-tag">Explainable AI-Powered Network Threat Detection & Response</div>
            </div>
        </div>
        <div class="brand-container">
            <div class="data-source-badge" id="ds-badge">● DATA SOURCE: INITIALIZING NETWORK MONITOR...</div>
        <span id="source-metrics" style="font-size:9px;color:var(--text-muted);"></span>
            <span id="capture-status">CAPTURE STATUS UNKNOWN</span>
            <span id="auth-role"></span>
            <button class="cyber-btn" id="logout-button" onclick="logoutCyberGraph()">Sign out</button>
            <button class="cyber-btn export-btn" onclick="window.open('/api/export_report')">Export Audit Report</button>
        </div>
    </header>

    <div class="dashboard-container">
        <!-- ROW 1: KPI Cards -->
        <div class="kpi-grid">
            <div class="kpi-tile">
                <div class="kpi-caption">Flows This Batch</div>
                <div class="kpi-value" id="val-total">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Level 1 (Normal)</div>
                <div class="kpi-value" style="color: var(--emerald-green);" id="val-l1">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Level 2 (Suspicious)</div>
                <div class="kpi-value" style="color: var(--warning-amber);" id="val-l2">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Level 3 (Critical)</div>
                <div class="kpi-value" style="color: var(--critical-crimson);" id="val-l3">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Authorized Devices</div>
                <div class="kpi-value" style="color: var(--neon-cyan);" id="val-hosts">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Active Services</div>
                <div class="kpi-value" style="color: var(--electric-purple);" id="val-services">0</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Current Threat Score</div>
                <div class="kpi-value" style="color: var(--warning-amber);" id="val-risk">0.05</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-caption">Detection Latency</div>
                <div class="kpi-value" style="color: var(--emerald-green);" id="val-lat">8.70 ms</div>
            </div>
        </div>

        <!-- MAIN SCREEN LAYOUT -->
        <div class="main-grid">
            <!-- Left Panel: AI Model Pipeline & Controls -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title"><div class="title-accent"></div> AI Model Pipeline Stage</span>
                    <span style="font-family:'JetBrains Mono'; font-size:9px; color:var(--text-muted);" id="version-tag">STATE V: 1</span>
                </div>
                <table class="stat-table" style="margin-bottom: 12px;">
                    <tr><th>Stage</th><th>Displayed Metric</th><th>Value</th></tr>
                    <tr><td>XGBoost</td><td>Supervised Prob</td><td id="m-xgb" style="color:var(--neon-cyan);">0.001</td></tr>
                    <tr><td>Autoencoder</td><td>Norm. MSE Anomaly</td><td id="m-ae" style="color:var(--warning-amber);">0.012</td></tr>
                    <tr><td>Fusion Base</td><td>Combined Risk</td><td id="m-fus" style="color:white;">0.001</td></tr>
                    <tr><td>Temporal GNN</td><td>Graph Edge Risk</td><td id="m-gnn" style="color:var(--electric-purple);">0.126</td></tr>
                    <tr><td><strong>Final Risk</strong></td><td><strong>Operational Tier</strong></td><td id="m-fin" style="color:var(--emerald-green);"><strong>BENIGN</strong></td></tr>
                </table>

                <!-- MITRE ATT&CK Panel -->
                <div class="panel-heading" style="margin-top: 10px;">
                    <span class="panel-title"><div class="title-accent" style="background: var(--mitre-blue);"></div> MITRE ATT&CK Mapping</span>
                </div>
                <div id="mitre-panel" style="font-family:'JetBrains Mono', monospace; font-size:9px; color:var(--text-muted);">
                    <div style="padding:4px;">Awaiting detection events...</div>
                </div>

                <button class="cyber-btn admin-only" id="btn-normal" style="background: linear-gradient(135deg, var(--emerald-green), #047857); color: #000;">Online Capture</button>
                <button class="cyber-btn admin-only" id="btn-offline" style="background: linear-gradient(135deg, var(--neon-cyan), #047857); color: #000;">Offline Dataset</button>
                <button class="cyber-btn attack-btn admin-only" id="btn-attack">Replay Attack Scenario</button>

                <div class="panel-heading" style="margin-top: 10px;">
                    <span class="panel-title"><div class="title-accent" style="background: var(--warning-amber);"></div> Risk Score Trend over Time</span>
                </div>
                <canvas id="sparkline-canvas" class="sparkline-canvas"></canvas>

                <div class="panel-heading" style="margin-top: 14px;">
                    <span class="panel-title"><div class="title-accent" style="background: var(--neon-cyan);"></div> LIVE CAPTURE</span>
                </div>
                <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:var(--text-muted); line-height:1.6; background:rgba(0,0,0,0.4); padding:10px; border-radius:6px;">
                    Mode    : <span style="color:var(--neon-cyan);">LIVE WI-FI CAPTURE</span><br>
                    Adapter : <span style="color:white;" id="cap-iface">Auto-detecting Wi-Fi...</span><br>
                    Status  : <span style="color:var(--emerald-green);" id="cap-status">INITIALIZING</span><br>
                    Counters: <span style="color:var(--neon-cyan);" id="cap-buf">0 Packets · 0 Flows</span>
                </div>

                <div class="panel-heading" style="margin-top: 14px;">
                    <span class="panel-title"><div class="title-accent" style="background: var(--emerald-green);"></div> Monitored Devices &amp; Access Requests</span>
                </div>
                <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:var(--text-muted); background:rgba(0,0,0,0.4); padding:10px; border-radius:6px; max-height:220px; overflow-y:auto;" id="device-mgmt-panel">
                    <div style="font-weight:700; color:var(--neon-cyan); margin-bottom:4px; font-size:9px;">AUTHORIZED DEVICES</div>
                    <div id="auth-device-list" style="margin-bottom:8px;">Loading...</div>
                    <div style="font-weight:700; color:var(--warning-amber); margin-bottom:4px; font-size:9px;">PENDING ACCESS REQUESTS</div>
                    <div id="pending-device-list" style="margin-bottom:8px;">None</div>
                    <div style="font-weight:700; color:var(--critical-crimson); margin-bottom:4px; font-size:9px;">BLOCKED SOURCES</div>
                    <div id="blocked-sources-list">None</div>
                </div>
            </div>

            <!-- Center Panel: Large Live Bipartite Graph Radar -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title" id="graph-panel-title"><div class="title-accent"></div> Live Bipartite Graph Radar (HOST ↔ SERVICE)</span>
                </div>
                <div class="canvas-wrapper">
                    <div class="radar-sweep"></div>
                    <canvas id="graph-canvas"></canvas>
                    <div class="legend-box">
                        <div class="legend-item"><div class="legend-dot" style="background:#00f0ff; box-shadow:0 0 6px #00f0ff;"></div> SERVER (My Laptop)</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#00ff9d;"></div> APPROVED VIEWER</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#818cf8; border-radius:2px;"></div> GATEWAY (Router)</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#ffb700;"></div> PENDING DEVICE</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#38bdf8;"></div> EXTERNAL (Incident Only)</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#94a3b8; border:1px dashed #ff0055;"></div> BLOCKED SOURCE</div>
                        <div class="legend-item"><div class="legend-dot" style="background:#b026ff;"></div> SERVICE PORT</div>
                    </div>
                </div>
            </div>

            <!-- Right Panel: Threat Feed & SHAP XAI -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title"><div class="title-accent" style="background: var(--critical-crimson);"></div> Threat Feed &amp; SHAP XAI</span>
                </div>
                <div class="threat-feed" id="alert-feed">
                    <!-- Injected via JS -->
                </div>
                <div class="panel-heading" style="margin-top:12px;">
                    <span class="panel-title"><div class="title-accent" style="background:var(--warning-amber);"></div> Shared Incident History</span>
                </div>
                <div id="incident-history" style="font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--text-muted);max-height:240px;overflow-y:auto;">
                    Loading incident history...
                </div>
                <div class="panel-heading" style="margin-top:12px;">
                    <span class="panel-title"><div class="title-accent" style="background:var(--neon-cyan);"></div> Shared Response Audit</span>
                </div>
                <div id="response-audit" style="font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--text-muted);max-height:160px;overflow-y:auto;">
                    No response actions recorded.
                </div>
            </div>
        </div>

        <!-- ROW 3 & 4: Secondary Analytics & Firewall Controls -->
        <div class="secondary-grid">
            <!-- Temporal GNN Analytics -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title"><div class="title-accent" style="background: var(--electric-purple);"></div> Temporal GNN Analytics</span>
                </div>
                <table class="stat-table">
                    <tr><td>Sliding Graph Window</td><td style="color:white;">500 Flows</td></tr>
                    <tr><td>Temporal Recurrent Unit</td><td style="color:var(--neon-cyan);">GRU (h_{t-1} &rarr; h_t)</td></tr>
                    <tr><td>Node Memory State</td><td style="color:var(--emerald-green);">Active Updated</td></tr>
                    <tr><td>Temporal Convolution</td><td style="color:white;">HeteroBipartiteConv</td></tr>
                    <tr><td>Graph Edge Classifier</td><td style="color:var(--electric-purple);">EdgeRiskClassifier</td></tr>
                </table>
            </div>

            <!-- Real-Time Pipeline Latency Breakdown -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title"><div class="title-accent" style="background: var(--emerald-green);"></div> Real-Time Pipeline Latency</span>
                </div>
                <div style="font-family:'JetBrains Mono', monospace; font-size:10px; color:var(--text-muted); line-height:1.6;">
                    Capture Latency   : <span style="color:white;" id="lat-cap">1.25</span> ms<br>
                    Feature Prep      : <span style="color:white;" id="lat-prep">0.65</span> ms<br>
                    XGBoost / AE      : <span style="color:white;">1.80</span> ms<br>
                    Temporal GNN      : <span style="color:white;" id="lat-gnn">6.80</span> ms<br>
                    Risk & Response   : <span style="color:white;">0.20</span> ms<br>
                    <strong>Total Latency     : <span style="color:var(--emerald-green);" id="lat-tot">8.70</span> ms</strong>
                </div>
            </div>

            <!-- System Health Grid -->
            <div class="glass-panel">
                <div class="panel-heading">
                    <span class="panel-title"><div class="title-accent"></div> System Engine Health</span>
                </div>
                <div class="health-grid">
                    <div class="health-pill">Packet Cap <div class="health-dot"></div></div>
                    <div class="health-pill">Flow Extr <div class="health-dot"></div></div>
                    <div class="health-pill">XGBoost <div class="health-dot"></div></div>
                    <div class="health-pill">Autoenc <div class="health-dot"></div></div>
                    <div class="health-pill">Fusion <div class="health-dot"></div></div>
                    <div class="health-pill">TempGraph <div class="health-dot"></div></div>
                    <div class="health-pill">GNN Model <div class="health-dot"></div></div>
                    <div class="health-pill">SHAP XAI <div class="health-dot"></div></div>
                    <div class="health-pill">AttackPath <div class="health-dot"></div></div>
                    <div class="health-pill">Firewall <div class="health-dot"></div></div>
                </div>
            </div>
        </div>
    </div>

    <!-- Node Inspector Modal Drawer -->
    <div id="inspector-modal" class="drawer-modal">
        <span class="drawer-close" onclick="closeInspector()">✕ CLOSE</span>
        <div style="font-family:'Space Grotesk'; font-size:13px; font-weight:700; color:var(--neon-cyan); margin-bottom:6px;" id="insp-title">NODE INSPECTOR</div>
        <div><strong>Entity Type:</strong> <span id="insp-type" style="color:var(--electric-purple);">HOST</span></div>
        <div style="margin-top:4px;"><strong>Entity Address:</strong> <span id="insp-addr">175.45.176.3</span></div>
        <div style="margin-top:4px;"><strong>Threat Level:</strong> <span id="insp-level" style="color:var(--emerald-green);">NORMAL</span></div>
        <div style="margin-top:4px;"><strong>Status:</strong> <span style="color:var(--emerald-green);">MONITORED & SECURED</span></div>
    </div>

    <script>
        const nativeFetch = window.fetch.bind(window);
        window.fetch = (input, init = {}) => {
            const requestUrl = new URL(
                typeof input === 'string' ? input : input.url,
                window.location.href
            );
            const requestMethod = (init.method || input.method || 'GET').toUpperCase();
            if (requestUrl.origin === window.location.origin &&
                ['POST', 'PUT', 'PATCH', 'DELETE'].includes(requestMethod)) {
                const match = document.cookie.match(/(?:^|;\\s*)cybergraph_csrf=([^;]+)/);
                const headers = new Headers(input instanceof Request ? input.headers : undefined);
                new Headers(init.headers || {}).forEach((value, key) => headers.set(key, value));
                if (match) headers.set('X-CSRF-Token', decodeURIComponent(match[1]));
                init = { ...init, credentials: 'same-origin', headers };
            }
            return nativeFetch(input, init);
        };

        const canvas = document.getElementById('graph-canvas');
        const ctx = canvas.getContext('2d');
        const sparkCanvas = document.getElementById('sparkline-canvas');
        const sctx = sparkCanvas.getContext('2d');

        function resizeCanvas() {
            canvas.width = canvas.parentElement.clientWidth;
            canvas.height = canvas.parentElement.clientHeight;
            sparkCanvas.width = sparkCanvas.parentElement.clientWidth;
            sparkCanvas.height = 45;
        }
        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();

        let nodes = [], edges = [], particles = [];
        let nodePosMap = {};
        let riskHistory = [0.05];

        function ipToNum(ip) {
            const clean = String(ip).replace(/^(EXT|GW|PENDING):/, '');
            const parts = clean.split('.').map(Number);
            if (parts.length === 4 && !parts.some(isNaN)) {
                return (parts[0] << 24) + (parts[1] << 16) + (parts[2] << 8) + parts[3];
            }
            return clean;
        }

        function sortNodes(nodeList) {
            return [...nodeList].sort((a, b) => {
                const numA = ipToNum(a.label);
                const numB = ipToNum(b.label);
                if (typeof numA === 'number' && typeof numB === 'number') {
                    return numA - numB;
                }
                return String(a.label).localeCompare(String(b.label));
            });
        }

        function drawSparkline() {
            sctx.clearRect(0, 0, sparkCanvas.width, sparkCanvas.height);
            if (riskHistory.length < 2) return;

            sctx.beginPath();
            const step = sparkCanvas.width / (riskHistory.length - 1);
            riskHistory.forEach((r, i) => {
                const x = i * step;
                const y = sparkCanvas.height - (r * sparkCanvas.height * 0.8 + 4);
                if (i === 0) sctx.moveTo(x, y);
                else sctx.lineTo(x, y);
            });
            sctx.strokeStyle = '#00f0ff';
            sctx.lineWidth = 2;
            sctx.stroke();
        }

        function drawStage() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            const marginX = Math.max(130, Math.min(200, canvas.width * 0.28));
            const hostX = marginX;
            const serviceX = canvas.width - marginX;

            // Bipartite Column Guides
            ctx.strokeStyle = 'rgba(0, 240, 255, 0.12)';
            ctx.setLineDash([4, 4]);
            ctx.beginPath(); ctx.moveTo(hostX, 0); ctx.lineTo(hostX, canvas.height); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(serviceX, 0); ctx.lineTo(serviceX, canvas.height); ctx.stroke();
            ctx.setLineDash([]);

            // Column Header Titles
            ctx.fillStyle = 'rgba(148, 163, 184, 0.5)';
            ctx.font = '700 9px "Space Grotesk", sans-serif';
            ctx.textAlign = 'right';
            ctx.fillText('DEVICES & TRAFFIC SOURCES (SERVER / GATEWAY / EXTERNAL)', hostX - 16, 22);
            ctx.textAlign = 'left';
            ctx.fillText('SERVICES / TARGET PORTS', serviceX + 16, 22);

            // Draw Restrained Curved / Straight Edges
            // STRICT SEVERITY ENFORCEMENT: Edge color must follow authoritative level/color.
            // Level 1 = normal green/cyan, Level 2 = suspicious amber, Level 3 = critical red.
            edges.forEach(e => {
                let edgeColor = 'rgba(0, 255, 157, 0.35)';
                let lineWidth = 1.5;

                if (e.color === 'critical' || e.level === 'CRITICAL') {
                    edgeColor = 'rgba(255, 0, 85, 0.85)';
                    lineWidth = 2.5;
                } else if (e.color === 'suspicious' || e.level === 'SUSPICIOUS') {
                    edgeColor = 'rgba(255, 183, 0, 0.65)';
                    lineWidth = 2;
                }

                // Underlay glow only for genuine critical Level 3 edges
                if (e.color === 'critical' || e.level === 'CRITICAL') {
                    ctx.beginPath();
                    ctx.moveTo(e.x1, e.y1);
                    ctx.quadraticCurveTo(e.controlX, e.controlY, e.x2, e.y2);
                    ctx.strokeStyle = 'rgba(255, 0, 85, 0.2)';
                    ctx.lineWidth = lineWidth + 4;
                    ctx.stroke();
                }

                ctx.beginPath();
                ctx.moveTo(e.x1, e.y1);
                ctx.quadraticCurveTo(e.controlX, e.controlY, e.x2, e.y2);
                ctx.strokeStyle = edgeColor;
                ctx.lineWidth = lineWidth;
                ctx.stroke();
            });

            // Flow Particles along Bezier / Straight Curves
            particles.forEach(p => {
                p.progress += p.speed;
                if (p.progress >= 1.0) p.progress = 0.0;
                const t = p.progress;
                const invT = 1 - t;
                const currX = invT * invT * p.x1 + 2 * invT * t * p.controlX + t * t * p.x2;
                const currY = invT * invT * p.y1 + 2 * invT * t * p.controlY + t * t * p.y2;

                ctx.beginPath();
                ctx.arc(currX, currY, (p.color === 'critical' || p.level === 'CRITICAL') ? 4.5 : 3, 0, Math.PI * 2);
                let pColor = '#00f0ff';
                if (p.color === 'critical' || p.level === 'CRITICAL') pColor = '#ff0055';
                else if (p.color === 'suspicious' || p.level === 'SUSPICIOUS') pColor = '#ffb700';
                ctx.fillStyle = pColor;
                ctx.shadowColor = pColor;
                ctx.shadowBlur = 6;
                ctx.fill();
                ctx.shadowBlur = 0;
            });

            // Draw Nodes
            nodes.forEach(n => {
                const isCritical = (n.color === 'critical' || n.threat_level === 'CRITICAL');
                const isSuspicious = (n.color === 'suspicious' || n.threat_level === 'SUSPICIOUS' || n.type === 'PENDING');

                // Node radius: HOST=8, GATEWAY=8, PENDING=8, EXTERNAL=7, SERVICE=6
                const radius = (n.type === 'HOST' || n.type === 'GATEWAY' || n.type === 'PENDING') ? 8 : (n.type === 'EXTERNAL' ? 7 : 6);

                // Pulsing / glowing outer ring for Critical or Suspicious HOST / PENDING nodes
                if (n.type === 'HOST' || n.type === 'PENDING') {
                    if (isCritical) {
                        ctx.beginPath();
                        ctx.arc(n.x, n.y, radius + 5, 0, Math.PI * 2);
                        ctx.strokeStyle = 'rgba(255, 0, 85, 0.8)';
                        ctx.lineWidth = 2;
                        ctx.stroke();
                    } else if (isSuspicious) {
                        ctx.beginPath();
                        ctx.arc(n.x, n.y, radius + 4, 0, Math.PI * 2);
                        ctx.strokeStyle = 'rgba(255, 183, 0, 0.6)';
                        ctx.lineWidth = 1.5;
                        ctx.stroke();
                    }
                }

                let nodeColor;
                if (n.type === 'SERVICE') {
                    nodeColor = '#b026ff';
                } else if (n.type === 'GATEWAY') {
                    nodeColor = '#818cf8';
                } else if (n.type === 'PENDING') {
                    nodeColor = '#ffb700'; // Amber for pending
                } else if (n.type === 'BLOCKED') {
                    nodeColor = '#64748b'; // Muted slate for blocked static marker
                } else if (n.type === 'EXTERNAL') {
                    if (isCritical) nodeColor = '#ff0055';
                    else if (isSuspicious) nodeColor = '#ffb700';
                    else nodeColor = '#38bdf8'; // Sky blue for external traffic endpoints
                } else {
                    // HOST (Server and Approved Viewers retain their identity styling; only incident edges turn red)
                    nodeColor = n.is_server ? '#00f0ff' : '#00ff9d'; // Cyan for Server, Emerald for Viewer
                }

                if (n.type === 'GATEWAY') {
                    // Distinct diamond/square icon for Gateway
                    ctx.beginPath();
                    ctx.rect(n.x - radius, n.y - radius, radius * 2, radius * 2);
                    ctx.fillStyle = nodeColor;
                    ctx.shadowColor = nodeColor;
                    ctx.shadowBlur = 8;
                    ctx.fill();
                    ctx.shadowBlur = 0;
                    ctx.strokeStyle = '#c7d2fe';
                    ctx.lineWidth = 1.5;
                    ctx.stroke();
                } else if (n.type === 'BLOCKED') {
                    // Muted node with dashed crimson border
                    ctx.beginPath();
                    ctx.arc(n.x, n.y, radius, 0, Math.PI * 2);
                    ctx.fillStyle = nodeColor;
                    ctx.fill();
                    ctx.setLineDash([3, 3]);
                    ctx.strokeStyle = '#ff0055';
                    ctx.lineWidth = 2;
                    ctx.stroke();
                    ctx.setLineDash([]);
                } else {
                    ctx.beginPath();
                    ctx.arc(n.x, n.y, radius, 0, Math.PI * 2);
                    ctx.fillStyle = nodeColor;
                    ctx.shadowColor = nodeColor;
                    ctx.shadowBlur = (isCritical || isSuspicious || n.type === 'HOST' || n.is_server) ? 10 : 4;
                    ctx.fill();
                    ctx.shadowBlur = 0;
                }

                // Extra ring for Server device
                if (n.is_server) {
                    ctx.beginPath();
                    ctx.arc(n.x, n.y, radius + 3, 0, Math.PI * 2);
                    ctx.strokeStyle = '#00f0ff';
                    ctx.lineWidth = 1.5;
                    ctx.stroke();
                }

                // Labels
                ctx.font = '600 11px "JetBrains Mono", monospace';
                if (n.type === 'HOST' || n.type === 'GATEWAY' || n.type === 'PENDING' || n.type === 'EXTERNAL' || n.type === 'LAN_ENDPOINT' || n.type === 'BLOCKED') {
                    ctx.textAlign = 'right';
                    ctx.lineWidth = 3;
                    ctx.strokeStyle = '#070a11';

                    let displayLabel = n.label;
                    if (n.type === 'HOST') {
                        displayLabel = n.is_server ? `${n.label} [Server (My Laptop)]` : `${n.label} [Approved Viewer]`;
                    } else if (n.type === 'GATEWAY') {
                        displayLabel = n.label.replace(/^GW:/, '') + ' [Gateway]';
                    } else if (n.type === 'PENDING') {
                        displayLabel = n.label.replace(/^PENDING:/, '') + ' [Pending]';
                    } else if (n.type === 'BLOCKED') {
                        displayLabel = n.label.replace(/^BLOCKED:/, '') + ' [BLOCKED]';
                    } else if (n.type === 'LAN_ENDPOINT') {
                        displayLabel = n.label.replace(/^LAN:/, '') + ' [Untrusted LAN]';
                    } else if (n.type === 'EXTERNAL') {
                        displayLabel = n.label.replace(/^EXT:/, '') + ' [External]';
                    }

                    ctx.strokeText(displayLabel, n.x - 16, n.y + 4);

                    let textColor = '#f8fafc';
                    if (n.is_server) textColor = '#00f0ff';
                    else if (n.type === 'HOST') textColor = '#00ff9d';
                    else if (n.type === 'GATEWAY') textColor = '#c7d2fe';
                    else if (n.type === 'PENDING') textColor = '#ffe066';
                    else if (n.type === 'BLOCKED') textColor = '#ff4d7d';
                    else if (n.type === 'EXTERNAL') textColor = '#bae6fd';
                    else if (isCritical) textColor = '#ff4d7d';
                    else if (isSuspicious) textColor = '#ffe066';

                    ctx.fillStyle = textColor;
                    ctx.fillText(displayLabel, n.x - 16, n.y + 4);
                } else {
                    ctx.textAlign = 'left';
                    ctx.lineWidth = 3;
                    ctx.strokeStyle = '#070a11';
                    ctx.strokeText(n.label, n.x + 16, n.y + 4);
                    ctx.fillStyle = '#e2e8f0';
                    ctx.fillText(n.label, n.x + 16, n.y + 4);
                }
            });

            requestAnimationFrame(drawStage);
        }
        requestAnimationFrame(drawStage);

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const mouseY = e.clientY - rect.top;

            nodes.forEach(n => {
                const dist = Math.hypot(n.x - mouseX, n.y - mouseY);
                if (dist <= 20) {
                    let displayAddr = n.label;
                    let displayRole = n.type;
                    if (n.type === 'HOST') {
                        displayRole = n.is_server ? 'PRIMARY SERVER (This Laptop)' : 'APPROVED VIEWER DEVICE';
                    } else if (n.type === 'GATEWAY') {
                        displayAddr = n.label.replace(/^GW:/, '') + ' (Default Gateway)';
                        displayRole = 'LOCAL NETWORK GATEWAY ROUTER';
                    } else if (n.type === 'PENDING') {
                        displayAddr = n.label.replace(/^PENDING:/, '') + ' (Pending Authorization)';
                        displayRole = 'PENDING UNAPPROVED LAN DEVICE';
                    } else if (n.type === 'BLOCKED') {
                        displayAddr = n.label.replace(/^BLOCKED:/, '') + ' (Blocked Source)';
                        displayRole = 'BLOCKED SOURCE (Edges Suppressed)';
                    } else if (n.type === 'LAN_ENDPOINT') {
                        displayAddr = n.label.replace(/^LAN:/, '') + ' (Untrusted LAN Endpoint)';
                        displayRole = 'UNTRUSTED LAN ENDPOINT (Observed in Incident)';
                    } else if (n.type === 'EXTERNAL') {
                        displayAddr = n.label.replace(/^EXT:/, '') + ' (External Traffic Endpoint)';
                        displayRole = 'EXTERNAL INTERNET ENDPOINT (Observed Traffic)';
                    } else if (n.type === 'SERVICE') {
                        displayRole = 'TARGET SERVICE PORT';
                    }

                    document.getElementById('insp-title').innerText = `INSPECTING: ${displayAddr}`;
                    document.getElementById('insp-type').innerText = displayRole;
                    document.getElementById('insp-addr').innerText = displayAddr;
                    document.getElementById('insp-level').innerText = n.threat_level || 'NORMAL';
                    document.getElementById('inspector-modal').style.display = 'block';
                }
            });
        });

        function closeInspector() {
            document.getElementById('inspector-modal').style.display = 'none';
        }

        function csrfHeaders(headers = {}) {
            const cookie = document.cookie.split('; ').find(item =>
                item.startsWith('cybergraph_csrf=')
            );
            if (!cookie) throw new Error('CSRF token is unavailable; refresh the page and retry.');
            return {
                ...headers,
                'X-CSRF-Token': decodeURIComponent(cookie.slice('cybergraph_csrf='.length))
            };
        }

         async function executeRealBlock(targetIp, incidentId) {
    if (!window.confirm(
        `Confirm DRY-RUN block for source IP ${targetIp}? No OS firewall rule will be applied.`
    )) return;
    try {
        const res = await fetch("/api/execute_real_block", {
            method: "POST",
            headers: csrfHeaders({
                "Content-Type": "application/json"
            }),
            body: JSON.stringify({ ip: targetIp, incident_id: incidentId })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.message || "Firewall block failed.");
        }

        alert(`[ADMIN DRY-RUN RESPONSE]:\n${data.message || data.status}`);
        await updateDashboard();
        await refreshIncidentHistory();

    } catch (error) {
        console.error("Firewall block error:", error);
        alert(`Firewall block failed: ${error.message}`);
    }
}


async function unblockIp(targetIp) {
    if (!window.confirm(
        `Confirm DRY-RUN unblock for IP ${targetIp}?`
    )) return;
    try {
        const res = await fetch("/api/unblock_ip", {
            method: "POST",
            headers: csrfHeaders({
                "Content-Type": "application/json"
            }),
            body: JSON.stringify({ ip: targetIp })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.message || "Unblock failed.");
        }

        alert(
            `[ADMIN UNBLOCK RESULT]:\n${data.message || data.status}`
        );
        await updateDashboard();
        await refreshIncidentHistory();

    } catch (error) {
        console.error("Firewall unblock error:", error);
        alert(`Firewall unblock failed: ${error.message}`);
    }
}

        function escapeHtml(value) {
            return String(value).replace(/[&<>"']/g, char => ({
                '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
            })[char]);
        }

        async function updateDeviceAccessSection() {
            try {
                const res = await fetch('/api/device_requests');
                const data = await res.json();
                const authContainer = document.getElementById('auth-device-list');
                const pendContainer = document.getElementById('pending-device-list');
                if (!authContainer || !pendContainer) return;

                const isAdmin = !!data.is_admin;

                let authHtml = '';
                if (data.authorized_devices && data.authorized_devices.length > 0) {
                    data.authorized_devices.forEach(dev => {
                        let actionHtml = '';
                        if (dev.is_server) {
                            actionHtml = '<span style="color:var(--neon-cyan); font-size:8px; font-weight:700;">SERVER · ONLINE</span>';
                        } else {
                            const statusBadge = '<span style="color:var(--emerald-green); font-size:8px; font-weight:700; margin-right:6px;">APPROVED VIEWER · ONLINE</span>';
                            actionHtml = statusBadge + (isAdmin ? `<button class="cyber-btn" style="padding:2px 6px; font-size:8px; background:var(--critical-crimson); color:white; width:auto; margin:0;" onclick="revokeDevice('${dev.device_id}')">REVOKE</button>` : '');
                        }
                        const devLabel = escapeHtml(dev.is_server ? 'CyberGraph Server' : (dev.device_name || 'Approved Device'));
                        const clientIp = escapeHtml(dev.client_ip || '');
                        authHtml += `
                            <div style="display:flex; justify-content:space-between; align-items:center; padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.05);">
                                <div>
                                    <span style="color:var(--emerald-green); font-weight:700;">${clientIp}</span>
                                    <span style="color:var(--text-muted); font-size:8px;"> (${devLabel})</span>
                                </div>
                                <div>
                                    ${actionHtml}
                                </div>
                            </div>
                        `;
                    });
                } else {
                    authHtml = '<div style="font-size:9px; color:var(--text-muted);">No authorized devices</div>';
                }
                authContainer.innerHTML = authHtml;

                let pendHtml = '';
                if (data.pending_requests && data.pending_requests.length > 0) {
                    data.pending_requests.forEach(req => {
                        let actionHtml = '';
                        if (isAdmin) {
                            actionHtml = `<button class="cyber-btn" style="padding:2px 6px; font-size:8px; background:var(--emerald-green); color:black; width:auto; margin:0;" onclick="approveDevice('${req.request_id}')">APPROVE</button>
                                <button class="cyber-btn" style="padding:2px 6px; font-size:8px; background:var(--critical-crimson); color:white; width:auto; margin:0;" onclick="rejectDevice('${req.request_id}')">REJECT</button>`;
                        }
                        const requestIp = escapeHtml(req.client_ip || '');
                        const requestName = escapeHtml(req.device_name || 'Viewer device');
                        pendHtml += `
                            <div style="display:flex; justify-content:space-between; align-items:center; padding:4px 0; border-bottom:1px solid rgba(255,255,255,0.05);">
                                <div>
                                    <span style="color:var(--warning-amber); font-weight:700;">${requestIp}</span>
                                    <span style="color:var(--text-muted); font-size:8px;"> ${requestName} · PENDING</span>
                                </div>
                                <div>
                                    ${actionHtml}
                                </div>
                            </div>
                        `;
                    });
                } else {
                    pendHtml = '<div style="font-size:9px; color:var(--text-muted);">No pending requests</div>';
                }
                pendContainer.innerHTML = pendHtml;
            } catch(e) {
                console.error("Device access UI error", e);
            }
        }

        async function approveDevice(reqId) {
            const response = await fetch('/api/approve_device', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ request_id: reqId })
            });
            if (!response.ok) {
                const result = await response.json();
                alert(result.message || 'Device approval failed.');
                return;
            }
            updateDeviceAccessSection();
            updateDashboard();
        }

        async function rejectDevice(reqId) {
            const response = await fetch('/api/reject_device', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ request_id: reqId })
            });
            if (!response.ok) {
                const result = await response.json();
                alert(result.message || 'Device rejection failed.');
                return;
            }
            updateDeviceAccessSection();
        }

        async function revokeDevice(devId) {
            const response = await fetch('/api/revoke_device', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ device_id: devId })
            });
            if (!response.ok) {
                const result = await response.json();
                alert(result.message || 'Device revocation failed.');
                return;
            }
            updateDeviceAccessSection();
            updateDashboard();
        }

        async function fetchStreamStep() {
            const res = await fetch('/api/stream_step');
            if (res.status === 401 || res.status === 403) {
                if (window.streamPollTimer) clearInterval(window.streamPollTimer);
                window.streamPollTimer = null;
                await refreshAuthStatus();
                return;
            }
            if (!res.ok) throw new Error(`Dashboard request failed (${res.status}).`);
            const data = await res.json();
            updateDeviceAccessSection();

            if (data.state_version) {
                document.getElementById('version-tag').innerText = `STATE V: ${data.state_version}`;
            }

            document.getElementById('val-total').innerText = data.stats.total_flows;
            document.getElementById('val-l1').innerText = data.stats.level1_normal;
            document.getElementById('val-l2').innerText = data.stats.level2_suspicious;
            document.getElementById('val-l3').innerText = data.stats.level3_critical;
            document.getElementById('val-hosts').innerText = data.stats.active_hosts;
            document.getElementById('val-services').innerText = data.stats.active_services;
            document.getElementById('val-risk').innerText = data.stats.current_risk.toFixed(4);

            const dsBadge = document.getElementById('ds-badge');
            const graphTitle = document.getElementById('graph-panel-title');
            dsBadge.innerText = `● DATA SOURCE: ${data.stats.current_data_source}`;
            const sourceCounts = data.source_metrics && data.source_metrics.current_batch_flows || {};
            document.getElementById('source-metrics').innerText =
                Object.entries(sourceCounts).map(([source, count]) => `${source}: ${count}`).join(' · ');
            const capture = data.server_status && data.server_status.capture;
            if (capture) {
                const adapterName = capture.friendly_name || capture.selected_interface || capture.iface || 'Wi-Fi Adapter';
                document.getElementById('cap-iface').innerText = adapterName;
                const capStatusEl = document.getElementById('cap-status');
                if (capture.running) {
                    capStatusEl.innerText = 'ACTIVE';
                    capStatusEl.style.color = 'var(--emerald-green)';
                } else {
                    capStatusEl.innerText = `LIVE CAPTURE UNAVAILABLE · ${capture.last_error || 'Stopped'}`;
                    capStatusEl.style.color = 'var(--critical-crimson)';
                }
                const captureStatus = capture.running
                    ? `LIVE CAPTURE · ${adapterName} · ${capture.packets} packets · ${capture.flows_finalized} flows`
                    : `LIVE CAPTURE UNAVAILABLE · ${capture.last_error || 'not running'}`;
                const syntheticCount = data.synthetic_status
                    ? data.synthetic_status.processed_flows : 0;
                document.getElementById('capture-status').innerText =
                    `${captureStatus} · SYNTHETIC TEST FLOWS ${syntheticCount}`;
            }

            if (data.stats.live_buffer_count !== undefined) {
                const isDatasetMode = (data.mode === 'offline' || data.mode === 'attack');
                if (isDatasetMode && data.dataset_stats) {
                    const dsPkts = Number(data.dataset_stats.packets || 0);
                    const dsFlows = Number(data.dataset_stats.flows || 0);
                    document.getElementById('cap-buf').innerText = `${dsPkts} Packets · ${dsFlows} Flows`;
                } else {
                    const pktCount = (capture && capture.packets !== undefined) ? capture.packets : data.stats.live_buffer_count;
                    const flowCount = (capture && capture.flows_finalized !== undefined) ? capture.flows_finalized : data.stats.live_buffer_count;
                    document.getElementById('cap-buf').innerText = `${pktCount} Packets · ${flowCount} Flows`;
                }
            }

            if (data.mode === 'attack') {
                document.getElementById('btn-attack').style.boxShadow = '0 0 15px rgba(255, 0, 85, 0.6)';
                document.getElementById('btn-normal').style.boxShadow = 'none';
                document.getElementById('btn-offline').style.boxShadow = 'none';
            } else if (data.mode === 'offline') {
                document.getElementById('btn-offline').style.boxShadow = '0 0 15px rgba(0, 240, 255, 0.6)';
                document.getElementById('btn-normal').style.boxShadow = 'none';
                document.getElementById('btn-attack').style.boxShadow = 'none';
            } else {
                document.getElementById('btn-normal').style.boxShadow = '0 0 15px rgba(0, 255, 157, 0.6)';
                document.getElementById('btn-attack').style.boxShadow = 'none';
                document.getElementById('btn-offline').style.boxShadow = 'none';
            }

            if (data.stats.current_data_source.includes('LIVE')) {
                if (data.stats.current_data_source.includes('UNAVAILABLE')) {
                    dsBadge.style.color = 'var(--warning-amber)';
                    dsBadge.style.borderColor = 'var(--warning-amber)';
                    if (graphTitle) graphTitle.innerHTML = `<div class="title-accent" style="background:var(--warning-amber);"></div> Live Capture Unavailable`;
                } else {
                    dsBadge.style.color = 'var(--emerald-green)';
                    dsBadge.style.borderColor = 'var(--emerald-green)';
                    if (graphTitle) graphTitle.innerHTML = `<div class="title-accent" style="background:var(--emerald-green);"></div> Online Capture Bipartite Graph Radar (HOST ↔ SERVICE)`;
                }
            } else if (data.stats.current_data_source.includes('ATTACK')) {
                dsBadge.style.color = 'var(--critical-crimson)';
                dsBadge.style.borderColor = 'var(--critical-crimson)';
                if (graphTitle) graphTitle.innerHTML = `<div class="title-accent" style="background:var(--critical-crimson);"></div> Replay Attack Bipartite Graph Radar (HOST ↔ SERVICE)`;
            } else {
                dsBadge.style.color = 'var(--neon-cyan)';
                dsBadge.style.borderColor = 'var(--neon-cyan)';
                if (graphTitle) graphTitle.innerHTML = `<div class="title-accent"></div> Offline Bipartite Graph Radar (NF-UNSW-NB15)`;
            }

            // Update Blocked Sources panel
            const blockedListEl = document.getElementById('blocked-sources-list');
            if (blockedListEl) {
                const blockedObj = data.blocked_sources || {};
                const blockedIps = Object.keys(blockedObj);
                if (blockedIps.length === 0) {
                    blockedListEl.innerHTML = '<div style="font-size:9px; color:var(--text-muted);">None</div>';
                } else {
                    blockedListEl.innerHTML = blockedIps.map(ip => {
                        const info = blockedObj[ip] || {};
                        const statusTxt = escapeHtml(info.display_status || (info.dry_run ? 'BLOCKED — DRY RUN' : 'BLOCKED'));
                        const levelTxt = escapeHtml(info.level || 'Level 3');
                        const tsStr = info.timestamp ? new Date(info.timestamp * 1000).toLocaleTimeString() : '';
                        return `<div style="padding:3px 0; border-bottom:1px solid rgba(255,255,255,0.05); color:#ff4d7d;"><strong>${escapeHtml(ip)}</strong> — ${statusTxt} — ${levelTxt}${tsStr ? ' — ' + escapeHtml(tsStr) : ''}</div>`;
                    }).join('');
                }
            }

            if (data.latencies) {
                document.getElementById('lat-cap').innerText = data.latencies.capture.toFixed(2);
                document.getElementById('lat-prep').innerText = data.latencies.feature_prep.toFixed(2);
                document.getElementById('lat-gnn').innerText = data.latencies.gnn_infer.toFixed(2);
                document.getElementById('lat-tot').innerText = data.latencies.total.toFixed(2);
                document.getElementById('val-lat').innerText = `${data.latencies.total.toFixed(2)} ms`;
            }

            if (data.pipeline_metrics) {
                document.getElementById('m-xgb').innerText = data.pipeline_metrics.xgb_prob.toFixed(4);
                document.getElementById('m-ae').innerText = data.pipeline_metrics.ae_score.toFixed(4);
                document.getElementById('m-fus').innerText = data.pipeline_metrics.fusion_score.toFixed(4);
                document.getElementById('m-gnn').innerText = data.pipeline_metrics.gnn_risk.toFixed(4);
                document.getElementById('m-fin').innerText = data.pipeline_metrics.final_tier;
            }

            if (data.stats.risk_history) {
                riskHistory = data.stats.risk_history;
                drawSparkline();
            }

            const feed = document.getElementById('alert-feed');
            feed.innerHTML = '';

            const allEvents = [
                ...(data.evals || []),
                ...(data.synthetic_evals || [])
            ];
            const mitrePanel = document.getElementById('mitre-panel');
            if (mitrePanel) {
                const mCounts = {};
                allEvents.forEach(ev => {
                    (ev.mitre_mappings || []).forEach(m => {
                        if (m && m.technique_id) {
                            const key = `${m.technique_id} ${m.technique_name || ''}`.trim();
                            mCounts[key] = (mCounts[key] || 0) + 1;
                        }
                    });
                });
                const mEntries = Object.entries(mCounts).sort((a, b) => b[1] - a[1]);
                mitrePanel.innerHTML = mEntries.length
                    ? mEntries.map(([label, cnt]) => `<div style="padding:2px 4px;">${escapeHtml(label)} · ${cnt}×</div>`).join('')
                    : '<div style="padding:4px;">No mapped techniques in current window.</div>';
            }
            const isDatasetView = (data.mode === 'offline' || data.mode === 'attack');
            const elevatedEvents = allEvents.filter(ev => !(ev.level && ev.level.includes('Level 1')));
            const normalEvents = allEvents.filter(ev => ev.level && ev.level.includes('Level 1'));
            const displayEvents = isDatasetView
                ? allEvents.slice(0, 25)
                : (elevatedEvents.length > 0 ? elevatedEvents : normalEvents.slice(0, 3));
            displayEvents.forEach(ev => {
                const isNormal = ev.level && ev.level.includes('Level 1');
                const isSynthetic = ev.source_type === 'SYNTHETIC_FLOW';
                const card = document.createElement('div');
                card.className = `threat-card ${isNormal ? 'lvl-1' : (ev.level.includes('Level 2') ? 'lvl-2' : 'lvl-3')} ${isSynthetic ? 'synthetic' : ''}`;
                const endpointDetails = `${escapeHtml(ev.source_ip || ev.source_host || 'unknown')}:${escapeHtml(ev.source_port ?? '?')} → ${escapeHtml(ev.destination_ip || ev.target_service || 'unknown')}:${escapeHtml(ev.destination_port ?? '?')} · ${escapeHtml(ev.protocol ?? '?')}`;
                const confidence = ev.model_confidence || {};
                const confidenceDetails = [
                    ['XGB', confidence.xgb_probability],
                    ['AE', confidence.autoencoder_score],
                    ['FUSION', confidence.fusion_score],
                    ['RISK', confidence.final_risk]
                ].filter(([, value]) => Number.isFinite(Number(value)))
                    .map(([label, value]) => `${label} ${Number(value).toFixed(4)}`)
                    .join(' · ');
                const eventTimestamp = Number(ev.timestamp);
                const timestampText = Number.isFinite(eventTimestamp)
                    ? new Date(eventTimestamp < 1e11 ? eventTimestamp * 1000 : eventTimestamp).toLocaleString()
                    : 'time unavailable';

                let html = `
                    <div style="display:flex; justify-space-between; margin-bottom:4px;">
                        <strong>${escapeHtml(ev.level || 'Detection')}</strong>
                        <span style="background:${ev.badge_color}; color:#000; padding:2px 6px; border-radius:4px; font-weight:700;">Risk: ${ev.risk_score.toFixed(4)}</span>
                    </div>
                    <div style="color:var(--neon-cyan); font-size:9px;">SOURCE: ${escapeHtml(ev.source_type || 'UNKNOWN')}${ev.incident_id ? ' · ID: ' + escapeHtml(ev.incident_id) : ''}</div>
                    <div><strong>Src:</strong> ${escapeHtml(ev.source_host || 'unknown')} &rarr; <strong>Dst:</strong> ${escapeHtml(ev.target_service || 'unknown')}</div>
                    <div style="font-size:9px;color:var(--text-muted);">${endpointDetails}</div>
                    <div style="font-size:9px;color:var(--text-muted);">TIER: ${escapeHtml(ev.risk_tier || (isNormal ? 'NORMAL' : 'CRITICAL'))} · ATTACK: ${escapeHtml(ev.attack_type || 'Unknown')}${ev.dataset_label ? ' · DATASET: ' + escapeHtml(ev.dataset_label) : ''} · SEEN ${Number(ev.occurrences || 1)}×</div>
                    <div style="font-size:9px;color:var(--text-muted);">${escapeHtml(timestampText)} · ${escapeHtml(confidenceDetails || 'model confidence unavailable')}</div>
                    <div style="margin-top:4px; color:var(--text-muted);">${escapeHtml(ev.summary || '')}</div>
                `;
                if (isSynthetic && ev.model_results) {
                    html += `<div style="font-size:9px; color:var(--text-muted);">XGB ${ev.model_results.xgb_prob.toFixed(4)} · AE ${ev.model_results.ae_score.toFixed(4)} · Fusion ${ev.model_results.fusion_score.toFixed(4)} · GNN ${ev.model_results.gnn_risk.toFixed(4)}</div>`;
                }

                if (!isNormal) {
                    const xai = ev.xai_explanation || {};
                    const reasons = Array.isArray(xai.why_this_attack_reasons)
                        ? xai.why_this_attack_reasons : [];
                    const shapFeatures = Array.isArray(xai.shap_top_features)
                        ? xai.shap_top_features : [];
                    const maxAbsShap = shapFeatures.reduce((m, [, v]) => Math.max(m, Math.abs(Number(v) || 0)), 0) || 1;
                    const shapHtml = shapFeatures.length
                        ? `<div style="margin-top:4px;"><strong>SHAP feature contributions</strong><div style="font-size:8px; color:var(--text-muted); margin-bottom:2px;">+ increases attack risk · − decreases attack risk</div>${shapFeatures.map(([name, value]) => {
                            const v = Number(value) || 0;
                            const signStr = (v >= 0 ? '+' : '') + v.toFixed(4);
                            const pct = Math.max(6, Math.round((Math.abs(v) / maxAbsShap) * 100));
                            const color = v >= 0 ? 'var(--critical-crimson)' : 'var(--emerald-green)';
                            const dirLabel = v >= 0 ? '↑ attack' : '↓ benign';
                            return `<div style="margin:2px 0; font-size:9px;"><div style="display:flex; justify-content:space-between; gap:6px;"><span>${escapeHtml(name)}</span><span style="color:${color}; font-weight:700;">${signStr} (${dirLabel})</span></div><div style="width:100%; height:3px; background:rgba(255,255,255,0.1); border-radius:2px; overflow:hidden;"><div style="width:${pct}%; height:100%; background:${color};"></div></div></div>`;
                        }).join('')}</div>`
                        : '<div style="margin-top:4px;">SHAP unavailable for this event; no SHAP values shown.</div>';
                    html += `
                        <div class="why-attack-box">
                            <div class="why-title">${xai.status === 'XAI_UNAVAILABLE' ? 'EXPLAINABILITY UNAVAILABLE' : (xai.shap_available ? 'SHAP + MODEL SALIENCY' : 'MODEL SALIENCY · SHAP UNAVAILABLE')}</div>
                            ${reasons.map(r => `<div>${escapeHtml(r)}</div>`).join('')}
                            ${shapHtml}
                        </div>
                    `;
                }

                if (!isNormal && ev.bipartite_attack_chain) {
                    html += `<div style="margin-top:6px; font-family:'JetBrains Mono'; font-size:10px; color:#ff99bb;"><strong>Attack Chain:</strong><br>${ev.bipartite_attack_chain.join(' &rarr; ')}</div>`;
                }

                if (!isNormal && ev.mitre_mappings && ev.mitre_mappings.length > 0) {
                    html += `<div class="mitre-section">`;
                    html += `<div style="color:var(--mitre-blue); font-weight:700; margin-bottom:4px;">MITRE ATT&CK Techniques Detected:</div>`;
                    ev.mitre_mappings.forEach(m => {
                        const rulePct = (Number(m.rule_match_score ?? m.confidence ?? 0) * 100).toFixed(1);
                        const mlProbHtml = (m.ml_probability !== undefined && m.ml_probability !== null)
                            ? ` <span style="color:var(--text-muted); font-size:8px;">ML prob: ${(Number(m.ml_probability) * 100).toFixed(1)}%</span>`
                            : '';
                        html += `<div style="margin:4px 0;">`;
                        html += `<span class="mitre-badge">${escapeHtml(m.technique_id)}</span> `;
                        html += `<span style="color:var(--text-main);">${escapeHtml(m.technique_name)}</span> `;
                        html += `<span class="mitre-confidence">Rule match: ${rulePct}%</span>${mlProbHtml}`;
                        html += `</div>`;
                        html += `<div class="mitre-rationale">${escapeHtml(m.rationale || '')}</div>`;
                        if (Array.isArray(m.evidence) && m.evidence.length > 0) {
                            html += `<div style="color:var(--text-muted); font-size:8px;">Evidence: ${escapeHtml(m.evidence.join(', '))}</div>`;
                        }
                        if (m.tactic) {
                            html += `<div style="color:var(--text-muted); font-size:8px;">Tactic: ${m.tactic}</div>`;
                        }
                    });
                    html += `</div>`;
                }

                if (!isNormal && ev.recommended_firewall_action) {
                    const fw = ev.recommended_firewall_action;
                    const ipClean = String(fw.target_ip || '');
                    const viewerMode = document.body.classList.contains('viewer');
                    const isLiveIncident = ev.source_type === 'LIVE_CAPTURE';
                    const canRespond = !viewerMode && !!ev.incident_id && isLiveIncident;
                    const isBlocked = (data.blocked_sources && data.blocked_sources[ipClean]) || ev.response_action === 'BLOCK';
                    const isDryRunBlock = data.blocked_sources && data.blocked_sources[ipClean]
                        ? !!data.blocked_sources[ipClean].dry_run
                        : (ev.response_execution_mode === 'SIMULATED_MEMORY_ONLY');
                    const responseLabel = isBlocked
                        ? (isDryRunBlock ? 'BLOCKED — DRY RUN BY ADMIN' : 'BLOCKED BY ADMIN')
                        : (ev.response_action && ev.response_status
                            ? `${ev.response_action} · ${ev.response_status} BY ADMIN`
                            : 'No response recorded');
                    html += `
                        <div style="margin-top:8px;">
                            <strong style="color:var(--critical-crimson);">ADMIN RESPONSE · DRY-RUN</strong>
                            <div>Response: ${escapeHtml(responseLabel)}</div>
                            <div class="cmd-box">${escapeHtml(fw.windows_netsh_rule_preview || '')}</div>
                            ${canRespond
                                ? '<button class="cyber-btn real-fw-btn admin-only block-incident-btn">ADMIN: BLOCK IP (DRY-RUN)</button>'
                                : `<button class="cyber-btn real-fw-btn" disabled aria-disabled="true">${viewerMode ? 'BLOCK IP · VIEW ONLY' : (isLiveIncident ? 'BLOCK IP · INCIDENT UNAVAILABLE' : 'BLOCK IP · LIVE CAPTURE ONLY')}</button>`}
                            ${viewerMode ? '' : `<button class="cyber-btn unblock-btn admin-only" data-ip="${escapeHtml(ipClean)}">ADMIN: UNBLOCK IP</button>`}
                        </div>
                    `;
                }

                card.innerHTML = html;
                const blockButton = card.querySelector('.block-incident-btn');
                if (blockButton) {
                    blockButton.addEventListener('click', () =>
                        executeRealBlock(ev.recommended_firewall_action.target_ip, ev.incident_id)
                    );
                }
                const unblockButton = card.querySelector('.unblock-btn');
                if (unblockButton) {
                    unblockButton.addEventListener('click', () =>
                        unblockIp(unblockButton.dataset.ip)
                    );
                }
                feed.appendChild(card);
            });

            // PERFECT DYNAMIC BIPARTITE GRAPH FIT
            // Left column: HOST + GATEWAY + PENDING + EXTERNAL + BLOCKED nodes  |  Right column: SERVICE nodes
            const hostNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'HOST'));
            const gatewayNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'GATEWAY'));
            const pendingNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'PENDING'));
            const externalNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'EXTERNAL'));
            const blockedNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'BLOCKED'));
            const lanNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'LAN_ENDPOINT'));
            const serviceNodes = sortNodes(data.graph_nodes.filter(n => n.type === 'SERVICE'));

            // All left-side nodes combined (HOSTs first, then GATEWAY, PENDING, EXTERNAL, LAN_ENDPOINT, BLOCKED)
            const leftNodes = [...hostNodes, ...gatewayNodes, ...pendingNodes, ...externalNodes, ...lanNodes, ...blockedNodes];

            const marginX = Math.max(140, Math.min(220, canvas.width * 0.28));
            const hostX = marginX;
            const serviceX = canvas.width - marginX;

            const topPad = 60;
            const bottomPad = 60;
            const availH = canvas.height - topPad - bottomPad;

            const lCount = leftNodes.length;
            const sCount = serviceNodes.length;

            const newNodePosMap = {};

            // Distribute all left-column nodes (HOST + GATEWAY + EXTERNAL) vertically with generous padding
            leftNodes.forEach((n, idx) => {
                const y = lCount <= 1 ? canvas.height / 2 : topPad + idx * (availH / (lCount - 1));
                newNodePosMap[n.label] = { x: hostX, y: y };
            });

            serviceNodes.forEach((s, idx) => {
                const y = sCount <= 1 ? canvas.height / 2 : topPad + idx * (availH / (sCount - 1));
                newNodePosMap[s.label] = { x: serviceX, y: y };
            });

            nodePosMap = newNodePosMap;

            nodes = data.graph_nodes.map(n => ({
                label: n.label,
                type: n.type,
                subtype: n.subtype || n.type,
                is_server: !!n.is_server,
                threat_level: n.threat_level || 'NORMAL',
                color: n.color || 'normal',
                x: nodePosMap[n.label] ? nodePosMap[n.label].x : ((n.type === 'HOST' || n.type === 'GATEWAY' || n.type === 'PENDING' || n.type === 'EXTERNAL' || n.type === 'LAN_ENDPOINT' || n.type === 'BLOCKED') ? hostX : serviceX),
                y: nodePosMap[n.label] ? nodePosMap[n.label].y : canvas.height / 2,
            }));

            // Restrained Edge Routing: Prefer mostly straight lines; small ±12px offset only for multiple overlapping edges between same pair
            const edgePairCounts = {};
            const edgePairIndices = {};

            data.graph_edges.forEach(e => {
                const pairKey = `${e.source_label}->${e.target_label}`;
                edgePairCounts[pairKey] = (edgePairCounts[pairKey] || 0) + 1;
            });

            edges = data.graph_edges.map(e => {
                const pairKey = `${e.source_label}->${e.target_label}`;
                const idx = edgePairIndices[pairKey] || 0;
                edgePairIndices[pairKey] = idx + 1;
                const total = edgePairCounts[pairKey];

                const srcPos = nodePosMap[e.source_label] || { x: hostX, y: canvas.height / 2 };
                const dstPos = nodePosMap[e.target_label] || { x: serviceX, y: canvas.height / 2 };

                const midX = (srcPos.x + dstPos.x) / 2;
                const midY = (srcPos.y + dstPos.y) / 2;

                // Restrained curve offset: 0 for single edges (straight line!), ±14px max for duplicate parallel edges
                let curveOffset = 0;
                if (total > 1) {
                    const rawOffset = (idx - (total - 1) / 2) * 14;
                    curveOffset = Math.max(-18, Math.min(18, rawOffset));
                }

                return {
                    x1: srcPos.x, y1: srcPos.y,
                    x2: dstPos.x, y2: dstPos.y,
                    controlX: midX,
                    controlY: midY + curveOffset,
                    risk: e.risk, color: e.color || 'normal', level: e.level || 'NORMAL'
                };
            });

            particles = edges.map(e => ({
                x1: e.x1, y1: e.y1, x2: e.x2, y2: e.y2,
                controlX: e.controlX, controlY: e.controlY,
                risk: e.risk, color: e.color,
                progress: Math.random(), speed: 0.004 + e.risk * 0.012
            }));
        }

        async function updateDashboard() {
            try {
                await fetchStreamStep();
            } catch (error) {
                document.getElementById('capture-status').innerText =
                    `SERVER UNAVAILABLE · ${error.message}`;
            }
        }

        async function refreshIncidentHistory() {
            const response = await fetch('/api/incidents');
            const result = await response.json();
            if (!response.ok) throw new Error(result.message || 'Incident history request failed.');
            const incidentPanel = document.getElementById('incident-history');
            const incidents = result.incidents || [];
            incidentPanel.innerHTML = incidents.length
                ? incidents.slice(0, 30).map(incident => `
                    <div style="padding:5px 0;border-bottom:1px solid rgba(255,255,255,.08);">
                        <strong>${escapeHtml(incident.severity)} · ${escapeHtml(incident.level || incident.attack_type || 'Detection')}</strong>
                        <div>${escapeHtml(incident.source_type)} · ${escapeHtml(incident.src_ip)}:${escapeHtml(incident.src_port ?? '?')} → ${escapeHtml(incident.dst_ip || 'unknown')}:${escapeHtml(incident.dst_port ?? '?')}</div>
                        <div>Risk ${Number(incident.final_risk_score || 0).toFixed(4)} · ${escapeHtml(incident.response_status)} · ${escapeHtml(incident.created_at)}</div>
                        ${(incident.xai_explanation && incident.xai_explanation.shap_top_features || []).length
                            ? `<div>SHAP: ${incident.xai_explanation.shap_top_features.map(([name, value]) => `${escapeHtml(name)} ${Number(value).toFixed(5)}`).join(' · ')}</div>`
                            : ''}
                    </div>`).join('')
                : 'No persistent Level 2/Level 3 incidents recorded.';
            const actions = result.response_actions || [];
            document.getElementById('response-audit').innerHTML = actions.length
                ? actions.slice(0, 30).map(entry => `
                    <div style="padding:4px 0;border-bottom:1px solid rgba(255,255,255,.08);">
                        ${escapeHtml(entry.actor_role || 'ADMIN')} ${escapeHtml(entry.action)} ${escapeHtml(entry.ip_address)} · ${escapeHtml(entry.status)} · ${escapeHtml(entry.execution_mode)} · ${escapeHtml(entry.message || '')}
                    </div>`).join('')
                : 'No response actions recorded.';
        }

        document.getElementById('btn-normal').addEventListener('click', async () => {
            const response = await fetch('/api/set_mode', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ mode: 'normal' })
            });
            if (!response.ok) return alert((await response.json()).message || 'Mode change failed.');
            updateDashboard();
        });
        document.getElementById('btn-offline').addEventListener('click', async () => {
            const response = await fetch('/api/set_mode', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ mode: 'offline' })
            });
            if (!response.ok) return alert((await response.json()).message || 'Mode change failed.');
            updateDashboard();
        });
        document.getElementById('btn-attack').addEventListener('click', async () => {
            const response = await fetch('/api/set_mode', {
                method: 'POST',
                headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify({ mode: 'attack' })
            });
            if (!response.ok) return alert((await response.json()).message || 'Mode change failed.');
            updateDashboard();
        });

        async function refreshAuthStatus() {
            const message = document.getElementById('auth-message');
            try {
                const response = await fetch('/api/auth/status');
                const status = await response.json();
                if (status.authenticated) {
                    if (window.authStatusTimer) clearInterval(window.authStatusTimer);
                    window.authStatusTimer = null;
                    if (!window.incidentRefreshTimer) {
                        refreshIncidentHistory().catch(error =>
                            console.error('Incident history unavailable', error)
                        );
                        window.incidentRefreshTimer = setInterval(
                            () => refreshIncidentHistory().catch(error =>
                                console.error('Incident history unavailable', error)
                            ),
                            15000
                        );
                    }
                    document.getElementById('access-gate').style.display = 'none';
                    document.body.classList.toggle('viewer', status.role === 'viewer');
                    document.getElementById('auth-role').innerText =
                        status.role === 'admin' ? 'ADMIN' : 'VIEWER · READ ONLY';
                    document.getElementById('logout-button').innerText =
                        status.role === 'admin' ? 'Sign out' : 'Forget this device';
                    message.innerText = '';
                    if (!window.streamPollTimer) {
                        await updateDashboard();
                        window.streamPollTimer = setInterval(updateDashboard, 750);
                    }
                    return status;
                }

                document.getElementById('access-gate').style.display = 'flex';
                document.getElementById('auth-role').innerText = '';
                if (window.incidentRefreshTimer) clearInterval(window.incidentRefreshTimer);
                window.incidentRefreshTimer = null;
                message.innerText = status.access_status === 'pending'
                    ? 'Viewer access request is pending administrator approval.'
                    : 'Sign in as administrator or request view-only access.';
                if (!window.authStatusTimer) {
                    window.authStatusTimer = setInterval(refreshAuthStatus, 5000);
                }
                return status;
            } catch (error) {
                document.getElementById('access-gate').style.display = 'flex';
                if (window.incidentRefreshTimer) clearInterval(window.incidentRefreshTimer);
                window.incidentRefreshTimer = null;
                message.innerText = `CyberGraph server unavailable: ${error.message}`;
                if (!window.authStatusTimer) {
                    window.authStatusTimer = setInterval(refreshAuthStatus, 5000);
                }
                return null;
            }
        }

        async function loginAdmin() {
            const message = document.getElementById('auth-message');
            const tokenInput = document.getElementById('admin-token');
            try {
                const response = await fetch('/api/auth/login', {
                    method: 'POST',
                    headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify({ token: tokenInput.value })
                });
                const result = await response.json();
                tokenInput.value = '';
                if (!response.ok) {
                    message.innerText = result.message || 'Administrator login failed.';
                    return;
                }
                await refreshAuthStatus();
            } catch (error) {
                message.innerText = `Administrator login failed: ${error.message}`;
            }
        }

        async function requestViewerAccess() {
            const message = document.getElementById('auth-message');
            const deviceName = document.getElementById('viewer-device-name').value.trim();
            try {
                const response = await fetch('/api/auth/request-access', {
                    method: 'POST',
                    headers: csrfHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify({ device_name: deviceName || 'Viewer device' })
                });
                const result = await response.json();
                message.innerText = response.ok
                    ? 'Request sent. A CyberGraph administrator must approve this device.'
                    : (result.message || 'Could not request viewer access.');
            } catch (error) {
                message.innerText = `Access request failed: ${error.message}`;
            }
        }

        async function logoutCyberGraph() {
            await fetch('/api/auth/logout', {
                method: 'POST',
                headers: csrfHeaders()
            });
            if (window.streamPollTimer) clearInterval(window.streamPollTimer);
            window.streamPollTimer = null;
            if (window.incidentRefreshTimer) clearInterval(window.incidentRefreshTimer);
            window.incidentRefreshTimer = null;
            if (window.authStatusTimer) clearInterval(window.authStatusTimer);
            window.authStatusTimer = null;
            await refreshAuthStatus();
        }

        refreshAuthStatus();
    </script>
</body>
</html>
"""


def is_live_capture_available() -> bool:
    """Return True if Scapy/Npcap live capture is initialized and available.

    Live capture is considered unavailable ONLY if:
      - Initialization failed at startup (_capture_initialized is False), OR
      - Capture thread exited with a fatal error (capture_status['last_error'] is set
        and capture_status['running'] is False).
    A temporary lack of physical network packets does NOT make live capture unavailable.
    """
    if not _capture_initialized:
        return False
    if capture_status.get("last_error") and not capture_status.get("running", False):
        return False
    return bool(capture_status.get("running", False) or _capture_initialized)


def get_recent_live_flows(window_seconds: float = 10.0):
    """Returns physical network flows captured within window_seconds."""
    captured_flows = list(live_flows)
    now_ts = time.time()
    return [
        f for f in captured_flows
        if f.get("_capture_time") and (now_ts - f["_capture_time"]) <= window_seconds
    ]


def check_active_live_traffic(window_seconds: float = 10.0):
    """Backwards-compatible helper: returns (has_recent_traffic, recent_flows)."""
    recent = get_recent_live_flows(window_seconds)
    return (len(recent) > 0), recent


def select_stream_batch(
    mode,
    dataset,
    stream_position=0,
    replay_position=0,
    batch_size=15,
    captured_flows=None,
    capture_available=False,
    capture_interface=None,
    capture_error=None,
    include_benign_context=False,
):
    """Choose one explicit source; replay and offline modes never consume live flows."""
    captured_flows = captured_flows or []
    if mode == "offline":
        if dataset.empty:
            return "OFFLINE DATASET EMPTY", 0, [], 0, replay_position
        start = stream_position if stream_position < len(dataset) else 0
        end = min(start + batch_size, len(dataset))
        next_position = 0 if end >= len(dataset) else end
        return (
            "OFFLINE DATASET STREAM (NF-UNSW-NB15)",
            0,
            dataset.iloc[start:end].to_dict(orient="records"),
            next_position,
            replay_position,
        )

    if mode == "attack":
        if include_benign_context:
            if dataset.empty:
                return "DATASET ATTACK REPLAY EMPTY (NF-UNSW-NB15)", 0, [], stream_position, 0
            # Replay real chronological traffic (benign + attack progression)
            # starting just before the first attack row so normal traffic is
            # displayed alongside suspicious and malicious activity.
            if replay_position == 0:
                attack_positions = np.flatnonzero((dataset["label_enc"] == 1).to_numpy())
                if len(attack_positions) == 0:
                    return "DATASET ATTACK REPLAY EMPTY (NF-UNSW-NB15)", 0, [], stream_position, 0
                first_atk_pos = int(attack_positions[0])
                start = max(0, first_atk_pos - min(5, max(0, batch_size // 3)))
            else:
                start = replay_position if replay_position < len(dataset) else 0
            end = min(start + batch_size, len(dataset))
            next_position = 0 if end >= len(dataset) else end
            return (
                "DATASET ATTACK REPLAY (NF-UNSW-NB15)",
                0,
                dataset.iloc[start:end].to_dict(orient="records"),
                stream_position,
                next_position,
            )

        attack_rows = dataset[dataset["label_enc"] == 1]
        if attack_rows.empty:
            return "DATASET ATTACK REPLAY EMPTY (NF-UNSW-NB15)", 0, [], stream_position, 0
        start = replay_position if replay_position < len(attack_rows) else 0
        end = min(start + batch_size, len(attack_rows))
        next_position = 0 if end >= len(attack_rows) else end
        return (
            "DATASET ATTACK REPLAY (NF-UNSW-NB15)",
            0,
            attack_rows.iloc[start:end].to_dict(orient="records"),
            stream_position,
            next_position,
        )

    if capture_available:
        return (
            "LIVE PACKET CAPTURE ({})".format(capture_interface or "interface"),
            len(captured_flows),
            captured_flows[-batch_size:],
            stream_position,
            replay_position,
        )
    return (
        "LIVE CAPTURE UNAVAILABLE ({})".format(capture_error or "not active"),
        0,
        [],
        stream_position,
        replay_position,
    )



def _classify_attack_type(flow_rec):
    """Heuristic attack type classification grounded in flow behavior.

    Checks specific behavioral signatures (DoS rate, Reconnaissance probing,
    Backdoor C2 ports, Fuzzer anomaly) BEFORE falling back to generic 'Exploits'.
    """
    xgb_prob = float(flow_rec.get("xgb_prob", 0.0))
    ae_score = float(flow_rec.get("ae_score", 0.0))
    ae_mse = flow_rec.get("ae_mse")
    ae_threshold = flow_rec.get("ae_threshold")
    raw_ae_anomaly = bool(
        ae_mse is not None
        and ae_threshold is not None
        and float(ae_mse) > float(ae_threshold)
    )
    fusion_score = float(flow_rec.get("fusion_score", 0.0))
    dst_port = int(flow_rec.get("dst_port", 0) or 0)
    pkt_count = float(flow_rec.get("pkt_count", 0) or 0.0)
    byte_count = float(flow_rec.get("byte_count", 0) or 0.0)
    duration = float(flow_rec.get("duration", 1.0) or 1.0)
    duration_sec = duration / 1000.0 if duration > 10.0 else max(duration, 0.001)
    pkt_rate = pkt_count / max(duration_sec, 0.001)

    is_suspicious = (
        xgb_prob >= 0.40
        or fusion_score >= 0.35
        or ae_score >= AE_SCORE_HIGH
    )
    if not is_suspicious:
        return "Normal"

    if dst_port in (4444, 4445, 5555, 6666, 7777, 20001, 31337):
        return "Backdoor"
    if pkt_rate > 500 and pkt_count >= 50:
        return "DoS"
    if dst_port in (21, 22, 23, 111, 135, 139, 445, 1433, 3306, 3389, 5432, 8080) and pkt_count <= 8:
        return "Reconnaissance"
    if ae_score >= AE_SCORE_HIGH or raw_ae_anomaly:
        return "Fuzzer"
    if xgb_prob >= XGB_PROB_HIGH or fusion_score >= 0.75:
        return "Exploits"
    return "Analysis"


def _lookup_geo(ip):
    """Cached simple geolocation lookup."""
    return {"country": "Unknown", "asn": "N/A"}


# ---------------------------------------------------------------------------
# Local LAN Monitored Subnet & Host Classification Helper — VISUALIZATION ONLY
# Does NOT affect ML pipeline, detection, or risk scoring in any way.
# ---------------------------------------------------------------------------
import ipaddress as _ipaddress
from typing import Optional, Dict, List, Set, Tuple

_RFC1918_NETWORKS = (
    _ipaddress.IPv4Network("10.0.0.0/8"),
    _ipaddress.IPv4Network("172.16.0.0/12"),
    _ipaddress.IPv4Network("192.168.0.0/16"),
)

_monitored_local_networks: set = set()
_default_gateways: set = set()
_server_local_ip: Optional[str] = None
_current_network_id: Optional[tuple] = None
_last_neighbor_scan_time: float = 0.0


def discover_default_gateways() -> set:
    """Dynamically discover active IPv4 default gateway addresses.

    Uses Scapy routing table and system netstat / route print tables.
    Excludes loopback (127.x.x.x), link-local (169.254.x.x), multicast, 0.0.0.0, and broadcast.
    Zero hardcoded IP addresses.
    """
    gws = set()
    try:
        from scapy.all import conf
        def_route = conf.route.route("0.0.0.0")
        if def_route and len(def_route) >= 3:
            gw_candidate = str(def_route[2])
            if gw_candidate and gw_candidate not in ("0.0.0.0", "127.0.0.1"):
                try:
                    ip_obj = _ipaddress.IPv4Address(gw_candidate)
                    if (
                        not ip_obj.is_loopback
                        and not ip_obj.is_link_local
                        and not ip_obj.is_multicast
                        and not ip_obj.is_unspecified
                    ):
                        gws.add(gw_candidate)
                except Exception:
                    pass
    except Exception:
        pass

    try:
        from scapy.all import conf
        for r in conf.route.routes:
            if len(r) >= 3:
                gw = str(r[2])
                if gw and gw not in ("0.0.0.0", "127.0.0.1", "255.255.255.255"):
                    try:
                        ip_obj = _ipaddress.IPv4Address(gw)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            gws.add(gw)
                    except Exception:
                        pass
    except Exception:
        pass

    if not gws:
        try:
            import subprocess
            out = subprocess.check_output(
                "netstat -rn", shell=True, text=True, stderr=subprocess.DEVNULL
            )
            for line in out.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and parts[0] == "0.0.0.0":
                    gw = parts[2]
                    try:
                        ip_obj = _ipaddress.IPv4Address(gw)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            gws.add(gw)
                    except Exception:
                        pass
        except Exception:
            pass

    return gws


def get_default_gateways() -> set:
    """Return the set of dynamically discovered default gateway IP strings."""
    global _default_gateways, _active_network_profile_override
    if not _default_gateways:
        if _active_network_profile_override and _active_network_profile_override.get("default_gateway"):
            _default_gateways = {str(_active_network_profile_override["default_gateway"])}
        else:
            _default_gateways = discover_default_gateways()
    return _default_gateways


def set_default_gateways(gateways):
    """Explicitly set or override the default gateway IPs (e.g. for testing or reconfiguration)."""
    global _default_gateways
    _default_gateways = set(str(g) for g in gateways)


def add_default_gateway(gateway: str):
    """Add a gateway IP string to the set of default gateways."""
    global _default_gateways
    _default_gateways.add(str(gateway))


def discover_local_networks() -> set:
    """Dynamically discover IPv4 local LAN subnets from active network interfaces.

    Inspects active network interfaces using psutil and Scapy.
    Constructs IPv4Network objects using interface IPv4 and netmask.
    Excludes loopback (127.0.0.0/8), link-local (169.254.0.0/16), and non-RFC1918 addresses.
    Zero hardcoded IP addresses.
    """
    discovered = set()
    try:
        import psutil
        for iface_name, addrs in psutil.net_if_addrs().items():
            for snic in addrs:
                # AF_INET family is 2
                if getattr(snic, "family", None) == 2:
                    try:
                        ip_obj = _ipaddress.IPv4Address(snic.address)
                        if (
                            any(ip_obj in rfc_net for rfc_net in _RFC1918_NETWORKS)
                            and not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            mask = snic.netmask or "255.255.255.0"
                            net = _ipaddress.IPv4Network(f"{snic.address}/{mask}", strict=False)
                            discovered.add(net)
                    except Exception:
                        pass
    except Exception:
        pass

    try:
        from scapy.all import conf
        scapy_ip = getattr(conf.iface, "ip", None)
        if scapy_ip:
            ip_obj = _ipaddress.IPv4Address(scapy_ip)
            if (
                any(ip_obj in rfc_net for rfc_net in _RFC1918_NETWORKS)
                and not ip_obj.is_loopback
                and not ip_obj.is_link_local
            ):
                netmask = getattr(conf.iface, "netmask", None) or "255.255.255.0"
                discovered.add(_ipaddress.IPv4Network(f"{scapy_ip}/{netmask}", strict=False))
    except Exception:
        pass

    return discovered


def get_monitored_local_networks() -> set:
    """Return the currently monitored local IPv4 networks, discovering if empty."""
    global _monitored_local_networks
    if not _monitored_local_networks:
        _monitored_local_networks = discover_local_networks()
    return _monitored_local_networks


def set_monitored_local_networks(networks):
    """Explicitly set or override the monitored local networks (e.g. for testing or reconfiguration).

    Accepts an iterable of IPv4Network objects or CIDR strings (e.g. ["192.168.1.0/24"]).
    """
    global _monitored_local_networks
    new_set = set()
    for item in networks:
        if isinstance(item, _ipaddress.IPv4Network):
            new_set.add(item)
        elif isinstance(item, str):
            new_set.add(_ipaddress.IPv4Network(item, strict=False))
    _monitored_local_networks = new_set


def add_monitored_local_network(network):
    """Add a network to the monitored local networks."""
    global _monitored_local_networks
    if isinstance(network, _ipaddress.IPv4Network):
        _monitored_local_networks.add(network)
    elif isinstance(network, str):
        _monitored_local_networks.add(_ipaddress.IPv4Network(network, strict=False))


def get_active_network_profile() -> dict:
    """Determine the server's local address, subnet, and default gateway.

    Selection Priority:
    1. Environment overrides: CYBERGRAPH_SERVER_IP, CYBERGRAPH_SUBNET, CYBERGRAPH_GATEWAY
    2. The address selected by the system's active default route
    3. Fail-safe validation to prevent auto-authorizing wrong virtual/secondary IPs.

    Capture-interface discovery is handled separately by the Scapy/Npcap capture controls.
    """
    env_ip = os.environ.get("CYBERGRAPH_SERVER_IP")
    env_subnet = os.environ.get("CYBERGRAPH_SUBNET")
    env_gw = os.environ.get("CYBERGRAPH_GATEWAY")

    if env_ip:
        sub_obj = None
        if env_subnet:
            try:
                sub_obj = _ipaddress.IPv4Network(env_subnet, strict=False)
            except Exception:
                sub_obj = _ipaddress.IPv4Network(f"{env_ip}/24", strict=False)
        else:
            sub_obj = _ipaddress.IPv4Network(f"{env_ip}/24", strict=False)

        profile = {
            "local_ip": env_ip,
            "local_subnet": sub_obj,
            "default_gateway": env_gw or None,
        }
        return profile

    local_ip = None
    default_gateway = None
    netmask = None

    # Virtual adapter keywords to exclude from physical capture selection
    virtual_keywords = (
        "virtual", "vethernet", "loopback", "wsl", "host-only",
        "vmware", "virtualbox", "direct virtual", "wan miniport",
        "bluetooth", "teredo", "isatap", "hyper-v", "docker", "vpn"
    )

    # Step 1: Query Scapy conf.iface and conf.route
    scapy_cand_ip = None
    scapy_cand_gw = None
    try:
        from scapy.all import conf
        def_route = conf.route.route("0.0.0.0")
        if def_route and len(def_route) >= 3:
            if str(def_route[1]) not in ("0.0.0.0", "127.0.0.1"):
                scapy_cand_ip = str(def_route[1])
            if str(def_route[2]) not in ("0.0.0.0", "127.0.0.1", "255.255.255.255"):
                scapy_cand_gw = str(def_route[2])
    except Exception as exc:
        logger.debug(f"Scapy route detection exception: {exc}")

    # Step 2: Query system routing table (netstat -rn) to find active default route with lowest metric
    best_route_metric = 999999
    netstat_cand_ip = None
    netstat_cand_gw = None
    try:
        import subprocess
        out = subprocess.check_output(
            "netstat -rn", shell=True, text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 4 and parts[0] == "0.0.0.0" and parts[1] == "0.0.0.0":
                gw = parts[2]
                lip = parts[3]
                metric = int(parts[4]) if len(parts) >= 5 and parts[4].isdigit() else 100
                if gw not in ("0.0.0.0", "127.0.0.1", "255.255.255.255") and lip not in ("0.0.0.0", "127.0.0.1"):
                    if metric < best_route_metric:
                        best_route_metric = metric
                        netstat_cand_gw = gw
                        netstat_cand_ip = lip
    except Exception as exc:
        logger.debug(f"Netstat route detection exception: {exc}")

    # Step 3: Query OS UDP routing table lookup
    sock_cand_ip = None
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        sip = s.getsockname()[0]
        s.close()
        if sip not in ("0.0.0.0", "127.0.0.1"):
            sock_cand_ip = sip
    except Exception:
        pass

    # Step 4: Match with psutil for physical interfaces
    psutil_candidates = []
    try:
        import psutil
        for name, addrs in psutil.net_if_addrs().items():
            is_virtual = any(kw in name.lower() for kw in virtual_keywords)
            for snic in addrs:
                if getattr(snic, "family", None) == 2:  # AF_INET
                    addr_str = snic.address
                    try:
                        ip_obj = _ipaddress.IPv4Address(addr_str)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                            and any(ip_obj in rfc for rfc in _RFC1918_NETWORKS)
                        ):
                            psutil_candidates.append({
                                "name": name,
                                "ip": addr_str,
                                "netmask": snic.netmask or "255.255.255.0",
                                "is_virtual": is_virtual,
                            })
                    except Exception:
                        pass
    except Exception as exc:
        logger.debug(f"psutil detection exception: {exc}")

    # Decision logic:
    target_ip = netstat_cand_ip or scapy_cand_ip or sock_cand_ip
    target_gw = netstat_cand_gw or scapy_cand_gw

    selected_cand = None
    if target_ip:
        # First try to find a NON-VIRTUAL psutil candidate matching target_ip
        for c in psutil_candidates:
            if c["ip"] == target_ip and not c["is_virtual"]:
                selected_cand = c
                break
        if not selected_cand:
            for c in psutil_candidates:
                if c["ip"] == target_ip:
                    selected_cand = c
                    break

    # If no match yet, pick first NON-VIRTUAL psutil candidate
    if not selected_cand:
        for c in psutil_candidates:
            if not c["is_virtual"]:
                selected_cand = c
                break

    # Only if absolutely no non-virtual adapter exists, pick first available
    if not selected_cand and psutil_candidates:
        selected_cand = psutil_candidates[0]

    if selected_cand:
        local_ip = selected_cand["ip"]
        netmask = selected_cand["netmask"]
        default_gateway = target_gw
    else:
        local_ip = target_ip
        default_gateway = target_gw
        netmask = "255.255.255.0"

    local_subnet = None
    if local_ip:
        mask_to_use = netmask or "255.255.255.0"
        try:
            local_subnet = _ipaddress.IPv4Network(f"{local_ip}/{mask_to_use}", strict=False)
        except Exception:
            local_subnet = _ipaddress.IPv4Network(f"{local_ip}/24", strict=False)

    profile = {
        "local_ip": local_ip,
        "local_subnet": local_subnet,
        "default_gateway": default_gateway,
    }

    return profile


def discover_lan_neighbors(profile: Optional[dict] = None, arp_output: Optional[str] = None) -> set:
    """Dynamically discover confirmed LAN neighbor/endpoint IPv4 addresses.

    Parses OS neighbor / ARP cache (Windows 'arp -a') for active entries on the local subnet.
    Filters out:
    - Gateway router(s) (Requirement 6)
    - Local server IP (Requirement 4)
    - Broadcast addresses (subnet broadcast, 255.255.255.255) (Requirement 7)
    - Multicast addresses (224.0.0.0/4) (Requirement 7)
    - Subnet network address (Requirement 7)
    - Loopback, link-local, unspecified, and non-unicast MACs
    Zero hardcoded IP addresses.
    """
    discovered = set()
    if profile is None:
        profile = get_active_network_profile()

    local_ip = profile.get("local_ip")
    local_subnet = profile.get("local_subnet")
    default_gw = profile.get("default_gateway")

    if not local_subnet:
        return discovered

    out = arp_output
    if out is None:
        try:
            import subprocess
            out = subprocess.check_output("arp -a", shell=True, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            out = ""

    if not out:
        return discovered

    current_iface_ip = None
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Interface:"):
            # e.g. "Interface: 192.168.0.4 --- 0x11"
            parts = line.split()
            if len(parts) >= 2:
                current_iface_ip = parts[1]
            continue

        # If local_ip is known, only accept entries from the active interface's section
        if local_ip and current_iface_ip and current_iface_ip != local_ip:
            continue

        parts = line.split()
        if len(parts) >= 3:
            ip_str = parts[0]
            mac_str = parts[1].lower()
            entry_type = parts[2].lower()

            # Record into ARP MAC map for diagnostic Layer-2 lookup
            _arp_mac_map[ip_str] = mac_str

            try:
                ip_obj = _ipaddress.IPv4Address(ip_str)
            except Exception:
                continue

            # Exclude special/non-host addresses
            if (
                ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_unspecified
                or ip_str == "255.255.255.255"
            ):
                continue

            # Must belong to local monitored subnet
            if ip_obj not in local_subnet:
                continue

            # Exclude network identifier and subnet broadcast
            if ip_obj == local_subnet.network_address or ip_obj == local_subnet.broadcast_address:
                continue

            # Exclude server's own IP (it is added as HOST separately)
            if local_ip and ip_str == local_ip:
                continue

            # Exclude default gateway (Requirement 6)
            if default_gw and ip_str == default_gw:
                continue
            if ip_str in get_default_gateways():
                continue

            # Exclude broadcast/multicast MACs
            if mac_str in ("ff-ff-ff-ff-ff-ff", "00-00-00-00-00-00") or mac_str.startswith("01-00-5e"):
                continue

            # Accept dynamic neighbor entries or valid physical unicast MAC
            if entry_type == "dynamic" or ("-" in mac_str and not mac_str.startswith("01-")):
                discovered.add(ip_str)

    return discovered


_arp_mac_map: Dict[str, str] = {}


def get_mac_for_ip(ip_str: str) -> Optional[str]:
    """Look up Layer-2 MAC address for an IP from cache or system ARP table."""
    clean_ip = str(ip_str).strip()
    if clean_ip in _arp_mac_map:
        return _arp_mac_map[clean_ip]
    try:
        import subprocess
        out = subprocess.check_output("arp -a", shell=True, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == clean_ip:
                mac = parts[1].replace("-", ":").lower()
                _arp_mac_map[clean_ip] = mac
                return mac
    except Exception:
        pass
    return None


def is_local_subnet_ip(ip: str) -> bool:
    """Return True if ip belongs to the monitored local subnet and is not gateway or special.

    Validates:
    - Valid IPv4
    - Belongs to dynamically discovered monitored local network
    - NOT default gateway
    - NOT network address or subnet broadcast
    - NOT multicast (224.0.0.0/4), loopback (127.0.0.0/8), link-local (169.254.0.0/16),
      unspecified (0.0.0.0), or general broadcast (255.255.255.255).
    """
    try:
        addr = _ipaddress.ip_address(ip)
        if addr.version != 4:
            return False
        addr_str = str(addr)
        if (
            addr.is_unspecified
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr_str == "255.255.255.255"
        ):
            return False

        gateways = get_default_gateways()
        if addr_str in gateways:
            return False

        monitored = get_monitored_local_networks()
        for net in monitored:
            if addr in net:
                if addr == net.network_address or addr == net.broadcast_address:
                    return False
                return True
        return False
    except ValueError:
        return False


def get_authorized_devices() -> list:
    """Return list of all currently authorized monitored devices."""
    with state_lock:
        devices = {
            dev.get("device_id"): copy.deepcopy(dev)
            for dev in _authorized_monitored_devices.values()
        }
    for stored in get_access_control_store().list_devices():
        devices[stored["device_id"]] = {
            "device_id": stored["device_id"],
            "client_ip": stored["client_ip"],
            "device_name": stored["device_name"],
            "status": "AUTHORIZED",
            "is_server": False,
            "approval_timestamp": stored["approved_at"],
            "expires_at": stored["expires_at"],
        }
    return list(devices.values())


def get_pending_requests() -> list:
    """Return list of all pending device access requests."""
    with state_lock:
        pending = [copy.deepcopy(req) for req in _pending_device_requests.values()]
    for req in pending:
        req.pop("device_id", None)
    return pending


def process_client_request(client_ip: str, device_token: Optional[str] = None, auto_register: bool = True) -> Optional[dict]:
    """Process incoming client web request and register pending request if unapproved."""
    global _server_local_ip
    srv_ip = get_server_local_ip()
    clean_ip = str(client_ip).strip()

    is_server_req = (srv_ip and clean_ip == srv_ip) or (clean_ip in ("127.0.0.1", "::1", "localhost"))

    with state_lock:
        if is_server_req:
            srv_key = "server-primary"
            # Invalidate any stale server entries with different keys or old IPs
            for k, dev in list(_authorized_monitored_devices.items()):
                if dev.get("is_server") and k != srv_key:
                    _authorized_monitored_devices.pop(k, None)

            if srv_key not in _authorized_monitored_devices:
                _authorized_monitored_devices[srv_key] = {
                    "device_id": srv_key,
                    "client_ip": srv_ip or "127.0.0.1",
                    "device_name": "CyberGraph Server",
                    "status": "AUTHORIZED",
                    "is_server": True,
                    "approval_timestamp": time.time(),
                    "last_seen_timestamp": time.time(),
                    "request_id": "srv-0",
                }
                if srv_ip:
                    _discovered_lan_hosts.add(srv_ip)
            else:
                _authorized_monitored_devices[srv_key]["last_seen_timestamp"] = time.time()
                if srv_ip:
                    _authorized_monitored_devices[srv_key]["client_ip"] = srv_ip
                    _discovered_lan_hosts.add(srv_ip)
            return _authorized_monitored_devices[srv_key]

        # Non-server clients MUST NEVER be assigned is_server=True
        approved = get_access_control_store().get_by_token(device_token)
        if approved:
            device_id = approved["device_id"]
            dev = _authorized_monitored_devices.setdefault(device_id, {
                "device_id": device_id,
                "device_name": approved["device_name"],
                "status": "AUTHORIZED",
                "is_server": False,
                "approval_timestamp": approved["approved_at"],
                "request_id": "",
            })
            dev["last_seen_timestamp"] = time.time()
            dev["client_ip"] = clean_ip
            if is_local_subnet_ip(clean_ip):
                _discovered_lan_hosts.add(clean_ip)
            return dev

        for req in _pending_device_requests.values():
            if device_token and req.get("device_id") == device_token:
                req["timestamp"] = time.time()
                req["client_ip"] = clean_ip
                return req

        # If not already registered and auto_register is False, do not create a pending request!
        if not auto_register:
            return None

        if len(_pending_device_requests) >= 1000:
            oldest = min(
                _pending_device_requests,
                key=lambda key: _pending_device_requests[key].get("timestamp", 0),
            )
            _pending_device_requests.pop(oldest, None)
        req_id = f"req-{uuid.uuid4().hex[:8]}"
        dev_id = device_token or secrets.token_urlsafe(32)
        pending_obj = {
            "request_id": req_id,
            "device_id": dev_id,
            "client_ip": clean_ip,
            "status": "PENDING",
            "timestamp": time.time(),
            "device_name": f"LAN Device ({clean_ip})",
            "is_server": False,
        }
        _pending_device_requests[req_id] = pending_obj
        logger.info(f"[DEVICE ACCESS REQUEST] IP: {clean_ip} | Request ID: {req_id} | Status: PENDING")
        return pending_obj


def approve_device_request(identifier: str) -> Optional[dict]:
    """Approve a pending device access request, turning it into an AUTHORIZED HOST."""
    with state_lock:
        target_req = None
        target_key = None
        for k, req in list(_pending_device_requests.items()):
            if req.get("request_id") == identifier or req.get("device_id") == identifier or req.get("client_ip") == identifier:
                target_req = req
                target_key = k
                break

        if not target_req:
            clean_id = str(identifier).strip()
            for dev in _authorized_monitored_devices.values():
                if dev.get("device_id") == clean_id or dev.get("client_ip") == clean_id:
                    dev["status"] = "AUTHORIZED"
                    dev["approval_timestamp"] = time.time()
                    if is_local_subnet_ip(dev["client_ip"]):
                        _discovered_lan_hosts.add(dev["client_ip"])
                    return dev
            return None

        approval = get_access_control_store().approve(
            device_token=target_req["device_id"],
            client_ip=target_req["client_ip"],
            device_name=target_req.get("device_name") or "Approved Viewer",
        )
        _pending_device_requests.pop(target_key, None)
        dev_id = approval["device_id"]
        auth_obj = {
            "device_id": dev_id,
            "client_ip": target_req["client_ip"],
            "status": "AUTHORIZED",
            "device_name": approval["device_name"],
            "approval_timestamp": approval["approved_at"],
            "expires_at": approval["expires_at"],
            "last_seen_timestamp": time.time(),
            "is_server": False,
            "request_id": target_req["request_id"],
        }
        _authorized_monitored_devices[dev_id] = auth_obj
        if is_local_subnet_ip(auth_obj["client_ip"]):
            _discovered_lan_hosts.add(auth_obj["client_ip"])

        logger.info(f"[EXPLICIT APPROVAL] Device {dev_id} ({auth_obj['client_ip']}) is now AUTHORIZED_HOST")
        return auth_obj


def reject_device_request(identifier: str) -> bool:
    """Reject a pending device request."""
    with state_lock:
        for k, req in list(_pending_device_requests.items()):
            if req.get("request_id") == identifier or req.get("device_id") == identifier or req.get("client_ip") == identifier:
                _pending_device_requests.pop(k, None)
                logger.info(f"[DEVICE REJECTED] Access request {identifier} rejected")
                return True
        return False


def revoke_device_authorization(identifier: str) -> bool:
    """Revoke authorization for a device so it is no longer a HOST."""
    store = get_access_control_store()
    persistent_matches = [
        device for device in store.list_devices()
        if device["device_id"] == identifier or device["client_ip"] == identifier
    ]
    with state_lock:
        revoked = False
        for device in persistent_matches:
            revoked = store.revoke(device["device_id"]) or revoked
        for k, dev in list(_authorized_monitored_devices.items()):
            if dev.get("device_id") == identifier or dev.get("client_ip") == identifier:
                if not dev.get("is_server"):
                    cip = dev.get("client_ip")
                    _authorized_monitored_devices.pop(k, None)
                    if cip in _discovered_lan_hosts:
                        _discovered_lan_hosts.remove(cip)
                    logger.info("Viewer authorization revoked for device %s", identifier)
                    revoked = True
        return revoked


def is_private_rfc1918(ip: str) -> bool:
    """Return True if ip is a private IPv4 RFC1918 or loopback address."""
    clean_ip = str(ip).replace("HOST:", "").replace("EXTERNAL:", "").replace("GATEWAY:", "").replace("EXT:", "").replace("GW:", "").replace("PENDING:", "").replace("SUSPICIOUS:", "").replace("LAN:", "").strip()
    try:
        addr = ipaddress.ip_address(clean_ip)
        return addr.is_loopback or (
            addr.version == 4 and any(addr in net for net in _RFC1918_NETWORKS)
        )
    except Exception:
        return False


def resolve_node_type(ip: str, device_context: Optional[dict] = None) -> str:
    """Determine semantic node classification (HOST, GATEWAY, PENDING, EXTERNAL) for an IP address.

    Classification priority (per specification):
    1. AUTHORIZED MONITORED DEVICE → HOST (matched by token context or authorized client IP on active local network)
    2. CyberGraph server's own local IP → HOST
    3. Dynamically detected default gateway → GATEWAY
    4. Confirmed LAN neighbor that is explicitly authorized → HOST
    5. Pending/unapproved LAN device → PENDING
    6. Anything else observed in traffic → EXTERNAL

    CRITICAL INVARIANT:
    Private RFC1918 address alone MUST NEVER make an IP a HOST.
    """
    clean_ip = str(ip).replace("HOST:", "").replace("EXTERNAL:", "").replace("GATEWAY:", "").replace("EXT:", "").replace("GW:", "").replace("PENDING:", "").replace("SUSPICIOUS:", "").replace("LAN:", "").strip()

    # Priority 1: Explicitly Authorized Monitored Device
    if device_context and device_context.get("status") == "AUTHORIZED":
        return "HOST"

    # Check authorized devices registry by IP
    for dev in _authorized_monitored_devices.values():
        if dev.get("status") == "AUTHORIZED":
            dev_ip = dev.get("client_ip")
            if dev_ip and dev_ip == clean_ip:
                return "HOST"

    # Priority 2: CyberGraph server's own local IP
    server_ip = get_server_local_ip()
    if server_ip and clean_ip == server_ip:
        return "HOST"

    # Priority 3: Default Gateway
    if clean_ip in get_default_gateways():
        return "GATEWAY"

    # Priority 4: Explicitly Authorized LAN hosts only (from _authorized_monitored_devices)
    # Check explicit _discovered_lan_hosts set only if explicitly confirmed authorized
    for dev in _authorized_monitored_devices.values():
        if dev.get("status") == "AUTHORIZED" and dev.get("client_ip") == clean_ip:
            return "HOST"

    # Priority 5: Pending / unapproved LAN device (ONLY if explicitly registered via request-access)
    if device_context and device_context.get("status") == "PENDING":
        return "PENDING"
    for req in _pending_device_requests.values():
        if req.get("client_ip") == clean_ip and req.get("status") == "PENDING":
            return "PENDING"

    # Priority 6: Anything else observed in traffic -> EXTERNAL
    return "EXTERNAL"


def classify_network_endpoint(ip: str, device_context: Optional[dict] = None) -> str:
    """Semantic endpoint classification: HOST, GATEWAY, PENDING, LAN_ENDPOINT, or EXTERNAL."""
    base_type = resolve_node_type(ip, device_context=device_context)
    if base_type == "EXTERNAL":
        clean_ip = str(ip).replace("HOST:", "").replace("EXTERNAL:", "").replace("GATEWAY:", "").replace("EXT:", "").replace("GW:", "").replace("PENDING:", "").replace("SUSPICIOUS:", "").replace("LAN:", "").strip()
        if is_local_subnet_ip(clean_ip) or is_private_rfc1918(clean_ip):
            return "LAN_ENDPOINT"
    return base_type


def format_endpoint_label(ip: str) -> str:
    """Format endpoint IP with its resolved type prefix for SOC alert & threat feed display."""
    clean_ip = str(ip).replace("HOST:", "").replace("EXTERNAL:", "").replace("GATEWAY:", "").replace("EXT:", "").replace("GW:", "").replace("PENDING:", "").replace("SUSPICIOUS:", "").replace("LAN:", "").strip()
    c_type = classify_network_endpoint(clean_ip)
    if c_type == "LAN_ENDPOINT":
        return f"LAN:{clean_ip}"
    return f"{c_type}:{clean_ip}"


def is_local_lan_host(ip: str) -> bool:
    """Return True if ip is strictly a confirmed HOST endpoint on the monitored local LAN."""
    clean_ip = str(ip).replace("HOST:", "").replace("EXTERNAL:", "").replace("GATEWAY:", "").replace("EXT:", "").replace("GW:", "").replace("PENDING:", "").replace("SUSPICIOUS:", "").strip()
    return resolve_node_type(clean_ip) == "HOST"


# Backwards-compatibility aliases
is_private_ip = is_local_subnet_ip


def get_server_local_ip() -> Optional[str]:
    """Return the CyberGraph server's local IPv4 address."""
    global _server_local_ip
    if not _server_local_ip:
        prof = get_active_network_profile()
        _server_local_ip = prof.get("local_ip")
    return _server_local_ip


def set_server_local_ip(ip: Optional[str]):
    """Explicitly set or override server's local IP (for testing or manual config)."""
    global _server_local_ip
    _server_local_ip = str(ip) if ip else None
    with state_lock:
        # Invalidate any old server entry
        for k, dev in list(_authorized_monitored_devices.items()):
            if dev.get("is_server"):
                _authorized_monitored_devices.pop(k, None)
        if _server_local_ip:
            if is_local_subnet_ip(_server_local_ip):
                _discovered_lan_hosts.add(_server_local_ip)
            srv_key = "server-primary"
            _authorized_monitored_devices[srv_key] = {
                "device_id": srv_key,
                "client_ip": _server_local_ip,
                "device_name": "CyberGraph Server",
                "status": "AUTHORIZED",
                "is_server": True,
                "approval_timestamp": time.time(),
                "last_seen_timestamp": time.time(),
                "request_id": "srv-0",
            }


def add_discovered_lan_host(ip: str) -> bool:
    """Validate and register a discovered LAN host endpoint into persistent registry."""
    global _discovered_lan_hosts
    if is_local_subnet_ip(ip):
        _discovered_lan_hosts.add(str(ip).strip())
        return True
    return False


def get_discovered_lan_hosts() -> set:
    """Return copy of the set of persistent LAN hosts."""
    return set(_discovered_lan_hosts)


_active_network_profile_override: Optional[dict] = None


def set_network_profile_override(profile: Optional[dict]):
    """Set persistent network profile override (for testing or manual configuration)."""
    global _active_network_profile_override, _current_network_id
    _active_network_profile_override = profile
    _current_network_id = None
    sync_network_state(profile_override=profile)


def sync_network_state(force_scan: bool = False, profile_override: Optional[dict] = None):
    """Dynamically synchronize network state and handle network switches."""
    global _current_network_id, _server_local_ip, _discovered_lan_hosts
    global _monitored_local_networks, _default_gateways, _last_neighbor_scan_time
    global _active_network_profile_override

    if profile_override is not None:
        _active_network_profile_override = profile_override

    profile = _active_network_profile_override if _active_network_profile_override is not None else get_active_network_profile()
    local_ip = profile.get("local_ip")
    subnet = profile.get("local_subnet")
    gateway = profile.get("default_gateway")

    network_id = (str(local_ip), str(subnet), str(gateway))
    network_changed = (_current_network_id is not None and network_id != _current_network_id)

    if _current_network_id is None or network_changed:
        if network_changed:
            logger.debug("Active network address changed; refreshing device authorization state.")
        # Clear old LAN host registry, non-server authorized devices, and old pending requests
        _discovered_lan_hosts.clear()
        _pending_device_requests.clear()
        for k, dev in list(_authorized_monitored_devices.items()):
            if not dev.get("is_server") or network_changed or _current_network_id is None:
                _authorized_monitored_devices.pop(k, None)

        # Update monitored networks
        _monitored_local_networks.clear()
        if subnet:
            if isinstance(subnet, _ipaddress.IPv4Network):
                _monitored_local_networks.add(subnet)
            else:
                _monitored_local_networks.add(_ipaddress.IPv4Network(str(subnet), strict=False))

        # Update default gateways
        _default_gateways.clear()
        if gateway:
            _default_gateways.add(str(gateway))

        # Register server's own local IP as HOST (Requirement 4 & 12)
        _server_local_ip = str(local_ip) if local_ip else None
        if _server_local_ip:
            _discovered_lan_hosts.add(_server_local_ip)
            srv_key = "server-primary"
            _authorized_monitored_devices[srv_key] = {
                "device_id": srv_key,
                "client_ip": _server_local_ip,
                "device_name": "CyberGraph Server",
                "status": "AUTHORIZED",
                "is_server": True,
                "approval_timestamp": time.time(),
                "last_seen_timestamp": time.time(),
                "request_id": "srv-0",
            }
            # Clean up any duplicate/stale server entries
            for k, dev in list(_authorized_monitored_devices.items()):
                if dev.get("is_server") and (k != srv_key or dev.get("client_ip") != _server_local_ip):
                    _authorized_monitored_devices.pop(k, None)

        _current_network_id = network_id
        _last_neighbor_scan_time = time.time()

def _run_pipeline_cycle(batch_override=None, batch_source=None):
    """Executes a single processing cycle for the server-authoritative pipeline."""
    global stream_cursor, attack_stream_cursor, shared_state, _last_pipeline_state, _last_explain_state, _recent_event_history
    global _discovered_lan_hosts, _active_gnn_source_type, _incident_external_nodes

    init_engines()
    batch_sz = 15
    with state_lock:
        mode = shared_state["mode"]
        current_stats = copy.deepcopy(shared_state["stats"])

    graph_source_type = batch_source or (
        "TEST_BATCH_OVERRIDE"
        if batch_override is not None
        else {
            "offline": "OFFLINE_DATASET",
            "attack": "DATASET_REPLAY",
        }.get(mode, "LIVE_CAPTURE")
    )
    if gnn_stream is not None and graph_source_type != _active_gnn_source_type:
        with _gnn_lock:
            gnn_stream.reset()
            _active_gnn_source_type = graph_source_type

    capture_available = is_live_capture_available()
    recent_live = get_recent_live_flows(window_seconds=10.0)
    has_recent_live = len(recent_live) > 0

    if batch_override is not None:
        data_source = batch_source or "TEST_BATCH_OVERRIDE"
        buf_count = len(batch_override)
        batch_records = list(batch_override)
    else:
        capture_snapshot = get_capture_status()
        data_source, buf_count, batch_records, stream_cursor, attack_stream_cursor = (
            select_stream_batch(
                mode,
                df_stream_pool,
                stream_position=stream_cursor,
                replay_position=attack_stream_cursor,
                batch_size=batch_sz,
                captured_flows=recent_live,
                capture_available=capture_available,
                capture_interface=capture_snapshot.get("iface"),
                capture_error=capture_snapshot.get("last_error"),
                include_benign_context=(mode == "attack"),
            )
        )
    if batch_override is None and mode in ("attack", "offline"):
        for r in batch_records:
            if r.get("FLOW_START_MILLISECONDS") is not None and r.get("timestamp") is None:
                r["timestamp"] = float(r["FLOW_START_MILLISECONDS"])

    evals = []
    host_risk_map = {}
    host_level_map = {}
    host_nodes_dict = {}
    service_nodes_dict = {}
    edge_risk_list = []
    risk_scores = []
    l1_count = 0
    l2_count = 0
    l3_count = 0
    seen_l3_incidents = set()

    last_lat = {"capture": 1.25, "feature_prep": 0.65, "gnn_infer": 6.80, "total": 8.70}
    last_pipeline = {"xgb_prob": 0.001, "ae_score": 0.012, "fusion_score": 0.001, "gnn_risk": 0.01, "final_tier": "BENIGN"}

    for rec in batch_records:
        try:
            rec["_source_type"] = rec.get("_source_type") or (
                graph_source_type
            )
            t_gnn_start = time.perf_counter()
            flow_rec = traffic_engine.process_flow_record(rec)
            if flow_rec.get("source_type") == "SYNTHETIC_FLOW":
                continue

            base_fusion = float(flow_rec["fusion_score"])
            gnn_edge_risk = 0.0
            gnn_result_available = False
            pyg_data = None
            gnn_activation_reason = "NONE"
            combined_risk = base_fusion  # default: GNN not available / no edges yet

            if gnn_stream is not None:
                with _gnn_lock:
                    gnn_stream.ingest_flow(flow_rec)
                    probs, pyg_data, h_map, s_map, edge_prob_map = gnn_stream.evaluate_realtime_gnn_risk()
                if len(probs) > 0:
                    gnn_result_available = True
                    edge_key = (
                        f"HOST:{flow_rec['src_ip']}",
                        f"SERVICE:{flow_rec['dst_port']}/{flow_rec['protocol']}"
                    )
                    gnn_edge_risk = edge_prob_map.get(edge_key, 0.0)
                    logger.debug(
    "[RISK RECONCILIATION] src_ip=%s dst_ip=%s dst_port=%s protocol=%s "
    "xgb=%.4f ae=%.4f fusion=%.4f raw_gnn=%.4f effective_gnn=%.4f",
    flow_rec.get("src_ip"),
    flow_rec.get("dst_ip"),
    flow_rec.get("dst_port"),
    flow_rec.get("protocol"),
    float(flow_rec.get("xgb_prob", 0.0)),
    float(flow_rec.get("ae_score", 0.0)),
    base_fusion,
    raw_gnn_edge_risk if "raw_gnn_edge_risk" in locals() else gnn_edge_risk,
    gnn_edge_risk,
)
                    base_fusion = float(flow_rec.get("fusion_score", 0.0))
                    xgb_prob = float(flow_rec.get("xgb_prob", 0.0))
                    ae_score = float(flow_rec.get("ae_score", 0.0))

# ── Guarded GNN evidence gate ─────────────────────────────────────────────
# AE anomaly alone (without any corroborating XGB/Fusion signal) must NOT
# unlock historical GNN edge risk. This prevents a single out-of-distribution
# ICMP/zero-port flow from inheriting a high accumulated GRU state and being
# misclassified as CRITICAL.
#
# Activation rules (first match wins):
#   XGB_STRONG       : xgb_prob >= 0.70
#   FUSION_STRONG    : base_fusion >= 0.35
#   AE_PLUS_CORROBORATION : ae_score >= 0.50 AND (xgb_prob >= 0.40 OR base_fusion >= 0.20)
#   NONE             : no sufficient evidence → GNN cannot dominate
                    if xgb_prob >= 0.70:
                        gnn_activation_reason = "XGB_STRONG"
                        base_ml_evidence = True
                    elif base_fusion >= 0.35:
                        gnn_activation_reason = "FUSION_STRONG"
                        base_ml_evidence = True
                    elif ae_score >= 0.50 and (xgb_prob >= 0.40 or base_fusion >= 0.20):
                        gnn_activation_reason = "AE_PLUS_CORROBORATION"
                        base_ml_evidence = True
                    else:
                        gnn_activation_reason = "NONE"
                        base_ml_evidence = False

# GNN can dominate combined_risk only when base evidence is confirmed.
                    if base_ml_evidence:
                        combined_risk = max(base_fusion, gnn_edge_risk)
                    else:
                        combined_risk = base_fusion
            t_gnn_end = time.perf_counter()
            gnn_infer_ms = (t_gnn_end - t_gnn_start) * 1000.0
        except Exception as _rec_exc:
            logger.warning("Skipping malformed flow record: %s", _rec_exc)
            continue

        if "latency_breakdown" in flow_rec:
            last_lat = {
                "capture": flow_rec["latency_breakdown"]["capture_latency_ms"],
                "feature_prep": flow_rec["latency_breakdown"]["feature_prep_ms"],
                "gnn_infer": round(gnn_infer_ms, 2),
                "total": round(flow_rec["latency_breakdown"]["capture_latency_ms"] + flow_rec["latency_breakdown"]["feature_prep_ms"] + gnn_infer_ms, 2),
            }

        risk_scores.append(combined_risk)

        _bari = bari_engine.score(
            src_ip=flow_rec["src_ip"],
            dst_port=flow_rec["dst_port"],
            protocol=flow_rec["protocol"],
            gnn_risk=combined_risk,
            timestamp=flow_rec["timestamp"],
        )

        attack_type = _classify_attack_type(flow_rec)
        eval_res = alert_engine.process_flow_eval(
            flow_rec, risk_score=combined_risk, snapshot=pyg_data,
            xgb_model=traffic_engine.xgb_model, bari_res=_bari,
            node_type_resolver=resolve_node_type,
            gnn_edge_risk=gnn_edge_risk,
        )
        raw_ds_label = rec.get("Attack")
        if graph_source_type in ("OFFLINE_DATASET", "DATASET_REPLAY") and raw_ds_label is not None:
            eval_res["dataset_label"] = str(raw_ds_label).strip()
        authoritative_level = str(eval_res.get("level", "Level 1 — Normal"))
        correlation_risk_level = (
            "L3" if "Level 3" in authoritative_level
            else ("L2" if "Level 2" in authoritative_level else "L1")
        )
        correlation_engine.record_event(
            src_ip=flow_rec["src_ip"],
            dst_ip=flow_rec["dst_ip"],
            dst_port=flow_rec["dst_port"],
            protocol=flow_rec["protocol"],
            attack_type=attack_type,
            gnn_risk=combined_risk,
            xgb_prob=float(flow_rec["xgb_prob"]),
            ae_score=float(flow_rec["ae_score"]),
            fusion_score=float(flow_rec["fusion_score"]),
            risk_level=correlation_risk_level,
            geo=_lookup_geo(flow_rec["src_ip"]),
            capture_ms=last_lat["capture"],
            feature_prep_ms=last_lat["feature_prep"],
            gnn_infer_ms=last_lat["gnn_infer"],
        )

        attack_journey_payload = eval_res.get("attack_journey", {})
        correlation_report = correlation_engine._build_report(flow_rec["src_ip"])
        mitre_mappings = mitre_mapper.map_flow_to_techniques(
            flow_record=flow_rec,
            bari_result=_bari,
            correlation_result=correlation_report,
            attack_journey=attack_journey_payload,
        )
        eval_res["mitre_mappings"] = mitre_mappings
        eval_res["source_type"] = flow_rec.get("source_type", rec["_source_type"])
        eval_res.update({
            "source_ip": flow_rec["src_ip"],
            "destination_ip": flow_rec["dst_ip"],
            "source_port": flow_rec.get("src_port"),
            "destination_port": flow_rec["dst_port"],
            "protocol": flow_rec["protocol"],
            "attack_type": attack_type,
            "model_confidence": {
                "xgb_probability": float(flow_rec["xgb_prob"]),
                "autoencoder_score": float(flow_rec["ae_score"]),
                "fusion_score": float(flow_rec["fusion_score"]),
                "final_risk": float(combined_risk),
            },
            "flow_identity": _detection_flow_identity(flow_rec),
        })
        clean_src_check = str(flow_rec.get("src_ip", "")).strip()
        with state_lock:
            block_entry = _blocked_ips.get(clean_src_check)
        within_block_suppression = bool(
            block_entry
            and (time.time() - float(block_entry.get("timestamp", 0.0))) < _BLOCK_SUPPRESSION_WINDOW_S
        )
        if not within_block_suppression:
            try:
                eval_res["incident_id"] = _persist_incident(
                    flow_rec, eval_res, attack_type
                )
            except Exception:
                logger.exception(
                    "Could not persist detection incident for %s -> %s.",
                    flow_rec.get("src_ip"),
                    flow_rec.get("dst_ip"),
                )
        else:
            eval_res["incident_id"] = block_entry.get("incident_id")
            eval_res["response_action"] = "BLOCK"
            eval_res["response_status"] = block_entry.get("status", "SIMULATED_BLOCK_RECORDED")
            eval_res["response_execution_mode"] = block_entry.get("execution_mode", "SIMULATED_MEMORY_ONLY")

        alert_level = str(eval_res.get("level", "Level 1 — Normal"))
        if "Level 3" in alert_level:
            display_tier = "CRITICAL_ATTACK_THREAT"
        elif "Level 2" in alert_level:
            display_tier = "EARLY_WARNING_THREAT"
        else:
            display_tier = "BENIGN"

        _last_pipeline_state = {
            "xgb_prob": float(flow_rec["xgb_prob"]),
            "ae_score": float(flow_rec["ae_score"]),
            "fusion_score": base_fusion,
            "gnn_risk": combined_risk,
            "final_tier": display_tier,
            "bari_score": float(_bari.get("bari_score", 0.0)),
            "mitre_mappings_count": len(mitre_mappings),
        }
        raw_feat = flow_rec.get("raw_features", None)
        if raw_feat is not None and len(raw_feat) > 0:
            _last_explain_state = {
                "edge_attr": [
                    flow_rec["timestamp"], flow_rec["dst_port"], flow_rec["protocol"],
                    flow_rec["byte_count"], flow_rec["pkt_count"], flow_rec["duration"],
                    flow_rec["xgb_prob"], flow_rec["ae_score"], flow_rec["fusion_score"],
                ],
                "risk_score": combined_risk,
                "source_host": eval_res["source_host"],
                "target_service": eval_res["target_service"],
                "raw_feat_1d": raw_feat,
                "xgb_model": traffic_engine.xgb_model,
            }

        gnn_result = "{:.4f}".format(gnn_edge_risk) if gnn_result_available else "unavailable"
        _proto_label = {6: "TCP", 17: "UDP", 1: "ICMP"}.get(int(flow_rec.get("protocol", 6)), str(flow_rec.get("protocol")))
        _feat_count = len(raw_feat) if raw_feat is not None else 47

        # Concise per-flow ML terminal output using finalized classification
        is_elevated = ("Level 2" in alert_level) or ("Level 3" in alert_level)
        logger.info(
            "[FLOW] %s -> %s:%s | %s | features=%d",
            flow_rec.get("src_ip"),
            flow_rec.get("dst_ip"),
            flow_rec.get("dst_port"),
            _proto_label,
            _feat_count,
        )
        logger.info("[XGBOOST] score=%.4f", float(flow_rec.get("xgb_prob", 0.0)))
        logger.info("[AUTOENCODER] score=%.4f", float(flow_rec.get("ae_score", 0.0)))
        logger.info("[FUSION] risk=%.4f", base_fusion)
        logger.info("[TEMPORAL_GNN] risk=%s", gnn_result)
        if is_elevated:
            logger.info("[CLASSIFICATION] %s | Type: %s | Risk: %.4f", alert_level, attack_type, combined_risk)
            xai_exp = eval_res.get("xai_explanation") or {}
            top_features = xai_exp.get("shap_top_features") or xai_exp.get("top_contributing_features") or []
            if top_features:
                if isinstance(top_features[0], (list, tuple)):
                    top_str = ", ".join(f"{name}={float(val):.4f}" for name, val in top_features[:3])
                else:
                    top_str = ", ".join(f"{f.get('feature')}={f.get('importance', 0):.2f}" for f in top_features[:3])
                logger.info("[SHAP] top_features: %s", top_str)
        else:
            logger.info("[CLASSIFICATION] %s", alert_level)

        inc_id = eval_res.get("incident_id")
        is_blocked_src = clean_src_check in _blocked_ips
        if "Level 1" in alert_level:
            l1_count += 1
        elif "Level 2" in alert_level:
            if not is_blocked_src:
                l2_count += 1
        elif "Level 3" in alert_level:
            if not is_blocked_src:
                if inc_id:
                    if inc_id not in seen_l3_incidents:
                        seen_l3_incidents.add(inc_id)
                        l3_count += 1
                else:
                    l3_count += 1
        else:
            logger.warning(
                "[UNKNOWN ALERT LEVEL] Unrecognized level: %r",
                alert_level
            )

        clean_src = str(flow_rec["src_ip"]).strip()
        dst_s = eval_res["target_service"]
        clean_dst = dst_s.replace("SERVICE:", "")

        # Format source_host in alert/eval res based on resolved node type (HOST:ip, GATEWAY:ip, EXTERNAL:ip)
        correct_source_host = format_endpoint_label(clean_src)
        old_sh = eval_res.get("source_host", "")
        eval_res["source_host"] = correct_source_host
        if "summary" in eval_res and old_sh in eval_res["summary"]:
            eval_res["summary"] = eval_res["summary"].replace(old_sh, correct_source_host)

        # Track max risk and finalized severity tier per host
        prev_r = host_risk_map.get(clean_src, 0.0)
        host_risk_map[clean_src] = max(prev_r, float(combined_risk))
        cur_tier = _severity_tier(alert_level)
        if cur_tier >= host_level_map.get(clean_src, (-1, ""))[0]:
            host_level_map[clean_src] = (cur_tier, alert_level)

        host_nodes_dict[clean_src] = clean_src
        # Track service node with its authoritative level and risk so we can rank later
        svc_prev = service_nodes_dict.get(clean_dst, {})
        svc_prev_tier = _severity_tier(svc_prev.get("level", "Level 1 — Normal"))
        svc_prev_risk = float(svc_prev.get("risk", 0.0))
        if (cur_tier, float(combined_risk)) >= (svc_prev_tier, svc_prev_risk):
            svc_new_risk = float(combined_risk)
            svc_new_level = alert_level
        else:
            svc_new_risk = svc_prev_risk
            svc_new_level = svc_prev.get("level", "Level 1 — Normal")
        service_nodes_dict[clean_dst] = {
            "label": clean_dst,
            "risk": svc_new_risk,
            "level": svc_new_level,
            "count": svc_prev.get("count", 0) + 1,
        }

        # ── AUTHORITATIVE edge level: derived from finalized alert_level, NOT raw combined_risk ──
        # This is the fix for graph vs Threat Feed inconsistency.
        # The same level string emitted by the alert engine drives both the edge color
        # and the Threat Feed card — they cannot diverge.
        if "Level 3" in alert_level:
            edge_level = "CRITICAL"
            edge_color = "critical"
        elif "Level 2" in alert_level:
            edge_level = "SUSPICIOUS"
            edge_color = "suspicious"
        else:
            edge_level = "NORMAL"
            edge_color = "normal"

        # Attach per-incident SHAP to eval_res so the Threat Feed can display it
        # keyed to this specific flow, not reused from a previous flow.
        xai_exp = eval_res.get("xai_explanation") or {}
        shap_features = xai_exp.get("shap_top_features") or xai_exp.get("top_contributing_features") or []
        shap_status = xai_exp.get("status", "")
        eval_res["shap_available"] = bool(shap_features)
        eval_res["shap_incident_id"] = eval_res.get("incident_id")
        if not shap_features and shap_status != "XAI_UNAVAILABLE":
            eval_res["shap_unavailable_reason"] = "SHAP unavailable for this incident"

        # Track incident-sourced external / untrusted LAN nodes (shown temporarily on graph for L2/L3)
        src_node_type = classify_network_endpoint(clean_src)
        if src_node_type in ("EXTERNAL", "LAN_ENDPOINT") and edge_level in ("CRITICAL", "SUSPICIOUS"):
            prev_ext = _incident_external_nodes.get(clean_src)
            prev_ext_tier = _severity_tier(prev_ext.get("level")) if isinstance(prev_ext, dict) else -1
            if cur_tier >= prev_ext_tier:
                _incident_external_nodes[clean_src] = {
                    "expires_at": time.time() + INCIDENT_EXTERNAL_NODE_TTL_S,
                    "level": alert_level,
                    "risk": float(combined_risk),
                }
            else:
                prev_ext["expires_at"] = time.time() + INCIDENT_EXTERNAL_NODE_TTL_S

        # Suppress blocked IPs from generating graph edges (they are still processed for audit)
        if clean_src in _blocked_ips:
            evals.append(eval_res)
            continue  # do not add an edge from a blocked source

        # Edge source_label must match the graph node label so the frontend
        # can resolve nodePosMap[source_label] correctly.
        if src_node_type == "HOST":
            edge_source_label = clean_src
        elif src_node_type == "GATEWAY":
            edge_source_label = f"GW:{clean_src}"
        elif src_node_type == "PENDING":
            edge_source_label = f"PENDING:{clean_src}"
        elif src_node_type == "LAN_ENDPOINT":
            edge_source_label = f"LAN:{clean_src}"
        else:
            edge_source_label = f"EXT:{clean_src}"

        # Only add graph edges for authorized devices, gateway, pending, elevated incident sources,
        # or Level-1 flows in offline/replay dataset modes (so normal dataset traffic stays visible
        # alongside suspicious/critical attacks without affecting live-capture device policy).
        is_dataset_view = graph_source_type in ("OFFLINE_DATASET", "DATASET_REPLAY")
        should_render_edge = (
            src_node_type in ("HOST", "GATEWAY", "PENDING")
            or edge_level in ("CRITICAL", "SUSPICIOUS")
            or is_dataset_view
        )

        if should_render_edge:
            edge_risk_list.append({
                "source_label": edge_source_label,
                "target_label": clean_dst,
                "risk": combined_risk,
                "level": edge_level,
                "color": edge_color,
            })

        evals.append(eval_res)

        last_pipeline = {
            "xgb_prob": float(flow_rec.get("xgb_prob", 0.001)),
            "ae_score": float(flow_rec.get("ae_score", 0.012)),
            "fusion_score": base_fusion,
            "gnn_risk": combined_risk,
            "final_tier": display_tier,
        }

    # Expire stale incident external nodes
    now_ts = time.time()
    _incident_external_nodes = {
        ip: info for ip, info in _incident_external_nodes.items()
        if (info.get("expires_at", 0.0) if isinstance(info, dict) else float(info)) > now_ts
        and ip not in _blocked_ips
    }

    # Build Graph Nodes.
    # DEVICE POLICY (Requirement A/B/C/I):
    # - HOSTs = ONLY authorized monitored devices (server + approved viewers). Persistent.
    # - GATEWAY = active default gateway router. Persistent while observed.
    # - PENDING = unapproved LAN clients requesting access.
    # - EXTERNAL nodes = shown ONLY when they are the source of an active incident (TTL-based).
    # - Random observed source IPs (normal internet traffic) do NOT become graph nodes.
    graph_nodes = []

    # --- Persistent HOST nodes: ONLY authorized monitored devices (server + approved viewers) ---
    authorized_hosts_set = set()
    srv_ip_val = get_server_local_ip()
    if srv_ip_val:
        authorized_hosts_set.add(srv_ip_val)

    with state_lock:
        for dev in _authorized_monitored_devices.values():
            if dev.get("status") == "AUTHORIZED":
                cip = dev.get("client_ip")
                if cip:
                    authorized_hosts_set.add(cip)
        # Note: _discovered_lan_hosts is intentionally NOT added to the graph node set here.
        # It is used only by resolve_node_type for classification. Only explicitly
        # authorized devices (approved via /api/approve_device) become graph device nodes.

    for host_ip in sorted(list(authorized_hosts_set)):
        h_risk = host_risk_map.get(host_ip, 0.0)
        h_tier, _ = host_level_map.get(host_ip, (0, "Level 1 — Normal"))
        is_server_node = bool(srv_ip_val and host_ip == srv_ip_val)
        if is_server_node:
            t_level = "NORMAL"
        elif h_tier >= 2:
            t_level = "CRITICAL"
        elif h_tier == 1:
            t_level = "SUSPICIOUS"
        else:
            t_level = "NORMAL"
        # Server and Approved Viewer nodes keep their normal identity color ("normal")
        # so they never turn permanently red on the canvas; only incident edges turn red.
        graph_nodes.append({
            "label": host_ip,
            "type": "HOST",
            "subtype": "SERVER" if is_server_node else "APPROVED_VIEWER",
            "is_server": is_server_node,
            "threat_level": t_level,
            "color": "normal",
            "max_risk": h_risk,
        })

    # --- GATEWAY nodes: shown when actively observed in current batch ---
    seen_gateways = set()
    for host_label in list(host_nodes_dict.keys()):
        n_type = resolve_node_type(host_label)
        if n_type == "GATEWAY" and host_label not in seen_gateways:
            seen_gateways.add(host_label)
            h_risk = host_risk_map.get(host_label, 0.0)
            graph_nodes.append({
                "label": f"GW:{host_label}",
                "type": "GATEWAY",
                "subtype": "GATEWAY",
                "is_server": False,
                "threat_level": "NORMAL",
                "color": "gateway",
                "max_risk": h_risk,
            })

    # --- PENDING nodes: unapproved LAN clients with pending access requests ---
    seen_pending = set()
    with state_lock:
        for req in _pending_device_requests.values():
            rip = req.get("client_ip")
            if rip and rip not in seen_pending:
                seen_pending.add(rip)
                graph_nodes.append({
                    "label": f"PENDING:{rip}",
                    "type": "PENDING",
                    "subtype": "PENDING",
                    "is_server": False,
                    "threat_level": "SUSPICIOUS",
                    "color": "suspicious",
                    "max_risk": 0.0,
                })

    # --- BLOCKED nodes: static marker, no active edges ---
    with state_lock:
        blocked_snapshot = dict(_blocked_ips)
    for blocked_ip, block_info in blocked_snapshot.items():
        is_dry = block_info.get("dry_run", True)
        graph_nodes.append({
            "label": f"BLOCKED:{blocked_ip}",
            "type": "BLOCKED",
            "subtype": "BLOCKED",
            "is_server": False,
            "threat_level": "CRITICAL",
            "color": "blocked",
            "max_risk": 1.0,
            "dry_run": is_dry,
        })

    # --- INCIDENT EXTERNAL / UNTRUSTED LAN nodes: direct sources of active L2/L3 incidents ---
    # Normal internet or LAN traffic (benign Level-1 flows) does NOT create these graph nodes.
    for ext_ip, ext_info in list(_incident_external_nodes.items()):
        if isinstance(ext_info, dict):
            ext_level = str(ext_info.get("level", "Level 2 — Suspicious / Emerging"))
            h_risk = float(ext_info.get("risk", host_risk_map.get(ext_ip, 0.0)))
        else:
            ext_level = "Level 2 — Suspicious / Emerging"
            h_risk = host_risk_map.get(ext_ip, 0.0)
        if _severity_tier(ext_level) >= 2:
            t_level = "CRITICAL"
            t_color = "critical"
        else:
            t_level = "SUSPICIOUS"
            t_color = "suspicious"
        is_lan = is_local_subnet_ip(ext_ip) or is_private_rfc1918(ext_ip)
        graph_nodes.append({
            "label": f"LAN:{ext_ip}" if is_lan else f"EXT:{ext_ip}",
            "type": "LAN_ENDPOINT" if is_lan else "EXTERNAL",
            "subtype": "LAN_ENDPOINT" if is_lan else "EXTERNAL",
            "is_server": False,
            "threat_level": t_level,
            "color": t_color,
            "max_risk": h_risk,
            "incident_source": True,
        })

    # --- SERVICE nodes: aggregated by VISIBLE_SERVICE_LIMIT, ranked by incident severity ---
    def _svc_rank_key(svc_info):
        lvl = svc_info.get("level", "Level 1 — Normal") if isinstance(svc_info, dict) else "Level 1 — Normal"
        risk = float(svc_info.get("risk", 0.0)) if isinstance(svc_info, dict) else 0.0
        count = int(svc_info.get("count", 0)) if isinstance(svc_info, dict) else 0
        if "Level 3" in lvl:
            return (0, -risk, -count)
        elif "Level 2" in lvl:
            return (1, -risk, -count)
        return (2, -risk, -count)

    ranked_services = sorted(service_nodes_dict.values(), key=_svc_rank_key)
    visible_service_labels = set()
    for svc_info in ranked_services[:VISIBLE_SERVICE_LIMIT]:
        svc_label = svc_info["label"] if isinstance(svc_info, dict) else svc_info
        visible_service_labels.add(svc_label)
        svc_risk = svc_info.get("risk", 0.0) if isinstance(svc_info, dict) else 0.0
        svc_level_str = svc_info.get("level", "Level 1 — Normal") if isinstance(svc_info, dict) else "Level 1 — Normal"
        if "Level 3" in svc_level_str:
            svc_threat = "CRITICAL"
            svc_color = "critical"
        elif "Level 2" in svc_level_str:
            svc_threat = "SUSPICIOUS"
            svc_color = "suspicious"
        else:
            svc_threat = "NORMAL"
            svc_color = "service"
        graph_nodes.append({
            "label": svc_label,
            "type": "SERVICE",
            "subtype": "SERVICE",
            "is_server": False,
            "threat_level": svc_threat,
            "color": svc_color,
            "max_risk": float(svc_risk),
        })

    # Keep only edges targeting visible service nodes (or elevated L2/L3 edges)
    visible_edge_list = [
        e for e in edge_risk_list
        if e.get("target_label") in visible_service_labels
    ]

    # Event Deduplication logic for threat feed
    deduped_evals = []
    seen_events = set()

    for ev in evals:
        event_key = (
            ev.get("source_type"),
            ev.get("source_ip"),
            ev.get("source_port"),
            ev.get("destination_ip"),
            ev.get("destination_port"),
            ev.get("protocol"),
            ev.get("level"),
        )
        if event_key not in seen_events:
            seen_events.add(event_key)
            deduped_evals.append(ev)

    with state_lock:
        existing_events = copy.deepcopy(shared_state["evals"])
    merged_events = _merge_shared_events(existing_events, deduped_evals)
    graph_nodes, shared_graph_edges = _merge_threat_graph_window(
        graph_nodes,
        visible_edge_list[:25],
        merged_events,
        graph_source_type,
    )

    # Authoritative counter reconciliation:
    # Keep per-batch KPI counters consistent with "Flows This Batch"
    # (L1 + L2 + L3 reflects the active batch), while also recording
    # retained-window L2/L3 counts and cumulative dataset stats separately.
    active_l2_keys = set()
    active_l3_keys = set()
    for ev in merged_events:
        if ev.get("source_type") != graph_source_type:
            continue
        if ev.get("source_ip") in _blocked_ips:
            continue
        ev_lvl = str(ev.get("level", ""))
        ev_key = ev.get("incident_id") or ev.get("event_id") or (
            ev.get("source_ip"), ev.get("destination_port"), ev.get("protocol")
        )
        if "Level 3" in ev_lvl:
            active_l3_keys.add(ev_key)
        elif "Level 2" in ev_lvl:
            active_l2_keys.add(ev_key)

    final_l2_count = l2_count
    final_l3_count = l3_count

    # Hard invariant: if Level 3 count is 0, there must NOT be any critical/red edges on the graph
    if final_l3_count == 0 and graph_source_type not in ("OFFLINE_DATASET", "DATASET_REPLAY"):
        shared_graph_edges = [
            {**e, "level": "SUSPICIOUS", "color": "suspicious"}
            if (e.get("color") == "critical" or e.get("level") == "CRITICAL")
            else e
            for e in shared_graph_edges
        ]

    # For offline/replay dataset views, display the current chronological batch
    # edges (plus normal nodes) so the graph reflects actual event progression
    # instead of accumulating 75 seconds of stale red edges.
    if graph_source_type in ("OFFLINE_DATASET", "DATASET_REPLAY"):
        batch_nodes, batch_edges = _merge_threat_graph_window(
            [],
            visible_edge_list[:25],
            deduped_evals,
            graph_source_type,
        )
        graph_nodes = batch_nodes
        shared_graph_edges = batch_edges

    top_correlated = correlation_engine.get_top_correlated(top_n=5)
    avg_risk = float(np.mean(risk_scores)) if risk_scores else 0.05
    max_r = float(np.max(risk_scores)) if risk_scores else 0.05

    batch_packets = 0
    for rec in batch_records:
        try:
            batch_packets += int(float(rec.get("IN_PKTS", 0) or 0) + float(rec.get("OUT_PKTS", 0) or 0))
        except (TypeError, ValueError):
            pass

    with state_lock:
        s = shared_state["stats"]
        s["total_flows"] = len(batch_records)
        s["level1_normal"] = l1_count
        s["level2_suspicious"] = final_l2_count
        s["level3_critical"] = final_l3_count
        s["active_hosts"] = len(authorized_hosts_set)
        s["active_services"] = min(len(service_nodes_dict), VISIBLE_SERVICE_LIMIT)
        s["current_data_source"] = data_source
        s["live_buffer_count"] = buf_count
        s["current_risk"] = avg_risk
        s["peak_risk"] = max(s["peak_risk"], max_r)
        s["risk_history"].append(avg_risk)
        if len(s["risk_history"]) > 30:
            s["risk_history"].pop(0)
        s["last_latency_ms"] = last_lat

        if graph_source_type in ("OFFLINE_DATASET", "DATASET_REPLAY"):
            ds = shared_state.setdefault("dataset_stats", {
                "packets": 0,
                "flows": 0,
                "risk_tiers": {"NORMAL": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
                "predicted_categories": {},
                "dataset_categories": {},
                "active_l2_window": 0,
                "active_l3_window": 0,
            })
            ds["packets"] += batch_packets
            ds["flows"] += len(evals)
            for ev in evals:
                tier_k = str(ev.get("risk_tier", "NORMAL")).upper()
                ds["risk_tiers"][tier_k] = ds["risk_tiers"].get(tier_k, 0) + 1
                pred_cat = str(ev.get("attack_type", "Unknown"))
                ds["predicted_categories"][pred_cat] = ds["predicted_categories"].get(pred_cat, 0) + 1
                raw_cat = ev.get("dataset_label")
                if raw_cat:
                    ds["dataset_categories"][raw_cat] = ds["dataset_categories"].get(raw_cat, 0) + 1
            ds["active_l2_window"] = len(active_l2_keys)
            ds["active_l3_window"] = len(active_l3_keys)

        shared_state["latencies"] = last_lat
        shared_state["pipeline_metrics"] = last_pipeline
        shared_state["graph_nodes"] = graph_nodes
        shared_state["graph_edges"] = shared_graph_edges
        shared_state["correlation_intel"] = top_correlated
        source_metrics = {}
        for record in batch_records:
            source_type = record.get("_source_type", data_source)
            source_metrics[source_type] = source_metrics.get(source_type, 0) + 1
        shared_state["source_metrics"] = {
            "current_batch_flows": source_metrics,
            "updated_at": time.time(),
        }
        shared_state["server_status"]["last_processing_time"] = time.time()
        shared_state["server_status"]["capture_active"] = capture_available
        shared_state["server_status"]["capture_available"] = capture_available
        shared_state["server_status"]["traffic_recent"] = has_recent_live
        capture_snapshot = get_capture_status()
        shared_state["server_status"]["capture"] = capture_snapshot
        shared_state["server_status"]["last_packet_time"] = capture_snapshot.get(
            "last_packet_time"
        )
        shared_state["server_status"]["processing_thread_alive"] = True

        shared_state["evals"] = merged_events

        shared_state["state_version"] += 1

    return evals, graph_nodes, edge_risk_list, last_pipeline


def _pipeline_worker():
    """Background worker executing the global NIDS pipeline independently of HTTP clients."""
    time.sleep(1.0)
    while True:
        try:
            _run_pipeline_cycle()
            with state_lock:
                shared_state["server_status"]["processing_thread_alive"] = True
                shared_state["server_status"]["last_processing_time"] = time.time()
        except Exception as exc:
            logger.exception("Error in global pipeline worker loop: %s", exc)
            with state_lock:
                shared_state["server_status"]["last_error"] = str(exc)
        time.sleep(0.75)


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/auth/status")
def auth_status():
    role = getattr(g, "auth_role", None)
    if role == "admin":
        return jsonify({"authenticated": True, "role": "admin"})
    approved = get_access_control_store().get_by_token(
        getattr(g, "client_device_token", None)
    )
    if approved:
        return jsonify({
            "authenticated": True,
            "role": "viewer",
            "approval_expires_at": approved["expires_at"],
        })
    pending = None
    with state_lock:
        for req in _pending_device_requests.values():
            if req.get("device_id") == getattr(g, "client_device_token", None):
                pending = req
                break
    return jsonify({
        "authenticated": False,
        "role": None,
        "access_status": "pending" if pending else "not_requested",
        "request_id": pending.get("request_id") if pending else None,
    })


@app.route("/api/auth/csrf")
def auth_csrf():
    session = getattr(g, "auth_session", None)
    token = session["csrf_token"] if session else (
        request.cookies.get("cybergraph_csrf") or getattr(g, "new_csrf_token", None)
    )
    response = jsonify({"csrf_token": token})
    if token and not request.cookies.get("cybergraph_csrf"):
        response.set_cookie(
            "cybergraph_csrf",
            token,
            max_age=24 * 60 * 60,
            httponly=False,
            secure=_secure_cookies_enabled(),
            samesite="Strict",
        )
    return response


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    payload = request.get_json(silent=True) or {}
    login_result, retry_after = auth_manager.login(
        payload.get("token"),
        request.remote_addr,
    )
    if retry_after:
        response = jsonify({"status": "ERROR", "message": "Login temporarily rate-limited."})
        response.headers["Retry-After"] = str(retry_after)
        return response, 429
    if not login_result:
        logger.warning("Administrator login failed from %s", request.remote_addr)
        return jsonify({"status": "ERROR", "message": "Invalid administrator token."}), 401

    response = jsonify({"status": "SUCCESS", "role": "admin"})
    response.set_cookie(
        AuthManager.SESSION_COOKIE,
        login_result["session_token"],
        max_age=AuthManager.SESSION_TTL_SECONDS,
        httponly=True,
        secure=_secure_cookies_enabled(),
        samesite="Strict",
    )
    response.set_cookie(
        "cybergraph_csrf",
        login_result["csrf_token"],
        max_age=AuthManager.SESSION_TTL_SECONDS,
        httponly=False,
        secure=_secure_cookies_enabled(),
        samesite="Strict",
    )
    return response


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    auth_manager.logout(request.cookies.get(AuthManager.SESSION_COOKIE))
    device_token = getattr(g, "client_device_token", None)
    if getattr(g, "auth_role", None) == "viewer" and device_token:
        approved = get_access_control_store().get_by_token(device_token)
        if approved:
            get_access_control_store().revoke(approved["device_id"])
            with state_lock:
                _authorized_monitored_devices.pop(approved["device_id"], None)
                _discovered_lan_hosts.discard(approved["client_ip"])
    if device_token:
        with state_lock:
            for request_id, pending in list(_pending_device_requests.items()):
                if pending.get("device_id") == device_token:
                    _pending_device_requests.pop(request_id, None)
    response = jsonify({"status": "SUCCESS"})
    response.delete_cookie(
        AuthManager.SESSION_COOKIE,
        secure=_secure_cookies_enabled(),
        samesite="Strict",
    )
    response.delete_cookie(
        "cybergraph_device_token",
        secure=_secure_cookies_enabled(),
        samesite="Strict",
    )
    response.delete_cookie(
        "cybergraph_csrf",
        secure=_secure_cookies_enabled(),
        samesite="Strict",
    )
    return response


@app.route("/api/auth/request-access", methods=["POST"])
def auth_request_access():
    payload = request.get_json(silent=True) or {}
    device_name = str(payload.get("device_name") or "Viewer device").strip()
    if not device_name or len(device_name) > 80:
        return jsonify({"status": "ERROR", "message": "Device name must be 1-80 characters."}), 400
    device_token = getattr(g, "client_device_token", None)
    client_ip = getattr(g, "client_ip", "127.0.0.1")
    with state_lock:
        req = process_client_request(client_ip=client_ip, device_token=device_token, auto_register=True)
        if req:
            req["device_name"] = device_name
            req["timestamp"] = time.time()
            return jsonify({
                "status": "PENDING",
                "request_id": req["request_id"],
            })
    return jsonify({"status": "ERROR", "message": "Could not register this device."}), 400


@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok", "timestamp": time.time()})


@app.route("/api/testing/synthetic_flows", methods=["POST"])
def inject_synthetic_flows():
    if os.environ.get(
        "CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION", ""
    ).strip().lower() not in ("1", "true", "yes"):
        return jsonify({"status": "ERROR", "message": "Synthetic injection is disabled."}), 404

    payload = request.get_json(silent=True) or {}
    flows = payload.get("flows")
    if not isinstance(flows, list) or not 1 <= len(flows) <= 10:
        return jsonify({
            "status": "ERROR",
            "message": "Provide between one and ten synthetic flow records.",
        }), 400

    validated_flows = []
    validator = FeatureSchemaValidator()
    source_network = ipaddress.ip_network("198.51.100.0/24")
    destination_network = ipaddress.ip_network("203.0.113.0/24")
    for index, flow in enumerate(flows):
        if not isinstance(flow, dict):
            return jsonify({"status": "ERROR", "message": f"Flow {index} must be an object."}), 400
        missing = [feature for feature in FEATURE_COLS if feature not in flow]
        if missing:
            return jsonify({
                "status": "ERROR",
                "message": f"Flow {index} is missing canonical features: {', '.join(missing)}",
            }), 400
        try:
            values = [float(flow[feature]) for feature in FEATURE_COLS]
            source_ip = ipaddress.ip_address(flow.get("_src_ip", ""))
            destination_ip = ipaddress.ip_address(flow.get("_dst_ip", ""))
        except (TypeError, ValueError) as exc:
            return jsonify({"status": "ERROR", "message": f"Flow {index} has invalid feature or address values: {exc}"}), 400
        if not np.isfinite(values).all():
            return jsonify({"status": "ERROR", "message": f"Flow {index} contains non-finite features."}), 400
        if source_ip not in source_network or destination_ip not in destination_network:
            return jsonify({
                "status": "ERROR",
                "message": "Synthetic endpoints must use 198.51.100.0/24 and 203.0.113.0/24.",
            }), 400
        valid, errors, _ = validator.validate_schema(flow)
        if not valid or errors:
            return jsonify({
                "status": "ERROR",
                "message": f"Flow {index} failed canonical schema validation: {errors}",
            }), 400

        record = copy.deepcopy(flow)
        record["label_enc"] = 0
        record["_source_type"] = "SYNTHETIC_FLOW"
        validated_flows.append(record)

    try:
        events, model_results = get_synthetic_inference_pipeline().process_records(
            validated_flows,
            resolve_node_type,
            _classify_attack_type,
        )
    except Exception:
        logger.exception("Synthetic inference failed.")
        return jsonify({
            "status": "ERROR",
            "message": "Synthetic model inference failed; no synthetic results were recorded.",
        }), 500

    with state_lock:
        shared_state["synthetic_evals"] = (
            events + shared_state["synthetic_evals"]
        )[:30]
        shared_state["synthetic_status"]["processed_flows"] += len(events)
        shared_state["synthetic_status"]["last_processed_at"] = time.time()
        shared_state["state_version"] += 1

    logger.info("Processed %d administrator-submitted synthetic flow(s).", len(events))
    return jsonify({
        "status": "SUCCESS",
        "source_type": "SYNTHETIC_FLOW",
        "processed": len(events),
        "model_results": model_results,
        "events": events,
    })


def _reset_mode_state(new_mode):
    """Clear previous-mode transient events, graph nodes, and stats on mode change.

    Preserves zero-trust device authorization state and blocked IP records.
    """
    global stream_cursor, attack_stream_cursor, _incident_external_nodes, _active_gnn_source_type
    if new_mode == "attack":
        attack_stream_cursor = 0
    elif new_mode == "offline":
        stream_cursor = 0
    _incident_external_nodes.clear()
    _active_gnn_source_type = None
    if gnn_stream is not None:
        with _gnn_lock:
            gnn_stream.reset()
    with state_lock:
        shared_state["evals"] = []
        shared_state["graph_nodes"] = []
        shared_state["graph_edges"] = []
        s = shared_state["stats"]
        s["total_flows"] = 0
        s["level1_normal"] = 0
        s["level2_suspicious"] = 0
        s["level3_critical"] = 0
        s["current_risk"] = 0.05
        s["peak_risk"] = 0.05
        s["risk_history"] = [0.05]
        shared_state["dataset_stats"] = {
            "packets": 0,
            "flows": 0,
            "risk_tiers": {"NORMAL": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
            "predicted_categories": {},
            "dataset_categories": {},
            "active_l2_window": 0,
            "active_l3_window": 0,
        }


@app.route("/api/set_mode", methods=["POST"])
def set_mode():
    init_engines()
    payload = request.get_json(silent=True) or {}
    m = payload.get("mode", "normal")
    if m not in ("normal", "attack", "offline"):
        return jsonify({"status": "ERROR", "message": "Unsupported stream mode."}), 400
    _reset_mode_state(m)
    with state_lock:
        shared_state["mode"] = m
        shared_state["state_version"] += 1
        v = shared_state["state_version"]
    logger.info(f"[GLOBAL MODE CHANGE] Server mode set to '{m}' (state_version={v})")
    return jsonify({"status": "SUCCESS", "mode": m, "state_version": v})


@app.route("/api/stream_step")
def stream_step():
    """Returns a read-only snapshot of the shared server state."""
    init_engines()
    with state_lock:
        snapshot = copy.deepcopy(shared_state)
        blocked_snapshot = {
            ip: {
                "timestamp": info.get("timestamp"),
                "incident_id": info.get("incident_id"),
                "level": info.get("level"),
                "dry_run": info.get("dry_run", True),
                "display_status": "BLOCKED — DRY RUN" if info.get("dry_run", True) else "BLOCKED",
            }
            for ip, info in _blocked_ips.items()
        }
    snapshot["blocked_sources"] = blocked_snapshot
    return jsonify(snapshot)


@app.route("/api/incidents")
def api_incidents():
    """Return persistent detections to any authenticated dashboard role."""
    database = get_incident_database()
    incidents = database.query_incidents(limit=500)
    for incident in incidents:
        raw_details = incident.get("raw_details")
        try:
            details = json.loads(raw_details) if raw_details else {}
        except (TypeError, ValueError):
            details = {}
        raw_explanation = incident.get("explanation")
        try:
            explanation = json.loads(raw_explanation) if raw_explanation else {}
        except (TypeError, ValueError):
            explanation = {}
        if not isinstance(explanation, dict):
            explanation = {}
        incident["source_type"] = details.get("source_type", "LEGACY")
        incident["level"] = details.get("level")
        incident["model_confidence"] = details.get("model_confidence", {})
        incident["xai_explanation"] = {
            key: explanation[key]
            for key in (
                "shap_available",
                "shap_status",
                "shap_top_features",
                "why_this_attack_reasons",
                "explanation_summary",
            )
            if key in explanation
        }
    return jsonify({
        "status": "SUCCESS",
        "incidents": incidents,
        "counts_by_severity": database.count_by_severity(),
        "response_actions": database.query_response_actions(limit=100),
    })


@app.route("/api/testing/health")
def api_testing_health():
    """Low-impact endpoint reserved for approved JMeter connectivity testing."""
    return jsonify({"status": "ok", "purpose": "authorized-capture-connectivity-test"})


@app.route("/api/capture/interfaces")
def api_capture_interfaces():
    interfaces = [
        {"name": str(name), "description": str(description)}
        for _index, name, description in get_capture_interfaces()
    ]
    return jsonify({"interfaces": interfaces})


@app.route("/api/capture", methods=["POST"])
def api_capture_control():
    global _capture_initialized
    init_engines()
    payload = request.get_json(silent=True) or {}
    action = payload.get("action")
    if action == "start":
        interface = payload.get("interface")
        if not isinstance(interface, str) or not interface.strip():
            return jsonify({
                "status": "ERROR",
                "message": "Select an explicit packet-capture interface before starting capture.",
            }), 400
        try:
            start_capture(iface=interface.strip())
        except (RuntimeError, ValueError) as exc:
            record_capture_error(str(exc), interface.strip())
            logger.warning("Administrator capture start failed: %s", exc)
            return jsonify({"status": "ERROR", "message": str(exc)}), 409
        _capture_initialized = True
    elif action == "stop":
        stop_capture()
        if get_capture_status().get("running"):
            return jsonify({
                "status": "ERROR",
                "message": "Capture did not stop; check the selected interface and capture logs.",
            }), 503
        _capture_initialized = False
    else:
        return jsonify({
            "status": "ERROR",
            "message": "Capture action must be 'start' or 'stop'.",
        }), 400

    snapshot = get_capture_status()
    with state_lock:
        shared_state["server_status"]["capture"] = snapshot
        shared_state["server_status"]["capture_active"] = snapshot["running"]
        shared_state["server_status"]["capture_available"] = snapshot["running"]
        shared_state["state_version"] += 1
    return jsonify({"status": "SUCCESS", "capture": snapshot})


@app.route("/api/pipeline_diag")
def pipeline_diag():
    """Returns the last 5 processed live flows with full diagnostic breakdown.
    Used to numerically validate that the ML pipeline is scoring correctly.
    """
    init_engines()
    from modules.live_traffic_engine import _diag_flows
    return jsonify({
        "description": "Last 5 live flows processed through the ML pipeline",
        "note": "ae_raw_mse should be < ae_mse_max=53.2 for normal traffic; xgb should be < 0.35 for normal",
        "ae_mse_max": 53.19590666580561,
        "ae_threshold": 0.08100921690464065,
        "flows": list(_diag_flows),
        "flow_count": len(_diag_flows),
    })


@app.route("/api/graph_intelligence")
def graph_intelligence():
    """Returns correlation engine data + Kill Chain stage analysis."""
    init_engines()
    top_correlated = correlation_engine.get_top_correlated(top_n=10)
    return jsonify({
        "correlated_ips": top_correlated,
        "kill_chain_stages": list(correlation_engine._timelines.keys()) if hasattr(correlation_engine, '_timelines') else [],
        "escalation_count": sum(1 for ip in correlation_engine._timelines if correlation_engine._build_report(ip).get("escalation_detected", False))
    })


@app.route("/api/pipeline_explain")
def pipeline_explain():
    """Returns the last flow's pipeline step breakdown and SHAP explanation."""
    init_engines()
    state = dict(_last_pipeline_state)
    explain_state = dict(_last_explain_state)

    xai_report = None
    if explain_state and "raw_feat_1d" in explain_state:
        try:
            from train_xgboost_ae import FEATURE_COLS

            xai_report = xai_engine.explain_flow_edge(
                edge_attr=explain_state["edge_attr"],
                risk_score=explain_state["risk_score"],
                source_host=explain_state["source_host"],
                target_service=explain_state["target_service"],
                raw_feat_1d=explain_state["raw_feat_1d"],
                xgb_model=explain_state["xgb_model"],
                feature_cols=FEATURE_COLS,
            )
        except Exception:
            logger.exception("Could not generate the requested pipeline explanation.")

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


@app.route("/api/attack_journey/<src_ip>")
def attack_journey(src_ip):
    """Returns the multi-hop attack journey for a specific source IP."""
    init_engines()
    timeline = correlation_engine.get_timeline(src_ip)
    journey = attack_journey_engine._journeys.get(src_ip)
    top_priority = attack_journey_engine.get_top_threat_priorities(limit=1)

    if journey and journey["timeline"]:
        return jsonify({
            "source_ip": src_ip,
            "journey_path": journey["journey_path"],
            "route_string": journey["route_string"],
            "timeline": journey["timeline"][-10:],
            "attack_objective": journey.get("timeline", [{}])[-1].get("stage", "Unknown"),
            "threat_priority_score": top_priority[0]["threat_priority_score"] if top_priority else 0,
            "threat_priority_tier": top_priority[0]["threat_priority_tier"] if top_priority else "LOW",
            "detection_lead_time_sec": journey.get("detection_lead_time_sec", 0),
            "early_detection_time": journey.get("early_t"),
            "critical_detection_time": journey.get("critical_t"),
        })
    else:
        return jsonify({
            "source_ip": src_ip,
            "message": "No attack journey data found for this IP.",
            "timeline": timeline,
        })


@app.route("/api/threat_priorities")
def threat_priorities():
    """Returns ranked threat priority queue from Attack Journey Engine."""
    init_engines()
    priorities = attack_journey_engine.get_top_threat_priorities(limit=10)
    for p in priorities:
        src_ip = p["source_ip"]
        correlation_report = correlation_engine._build_report(src_ip)
        mitre_mappings = mitre_mapper.map_flow_to_techniques(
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
            for m in mitre_mappings
        ]
    return jsonify({
        "priorities": priorities,
        "mitre_supported": ["T1046", "T1110", "T1498"],
        "total_active_threats": len(priorities),
    })


@app.route("/api/simulate_attack_path")
def simulate_attack_path():
    """Defensive 'What-If' Attack Path Simulator."""
    init_engines()
    start_host = request.args.get("host", "10.0.0.21")
    target_port = int(request.args.get("port", 3306))
    strategy = request.args.get("strategy", "lateral_movement")
    sim = attack_journey_engine.simulate_attack_path(
        start_host=start_host, target_port=target_port,
        strategy=strategy, bari_engine=bari_engine
    )
    return jsonify(sim)


@app.route("/api/mitre_mappings")
def mitre_mappings():
    """Returns all supported MITRE ATT&CK technique mappings and metadata."""
    init_engines()
    supported = []
    for tech_id in mitre_mapper.get_supported_techniques():
        info = mitre_mapper.get_technique_info(tech_id)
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

def normalize_firewall_ip(value: str) -> str:
    """
    Validate and normalize a target IPv4 address.

    Removes known dashboard node prefixes, but does not
    modify the actual IP address.
    """
    if not value:
        raise ValueError("Missing IP address.")

    clean_ip = str(value).strip()

    for prefix in (
        "HOST:",
        "SERVICE:",
        "EXTERNAL:",
        "GATEWAY:",
        "EXT:",
        "GW:",
        "PENDING:",
        "SUSPICIOUS:",
    ):
        if clean_ip.startswith(prefix):
            clean_ip = clean_ip[len(prefix):].strip()
            break

    try:
        return str(ipaddress.IPv4Address(clean_ip))
    except ipaddress.AddressValueError as exc:
        raise ValueError("A valid IPv4 address is required.") from exc
@app.route("/api/export_report")
def export_report():
    import html as _html

    init_engines()
    with state_lock:
        st = copy.deepcopy(shared_state["stats"])
        evals_snapshot = copy.deepcopy(shared_state.get("evals", []))
        actions_snapshot = copy.deepcopy(shared_state.get("response_actions", []))
        blocked_snapshot = copy.deepcopy(_blocked_ips)
        auth_devs = copy.deepcopy(list(_authorized_monitored_devices.values()))
        capture_snap = copy.deepcopy(shared_state.get("server_status", {}).get("capture", {}))

    incidents = get_incident_database().query_incidents(limit=100)

    def _esc(val):
        return _html.escape("" if val is None else str(val), quote=True)

    device_rows = "".join(
        f"<tr>"
        f"<td>{_esc(d.get('client_ip'))}</td>"
        f"<td>{_esc('SERVER' if d.get('is_server') else 'APPROVED VIEWER')}</td>"
        f"<td>{_esc(d.get('device_name', 'Device'))}</td>"
        f"<td>{_esc(d.get('status', 'AUTHORIZED'))}</td>"
        f"</tr>"
        for d in auth_devs
    ) or "<tr><td colspan='4'>No authorized devices recorded.</td></tr>"

    blocked_rows = "".join(
        f"<tr>"
        f"<td>{_esc(ip)}</td>"
        f"<td>{_esc('BLOCKED — DRY RUN' if info.get('dry_run', True) else 'BLOCKED')}</td>"
        f"<td>{_esc(info.get('level', 'Level 3'))}</td>"
        f"<td>{_esc(info.get('incident_id') or '-')}</td>"
        f"<td>{_esc(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(info.get('timestamp', time.time()))))}</td>"
        f"</tr>"
        for ip, info in blocked_snapshot.items()
    ) or "<tr><td colspan='5'>No blocked source IPs.</td></tr>"

    incident_rows_list = []
    for inc in incidents:
        try:
            details = json.loads(inc.get("raw_details") or "{}")
        except (TypeError, ValueError):
            details = {}
        try:
            xai = json.loads(inc.get("explanation") or "{}") if isinstance(inc.get("explanation"), str) else (inc.get("explanation") or {})
        except (TypeError, ValueError):
            xai = {}
        shap_feats = xai.get("shap_top_features") or xai.get("top_contributing_features") or []
        if shap_feats:
            if isinstance(shap_feats[0], (list, tuple)):
                shap_text = ", ".join(f"{name}={float(val):.4f}" for name, val in shap_feats[:3])
            else:
                shap_text = ", ".join(f"{f.get('feature')}={float(f.get('importance', 0)):.4f}" for f in shap_feats[:3])
        else:
            shap_text = "SHAP unavailable for this incident"
        incident_rows_list.append(
            f"<tr>"
            f"<td><code>{_esc(inc.get('incident_id'))}</code></td>"
            f"<td>{_esc(inc.get('severity'))} ({_esc(details.get('level') or inc.get('attack_type') or '')})</td>"
            f"<td>{_esc(inc.get('src_ip'))}:{_esc(inc.get('src_port') or '?')} &rarr; {_esc(inc.get('dst_ip'))}:{_esc(inc.get('dst_port') or '?')} ({_esc(inc.get('protocol'))})</td>"
            f"<td>{float(inc.get('final_risk_score') or 0.0):.4f}</td>"
            f"<td>{_esc(shap_text)}</td>"
            f"<td>{_esc(inc.get('response_status') or 'open')}</td>"
            f"<td>{_esc(inc.get('created_at') or '')}</td>"
            f"</tr>"
        )
    incident_rows = "".join(incident_rows_list) or "<tr><td colspan='7'>No Level 2 or Level 3 incidents recorded.</td></tr>"

    action_rows = "".join(
        f"<tr>"
        f"<td>{_esc(a.get('actor_role', 'ADMIN'))}</td>"
        f"<td>{_esc(a.get('action'))}</td>"
        f"<td>{_esc(a.get('ip_address'))}</td>"
        f"<td>{_esc(a.get('status'))}</td>"
        f"<td>{_esc(a.get('execution_mode'))}</td>"
        f"<td>{_esc(a.get('message'))}</td>"
        f"</tr>"
        for a in actions_snapshot[:30]
    ) or "<tr><td colspan='6'>No response actions recorded.</td></tr>"

    report_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>CYBERGRAPH COMMAND CENTER — Executive Incident Audit Report</title>
    <style>
        body {{ font-family: 'Segoe UI', sans-serif; margin: 36px; color: #1e293b; line-height: 1.5; background: #f8fafc; }}
        h1 {{ color: #0f172a; border-bottom: 3px solid #0284c7; padding-bottom: 10px; margin-bottom: 8px; }}
        .toolbar {{ margin: 12px 0 20px; display: flex; gap: 10px; }}
        .btn {{ padding: 8px 14px; border-radius: 6px; border: 1px solid #0284c7; background: #0284c7; color: #fff; text-decoration: none; font-weight: 600; cursor: pointer; font-size: 13px; }}
        .btn-sec {{ background: #fff; color: #0284c7; }}
        .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
        .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
        .kpi {{ background: #f1f5f9; padding: 10px; border-radius: 6px; }}
        .kpi-label {{ font-size: 11px; color: #475569; text-transform: uppercase; font-weight: 700; }}
        .kpi-val {{ font-size: 20px; font-weight: 700; color: #0f172a; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
        th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
        th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
        @media print {{ .toolbar {{ display: none; }} body {{ margin: 12px; background: #fff; }} }}
    </style>
</head>
<body>
    <h1>CYBERGRAPH COMMAND CENTER — Executive Incident Audit Report</h1>
    <p><strong>Generated On:</strong> {_esc(time.strftime('%Y-%m-%d %H:%M:%S'))} &nbsp;|&nbsp;
       <strong>Capture Adapter:</strong> {_esc(capture_snap.get('friendly_name') or capture_snap.get('iface') or 'Wi-Fi')} &nbsp;|&nbsp;
       <strong>Capture Status:</strong> {_esc('ACTIVE' if capture_snap.get('running') else (capture_snap.get('last_error') or 'STOPPED'))}</p>

    <div class="toolbar">
        <button class="btn" onclick="window.print()">Print / Save as PDF</button>
        <a class="btn btn-sec" href="/api/export_report?download=1">Download HTML Report</a>
    </div>

    <div class="card">
        <h3>System Telemetry Summary</h3>
        <div class="grid">
            <div class="kpi"><div class="kpi-label">Data Source</div><div class="kpi-val" style="font-size:14px;">{_esc(st.get('current_data_source'))}</div></div>
            <div class="kpi"><div class="kpi-label">Flows (Current Batch)</div><div class="kpi-val">{int(st.get('total_flows', 0))}</div></div>
            <div class="kpi"><div class="kpi-label">Level 1 / Level 2 / Level 3</div><div class="kpi-val">{int(st.get('level1_normal', 0))} / {int(st.get('level2_suspicious', 0))} / {int(st.get('level3_critical', 0))}</div></div>
            <div class="kpi"><div class="kpi-label">Packets / Finalized Flows</div><div class="kpi-val" style="font-size:15px;">{int(capture_snap.get('packets', 0))} / {int(capture_snap.get('flows_finalized', 0))}</div></div>
        </div>
    </div>

    <div class="card">
        <h3>Authorized Devices ({len(auth_devs)})</h3>
        <table>
            <thead><tr><th>IP Address</th><th>Role</th><th>Device Name</th><th>Status</th></tr></thead>
            <tbody>{device_rows}</tbody>
        </table>
    </div>

    <div class="card">
        <h3>Blocked Sources ({len(blocked_snapshot)})</h3>
        <table>
            <thead><tr><th>Blocked IP</th><th>Status</th><th>Severity</th><th>Incident ID</th><th>Blocked At</th></tr></thead>
            <tbody>{blocked_rows}</tbody>
        </table>
    </div>

    <div class="card">
        <h3>Recorded Security Incidents (Level 2 &amp; Level 3: {len(incidents)})</h3>
        <table>
            <thead><tr><th>Incident ID</th><th>Severity / Type</th><th>Flow</th><th>Risk</th><th>SHAP Explanation</th><th>Response</th><th>Timestamp</th></tr></thead>
            <tbody>{incident_rows}</tbody>
        </table>
    </div>

    <div class="card">
        <h3>Administrator Response Audit Log ({len(actions_snapshot)})</h3>
        <table>
            <thead><tr><th>Actor</th><th>Action</th><th>Target IP</th><th>Status</th><th>Execution Mode</th><th>Details</th></tr></thead>
            <tbody>{action_rows}</tbody>
        </table>
    </div>
</body>
</html>"""

    headers = {}
    if request.args.get("download") in ("1", "true", "yes"):
        headers["Content-Disposition"] = 'attachment; filename="cybergraph-audit-report.html"'
    return Response(report_html, mimetype="text/html", headers=headers)


@app.route("/api/execute_real_block", methods=["POST"])
def execute_real_block():
    init_engines()

    # Only an administrator can execute the server-side response.
    if not is_admin_request():
        logger.warning(
            "[SECURITY 403] Unauthorized firewall block attempt from %s",
            request.remote_addr,
        )
        return jsonify({
            "status": "ERROR",
            "message": "Administrative access required.",
        }), 403

    data = request.get_json(silent=True) or {}
    target_ip = data.get("ip") or request.args.get("ip")

    try:
        clean_ip = normalize_firewall_ip(target_ip)
    except ValueError as exc:
        return jsonify({
            "status": "ERROR",
            "message": str(exc),
        }), 400

    incident_id = data.get("incident_id")
    if incident_id is not None:
        incident = get_incident_database().get_incident(str(incident_id))
        if not incident:
            return jsonify({
                "status": "ERROR",
                "message": "The selected incident no longer exists.",
            }), 404
        if incident.get("src_ip") != clean_ip:
            return jsonify({
                "status": "ERROR",
                "message": "The selected incident does not match the requested source IP.",
            }), 400
        try:
            incident_details = json.loads(incident.get("raw_details") or "{}")
        except (TypeError, ValueError):
            incident_details = {}
        if "Level 3" not in str(incident_details.get("level", "")):
            return jsonify({
                "status": "ERROR",
                "message": "Block response is available only for a Level 3 incident.",
            }), 409
        if incident_details.get("source_type") != "LIVE_CAPTURE":
            return jsonify({
                "status": "ERROR",
                "message": "Block response requires a LIVE_CAPTURE incident.",
            }), 409

    if fw_executor is None:
        return jsonify({
            "status": "ERROR",
            "message": "Firewall executor is not initialized.",
        }), 503

    try:
        result = fw_executor.execute_block(
            clean_ip,
            force_real=False,
        )
        result["audit"] = _record_response_action(
            "BLOCK", clean_ip, result, incident_id=str(incident_id) if incident_id else None
        )

        is_dry_run = result.get("status") != "REAL_FIREWALL_RULE_APPLIED"
        # Record into application-level blocked set for graph suppression
        with state_lock:
            _blocked_ips[clean_ip] = {
                "timestamp": time.time(),
                "incident_id": str(incident_id) if incident_id else None,
                "level": "Level 3",
                "dry_run": is_dry_run,
                "status": result.get("status"),
                "execution_mode": result.get("execution_mode"),
            }
            if not is_dry_run:
                shared_state["stats"]["real_os_rules_applied"] += 1
            shared_state["state_version"] += 1
            result["dry_run"] = is_dry_run
            result["display_status"] = "BLOCKED — DRY RUN" if is_dry_run else "BLOCKED"

        return jsonify(result)

    except Exception:
        logger.exception(
            "Unexpected firewall block error for %s",
            clean_ip,
        )

        return jsonify({
            "status": "ERROR",
            "message": "Unexpected firewall execution error.",
        }), 500

@app.route("/api/unblock_ip", methods=["POST"])
def api_unblock_ip():
    init_engines()

    if not is_admin_request():
        logger.warning(
            "[SECURITY 403] Unauthorized firewall unblock attempt from %s",
            request.remote_addr,
        )
        return jsonify({
            "status": "ERROR",
            "message": "Administrative access required.",
        }), 403

    data = request.get_json(silent=True) or {}
    target_ip = data.get("ip") or request.args.get("ip")

    try:
        clean_ip = normalize_firewall_ip(target_ip)
    except ValueError as exc:
        return jsonify({
            "status": "ERROR",
            "message": str(exc),
        }), 400

    if fw_executor is None:
        return jsonify({
            "status": "ERROR",
            "message": "Firewall executor is not initialized.",
        }), 503

    try:
        result = fw_executor.execute_unblock(clean_ip)
        result["audit"] = _record_response_action("UNBLOCK", clean_ip, result)

        with state_lock:
            _blocked_ips.pop(clean_ip, None)
            shared_state["state_version"] += 1

        return jsonify(result)

    except Exception:
        logger.exception(
            "Unexpected firewall unblock error for %s",
            clean_ip,
        )

        return jsonify({
            "status": "ERROR",
            "message": "Unexpected firewall unblock error.",
        }), 500


@app.before_request
def handle_device_access_request():
    if request.path.startswith("/static") or request.path.startswith("/favicon"):
        return None

    token = request.cookies.get("cybergraph_device_token")
    if not token:
        token = secrets.token_urlsafe(32)
        g.new_device_token = token
    else:
        g.new_device_token = None

    client_ip = request.remote_addr or "127.0.0.1"
    g.client_device_token = token
    g.client_ip = client_ip

    process_client_request(client_ip=client_ip, device_token=token, auto_register=False)

    session_token = request.cookies.get(AuthManager.SESSION_COOKIE)
    g.auth_session = auth_manager.get_session(session_token)
    g.auth_role = (
        "admin" if g.auth_session
        else "viewer" if get_access_control_store().get_by_token(token)
        else None
    )
    if g.auth_role == "admin":
        with state_lock:
            for request_id, pending in list(_pending_device_requests.items()):
                if pending.get("device_id") == token:
                    _pending_device_requests.pop(request_id, None)

    csrf_cookie = request.cookies.get("cybergraph_csrf")
    if g.auth_session:
        g.csrf_cookie_to_set = g.auth_session["csrf_token"] if (
            csrf_cookie != g.auth_session["csrf_token"]
        ) else None
    else:
        g.csrf_cookie_to_set = secrets.token_urlsafe(32) if not csrf_cookie else None
    g.new_csrf_token = g.csrf_cookie_to_set or csrf_cookie

    if not request.path.startswith("/api/"):
        return None

    is_public = request.path in _AUTH_PUBLIC_PATHS
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and not _csrf_valid():
        return jsonify({"status": "ERROR", "message": "CSRF validation failed."}), 403

    if is_public:
        return None
    if g.auth_role is None:
        return jsonify({"status": "ERROR", "message": "Authentication or device approval required."}), 401
    if request.path in _ADMIN_ONLY_PATHS and g.auth_role != "admin":
        return jsonify({"status": "ERROR", "message": "Administrator authorization required."}), 403
    return None


@app.after_request
def set_device_token_cookie(response):
    if hasattr(g, "new_device_token") and g.new_device_token:
        response.set_cookie(
            "cybergraph_device_token",
            g.new_device_token,
            max_age=AccessControlStore.APPROVAL_TTL_SECONDS,
            httponly=True,
            secure=_secure_cookies_enabled(),
            samesite="Strict",
        )
    csrf_token = getattr(g, "csrf_cookie_to_set", None)
    if csrf_token:
        response.set_cookie(
            "cybergraph_csrf",
            csrf_token,
            max_age=AuthManager.SESSION_TTL_SECONDS,
            httponly=False,
            secure=_secure_cookies_enabled(),
            samesite="Strict",
        )
    return response


def is_admin_request() -> bool:
    return getattr(g, "auth_role", None) == "admin"


@app.route("/api/device_requests", methods=["GET"])
def api_device_requests():
    if is_admin_request():
        return jsonify({
            "status": "SUCCESS",
            "is_admin": True,
            "authorized_devices": get_authorized_devices(),
            "pending_requests": get_pending_requests(),
        })

    device = get_access_control_store().get_by_token(g.client_device_token)
    return jsonify({
        "status": "SUCCESS",
        "is_admin": False,
        "authorized_devices": [{
            "device_id": device["device_id"],
            "client_ip": device["client_ip"],
            "device_name": device["device_name"],
            "status": "AUTHORIZED",
            "is_server": False,
            "expires_at": device["expires_at"],
        }] if device else [],
        "pending_requests": [],
    })


@app.route("/api/approve_device", methods=["POST"])
def api_approve_device():
    if not is_admin_request():
        logger.warning("Unauthorized approve_device attempt from %s", request.remote_addr)
        return jsonify({
            "status": "ERROR",
            "message": "Forbidden: Administrative access required"
        }), 403

    data = request.get_json(silent=True) or {}
    req_id = data.get("request_id")

    if not req_id:
        return jsonify({"status": "ERROR", "message": "Missing request_id."}), 400

    try:
        res = approve_device_request(req_id)
    except ValueError as exc:
        return jsonify({"status": "ERROR", "message": str(exc)}), 409
    if res:
        with state_lock:
            shared_state["state_version"] += 1
        return jsonify({"status": "SUCCESS", "approved_device": res})
    return jsonify({"status": "ERROR", "message": f"Pending request or device '{req_id}' not found"}), 404


@app.route("/api/reject_device", methods=["POST"])
def api_reject_device():
    if not is_admin_request():
        logger.warning("Unauthorized reject_device attempt from %s", request.remote_addr)
        return jsonify({
            "status": "ERROR",
            "message": "Forbidden: Administrative access required"
        }), 403

    data = request.get_json(silent=True) or {}
    req_id = data.get("request_id")

    if not req_id:
        return jsonify({"status": "ERROR", "message": "Missing request_id."}), 400

    ok = reject_device_request(req_id)
    if ok:
        with state_lock:
            shared_state["state_version"] += 1
        return jsonify({"status": "SUCCESS", "message": f"Device request '{req_id}' rejected"})
    return jsonify({"status": "ERROR", "message": f"Request '{req_id}' not found"}), 404


@app.route("/api/revoke_device", methods=["POST"])
def api_revoke_device():
    if not is_admin_request():
        logger.warning("Unauthorized revoke_device attempt from %s", request.remote_addr)
        return jsonify({
            "status": "ERROR",
            "message": "Forbidden: Administrative access required"
        }), 403

    data = request.get_json(silent=True) or {}
    req_id = data.get("device_id")

    if not req_id:
        return jsonify({"status": "ERROR", "message": "Missing device_id."}), 400

    ok = revoke_device_authorization(req_id)
    if ok:
        with state_lock:
            shared_state["state_version"] += 1
        return jsonify({"status": "SUCCESS", "message": f"Device '{req_id}' authorization revoked"})
    return jsonify({"status": "ERROR", "message": f"Device '{req_id}' not found or cannot be revoked"}), 404


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    port = int(os.environ.get("CYBERGRAPH_PORT", "5000"))
    host = os.environ.get("CYBERGRAPH_HOST", "0.0.0.0")

    # Initialize engines and auto-start capture on the detected physical interface
    # before opening the HTTP server, so capture is active from the first request.
    init_engines()

    # ── Determine reachable addresses ────────────────────────────────────────
    lan_ip = get_server_local_ip()
    if not lan_ip or lan_ip in ("127.0.0.1", "0.0.0.0"):
        # socket fallback: asks the OS which outbound IP it would use
        try:
            _s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            _s.connect(("8.8.8.8", 80))
            lan_ip = _s.getsockname()[0]
            _s.close()
        except Exception:
            lan_ip = "127.0.0.1"

    # Tailscale address (100.x.x.x range) — only shown when actually present
    tailscale_ip = None
    try:
        import psutil as _ps
        for _iface_name, _addrs in _ps.net_if_addrs().items():
            if "tailscale" in _iface_name.lower():
                for _snic in _addrs:
                    if getattr(_snic, "family", None) == 2:
                        _sip = _snic.address
                        if _sip.startswith("100."):
                            tailscale_ip = _sip
                            break
            if tailscale_ip:
                break
    except Exception:
        pass

    # ── Capture / interface summary ───────────────────────────────────────────
    capture_snapshot = get_capture_status()
    capture_iface_raw  = (
        capture_snapshot.get("iface")
        or capture_snapshot.get("selected_interface")
        or "not selected"
    )
    capture_running = capture_snapshot.get("running", False)
    capture_error   = capture_snapshot.get("last_error", "")

    # Friendly description from Windows IP Helper (best effort)
    capture_iface_label = capture_iface_raw
    try:
        from live_capture import _get_windows_physical_ifaces
        for _wi in _get_windows_physical_ifaces():
            if _wi["npcap_name"] == capture_iface_raw:
                capture_iface_label = f"{_wi['description']} (IP {_wi['ipv4']})"
                break
    except Exception:
        pass

    # ── Network profile summary ───────────────────────────────────────────────
    _net_profile = get_active_network_profile()
    _iface_name  = _net_profile.get("iface", "unknown")
    _local_ip    = _net_profile.get("local_ip", lan_ip)
    _subnet      = _net_profile.get("local_subnet", "unknown")
    _gateway     = _net_profile.get("default_gateway", "unknown")

    # ── ML / model status ─────────────────────────────────────────────────────
    _xgb_ok  = traffic_engine is not None and getattr(traffic_engine, "xgb_model", None) is not None
    _ae_ok   = traffic_engine is not None and getattr(traffic_engine, "ae_model", None) is not None
    _gnn_ok  = gnn_stream is not None
    _shap_ok = False
    try:
        import shap as _shap_mod  # noqa: F401
        _shap_ok = True
    except ImportError:
        pass

    # ── Admin token location (never print the secret itself) ─────────────────
    _token_path = auth_manager._token_file()

    # ── Banner ────────────────────────────────────────────────────────────────
    _W = 62
    print()
    print("=" * _W)
    print("  CYBERGRAPH COMMAND CENTER")
    print("=" * _W)
    print(f"  Server Binding  : http://{host}:{port}")
    print(f"  Local URL       : http://127.0.0.1:{port}")
    if lan_ip and lan_ip not in ("127.0.0.1", "0.0.0.0"):
        print(f"  LAN URL         : http://{lan_ip}:{port}")
    if tailscale_ip:
        print(f"  TAILSCALE URL   : http://{tailscale_ip}:{port}")
    else:
        print("  TAILSCALE       : NOT INSTALLED / NOT AVAILABLE")
        print("    (Cross-network remote viewer access requires Tailscale or VPN)")
    print()
    print(f"  Network Iface   : {_iface_name}")
    print(f"  Capture Iface   : {capture_iface_label}")
    print(f"  Local IPv4      : {_local_ip}")
    print(f"  Subnet          : {_subnet}")
    print(f"  Gateway         : {_gateway}")
    print()
    _cap_status = "ACTIVE" if capture_running else (
        f"FAILED — {capture_error}" if capture_error else "NOT STARTED"
    )
    print(f"  Live Capture    : {_cap_status}")
    print(f"  ML Pipeline     : {'READY' if _xgb_ok else 'PARTIAL'}")
    print(f"  XGBoost         : {'READY' if _xgb_ok else 'NOT LOADED'}")
    print(f"  Autoencoder     : {'READY' if _ae_ok else 'NOT LOADED'}")
    print(f"  Temporal GNN    : {'READY' if _gnn_ok else 'NOT LOADED'}")
    print(f"  SHAP            : {'AVAILABLE' if _shap_ok else 'NOT INSTALLED'}")
    print()
    print("  MITRE ATT&CK    : ACTIVE")
    print("  Supported Levels: LEVEL 1 / LEVEL 2 / LEVEL 3")
    print()
    print("  Admin token     : stored at")
    print(f"    {_token_path}")
    print("  (Use that token to sign in as administrator.)")
    print("=" * _W)
    print()

    logger.info("Starting CyberGraph server on %s:%s", host, port)
    try:
        app.run(host=host, port=port, debug=False)
    finally:
        stop_capture()