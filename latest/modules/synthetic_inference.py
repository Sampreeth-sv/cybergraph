"""Isolated inference stack for administrator-triggered synthetic flow tests."""

import os
import threading

import joblib
import torch

from modules.attack_journey_engine import AttackJourneyEngine
from modules.bari_engine import BARIEngine
from modules.correlation_engine import CorrelationEngine
from modules.dynamic_temporal_gnn import DynamicBipartiteTemporalGNN
from modules.live_traffic_engine import LiveTrafficEngine
from modules.mitre_attack_mapper import MITREAttackMapper
from modules.online_graph_stream import OnlineGraphStream
from modules.realtime_alert_engine import RealtimeAlertEngine
from train_xgboost_ae import load_dataset


class SyntheticInferencePipeline:
    """Runs the production model stack without mutating live capture or metrics."""

    def __init__(self, models_dir):
        self.traffic_engine = LiveTrafficEngine()
        self.gnn_stream = None
        scalers_path = os.path.join(models_dir, "gnn_scalers.pkl")
        model_path = os.path.join(models_dir, "dynamic_temporal_gnn.pt")
        if os.path.exists(scalers_path) and os.path.exists(model_path):
            scalers = joblib.load(scalers_path)
            gnn_model = DynamicBipartiteTemporalGNN(
                host_dim=8,
                service_dim=8,
                edge_dim=9,
                hidden_dim=32,
            )
            gnn_model.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            self.gnn_stream = OnlineGraphStream(
                gnn_model, scalers, window_size=100
            )

        dataset = load_dataset()
        benign = dataset[dataset["label_enc"] == 0][
            ["IPV4_SRC_ADDR", "L4_DST_PORT", "PROTOCOL"]
        ]
        self.bari_engine = BARIEngine()
        self.bari_engine.learn_normal_baseline(benign)
        self.alert_engine = RealtimeAlertEngine(
            enable_real_blocking=False,
            bari_engine=self.bari_engine,
        )
        self.correlation_engine = CorrelationEngine()
        self.mitre_mapper = MITREAttackMapper()
        self._lock = threading.Lock()

    def process_records(self, records, node_type_resolver, classify_attack_type):
        events = []
        latest_metrics = None
        with self._lock:
            for record in records:
                valid, errors, _ = self.traffic_engine.validator.validate_schema(record)
                if not valid or errors:
                    raise ValueError("Invalid synthetic flow schema: {}".format(errors))

                flow = self.traffic_engine.process_flow_record(record)
                gnn_risk = 0.0
                graph_snapshot = None
                if self.gnn_stream is not None:
                    self.gnn_stream.ingest_flow(flow)
                    probs, graph_snapshot, _, _, edge_probabilities = (
                        self.gnn_stream.evaluate_realtime_gnn_risk()
                    )
                    if len(probs):
                        edge_key = (
                            "HOST:{}".format(flow["src_ip"]),
                            "SERVICE:{}/{}".format(flow["dst_port"], flow["protocol"]),
                        )
                        gnn_risk = edge_probabilities.get(edge_key, 0.0)

                xgb_probability = float(flow["xgb_prob"])
                ae_score = float(flow["ae_score"])
                fusion_score = float(flow["fusion_score"])
                has_gnn_evidence = (
                    xgb_probability >= 0.70
                    or fusion_score >= 0.35
                    or (
                        ae_score >= 0.50
                        and (xgb_probability >= 0.40 or fusion_score >= 0.20)
                    )
                )
                final_risk = max(fusion_score, gnn_risk) if has_gnn_evidence else fusion_score
                bari_result = self.bari_engine.score(
                    src_ip=flow["src_ip"],
                    dst_port=flow["dst_port"],
                    protocol=flow["protocol"],
                    gnn_risk=final_risk,
                    timestamp=flow["timestamp"],
                )
                event = self.alert_engine.process_flow_eval(
                    flow,
                    risk_score=final_risk,
                    snapshot=graph_snapshot,
                    xgb_model=self.traffic_engine.xgb_model,
                    bari_res=bari_result,
                    node_type_resolver=node_type_resolver,
                )
                correlation = self.correlation_engine.record_event(
                    src_ip=flow["src_ip"],
                    dst_ip=flow["dst_ip"],
                    dst_port=flow["dst_port"],
                    protocol=flow["protocol"],
                    attack_type=classify_attack_type(flow),
                    gnn_risk=final_risk,
                    xgb_prob=xgb_probability,
                    ae_score=ae_score,
                    fusion_score=fusion_score,
                    risk_level=event["level"],
                    geo={},
                    capture_ms=flow["latency_breakdown"]["capture_latency_ms"],
                    feature_prep_ms=flow["latency_breakdown"]["feature_prep_ms"],
                    gnn_infer_ms=flow["latency_breakdown"]["gnn_inference_ms"],
                )
                event["mitre_mappings"] = self.mitre_mapper.map_flow_to_techniques(
                    flow_record=flow,
                    bari_result=bari_result,
                    correlation_result=correlation,
                    attack_journey=event.get("attack_journey", {}),
                )
                event["source_type"] = "SYNTHETIC_FLOW"
                event["model_results"] = {
                    "xgb_prob": xgb_probability,
                    "ae_score": ae_score,
                    "fusion_score": fusion_score,
                    "gnn_risk": float(gnn_risk),
                    "final_risk": float(final_risk),
                }
                events.append(event)
                latest_metrics = event["model_results"]
        return events, latest_metrics
