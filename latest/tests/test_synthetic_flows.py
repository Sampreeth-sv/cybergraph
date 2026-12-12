import os

import pytest

import app as app_module
from modules.feature_schema_validator import FeatureSchemaValidator
from modules.synthetic_inference import SyntheticInferencePipeline
from scripts.simulate_live_attacks import ATTACK_CATEGORIES, generate_attack_flow
from train_xgboost_ae import FEATURE_COLS
from tests.test_authentication import _csrf, _login_admin, _post, _remote


@pytest.mark.parametrize("category", ATTACK_CATEGORIES)
def test_synthetic_generator_emits_canonical_records(category):
    _, flow = generate_attack_flow(category)
    valid, errors, vector = FeatureSchemaValidator().validate_schema(flow)

    assert valid
    assert errors == []
    assert len(vector) == 47
    assert set(FEATURE_COLS).issubset(flow)
    assert flow["_source_type"] == "SYNTHETIC_FLOW"
    assert flow["label_enc"] == 0
    assert flow["_src_ip"].startswith("198.51.100.")
    assert flow["_dst_ip"].startswith("203.0.113.")
    if category == "Fuzzer":
        assert flow["L4_DST_PORT"] in (80.0, 443.0, 8080.0)


def test_synthetic_endpoint_is_disabled_by_default(clients, monkeypatch):
    admin, _ = clients
    _login_admin(admin, "100.64.0.70")
    csrf = _csrf(admin, "100.64.0.70")
    monkeypatch.delenv("CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION", raising=False)
    response = _post(
        admin,
        "/api/testing/synthetic_flows",
        "100.64.0.70",
        csrf,
        json={"flows": []},
    )
    assert response.status_code == 404


def test_synthetic_endpoint_updates_only_synthetic_dashboard_state(
    clients, monkeypatch
):
    admin, _ = clients
    _login_admin(admin, "100.64.0.71")
    csrf = _csrf(admin, "100.64.0.71")
    monkeypatch.setenv("CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION", "1")

    class FakePipeline:
        def process_records(self, records, _resolver, _classifier):
            assert records[0]["_source_type"] == "SYNTHETIC_FLOW"
            assert records[0]["label_enc"] == 0
            event = {
                "source_type": "SYNTHETIC_FLOW",
                "level": "Level 1 — Normal",
                "risk_score": 0.1,
            }
            return [event], {"final_risk": 0.1}

    monkeypatch.setattr(app_module, "_synthetic_inference_pipeline", FakePipeline())
    monkeypatch.setitem(app_module.shared_state, "synthetic_evals", [])
    monkeypatch.setitem(
        app_module.shared_state["synthetic_status"], "processed_flows", 0
    )
    monkeypatch.setitem(app_module.shared_state["synthetic_status"], "last_processed_at", None)
    real_stats_before = dict(app_module.shared_state["stats"])
    source_metrics_before = dict(app_module.shared_state["source_metrics"])
    _, flow = generate_attack_flow("Benign")
    flow["_source_type"] = "CLIENT_VALUE"
    flow["label_enc"] = 1

    response = _post(
        admin,
        "/api/testing/synthetic_flows",
        "100.64.0.71",
        csrf,
        json={"flows": [flow]},
    )

    assert response.status_code == 200
    assert response.get_json()["source_type"] == "SYNTHETIC_FLOW"
    assert app_module.shared_state["synthetic_evals"][0]["source_type"] == "SYNTHETIC_FLOW"
    assert app_module.shared_state["synthetic_status"]["processed_flows"] == 1
    assert app_module.shared_state["stats"] == real_stats_before
    assert app_module.shared_state["source_metrics"] == source_metrics_before


@pytest.mark.skipif(
    not all(os.path.exists(os.path.join(app_module.MODELS_DIR, name)) for name in (
        "xgboost_model.json",
        "ae_model.pkl",
        "scaler.pkl",
        "fusion_model.pkl",
        "xgboost_ae_artifacts.json",
    )),
    reason="Active XGBoost/AE/Fusion artifacts are not available.",
)
def test_synthetic_endpoint_runs_real_models_and_keeps_real_metrics_unchanged(
    clients, monkeypatch
):
    admin, _ = clients
    _login_admin(admin, "100.64.0.72")
    csrf = _csrf(admin, "100.64.0.72")
    monkeypatch.setenv("CYBERGRAPH_ENABLE_SYNTHETIC_INJECTION", "1")
    monkeypatch.setattr(
        app_module,
        "_synthetic_inference_pipeline",
        SyntheticInferencePipeline(app_module.MODELS_DIR),
    )
    monkeypatch.setitem(app_module.shared_state, "synthetic_evals", [])
    monkeypatch.setitem(
        app_module.shared_state["synthetic_status"], "processed_flows", 0
    )
    real_stats_before = dict(app_module.shared_state["stats"])
    source_metrics_before = dict(app_module.shared_state["source_metrics"])
    _, flow = generate_attack_flow("Fuzzer")

    response = _post(
        admin,
        "/api/testing/synthetic_flows",
        "100.64.0.72",
        csrf,
        json={"flows": [flow]},
    )
    result = response.get_json()

    assert response.status_code == 200
    assert result["processed"] == 1
    assert result["source_type"] == "SYNTHETIC_FLOW"
    assert result["events"][0]["source_type"] == "SYNTHETIC_FLOW"
    assert set(result["model_results"]) == {
        "xgb_prob", "ae_score", "fusion_score", "gnn_risk", "final_risk"
    }
    assert app_module.shared_state["stats"] == real_stats_before
    assert (
        app_module.shared_state["source_metrics"].get("current_batch_flows", {})
        == source_metrics_before.get("current_batch_flows", {})
    )


@pytest.mark.skipif(
    not all(os.path.exists(os.path.join(app_module.MODELS_DIR, name)) for name in (
        "xgboost_model.json",
        "ae_model.pkl",
        "scaler.pkl",
        "fusion_model.pkl",
        "xgboost_ae_artifacts.json",
    )),
    reason="Active XGBoost/AE/Fusion artifacts are not available.",
)
def test_synthetic_flow_runs_real_inference_without_live_capture(caplog):
    import modules.live_traffic_engine as live_traffic_engine_module

    _, flow = generate_attack_flow("Fuzzer")
    diagnostics_before = list(live_traffic_engine_module._diag_flows)
    pipeline = SyntheticInferencePipeline(app_module.MODELS_DIR)
    assert pipeline.gnn_stream is not None
    with caplog.at_level("INFO", logger="modules.live_traffic_engine"):
        events, metrics = pipeline.process_records(
            [flow],
            lambda _ip: "EXTERNAL",
            lambda _flow: "Fuzzer",
        )

    assert len(events) == 1
    assert events[0]["source_type"] == "SYNTHETIC_FLOW"
    assert metrics is not None
    assert set(metrics) == {"xgb_prob", "ae_score", "fusion_score", "gnn_risk", "final_risk"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
    assert live_traffic_engine_module._diag_flows == diagnostics_before
    assert not any("[FLOW]" in record.message for record in caplog.records)
    assert not any("[XGBOOST]" in record.message for record in caplog.records)
