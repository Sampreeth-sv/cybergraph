from modules.realtime_alert_engine import RealtimeAlertEngine


def test_level_three_chain_uses_only_the_observed_flow_endpoints(monkeypatch):
    engine = RealtimeAlertEngine(enable_real_blocking=False)
    monkeypatch.setattr(
        engine,
        "_safe_xai_explain",
        lambda **_kwargs: {"status": "XAI_UNAVAILABLE"},
    )
    flow = {
        "src_ip": "198.51.100.10",
        "dst_ip": "203.0.113.20",
        "dst_port": 443,
        "protocol": 6,
        "timestamp": 1_700_000_000_000,
        "byte_count": 1200,
        "pkt_count": 4,
        "duration": 1.0,
        "xgb_prob": 0.9,
        "ae_score": 0.8,
        "fusion_score": 0.9,
        "raw_features": [],
    }

    result = engine.process_flow_eval(
        flow,
        risk_score=0.9,
        node_type_resolver=lambda _ip: "EXTERNAL",
    )

    assert result["level"] == "Level 3 — High Risk"
    assert result["bipartite_attack_chain"] == [
        "EXTERNAL:198.51.100.10",
        "SERVICE:443/6",
        "EXTERNAL:203.0.113.20",
    ]
    assert "SERVICE:80/6" not in result["bipartite_attack_chain"]
    assert "EXTERNAL:10.40.85.10" not in result["bipartite_attack_chain"]
