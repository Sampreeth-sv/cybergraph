import os

import numpy as np
import pytest

from modules.explainability import ExplainabilityEngine
from modules.explainable_graph_ai import ExplainableGraphAI
from modules.live_traffic_engine import XGB_PATH
from train_xgboost_ae import FEATURE_COLS


class _ShapValues:
    def shap_values(self, _sample):
        negative_class = np.zeros((1, len(FEATURE_COLS)))
        positive_class = np.zeros((1, len(FEATURE_COLS)))
        positive_class[0, 7] = 0.42
        return [negative_class, positive_class]


def test_shap_attributions_follow_canonical_feature_order():
    engine = ExplainabilityEngine()
    engine.shap_explainer = _ShapValues()

    attributions = engine.explain_flow_shap(
        xgb_model=None,
        feature_names=FEATURE_COLS,
        sample_1d=np.zeros(len(FEATURE_COLS)),
    )

    assert attributions[0] == (FEATURE_COLS[7], 0.42)
    assert len(attributions) == 5


@pytest.mark.skipif(not os.path.exists(XGB_PATH), reason="Active XGBoost model is unavailable.")
def test_active_xgboost_artifact_produces_real_shap_values():
    import xgboost as xgb

    model = xgb.XGBClassifier()
    model.load_model(XGB_PATH)

    attributions = ExplainabilityEngine().explain_flow_shap(
        model,
        FEATURE_COLS,
        np.zeros(len(FEATURE_COLS), dtype=np.float32),
    )

    assert len(attributions) == 5
    assert all(feature in FEATURE_COLS for feature, _value in attributions)


def test_explanation_does_not_claim_shap_when_no_values_are_available(monkeypatch):
    engine = ExplainableGraphAI()
    monkeypatch.setattr(engine.shap_engine, "explain_flow_shap", lambda *_args: [])

    report = engine.explain_flow_edge(
        edge_attr=[0, 443, 6, 2048, 12, 3.0, 0.9, 0.6, 0.8],
        risk_score=0.92,
        source_host="EXTERNAL:198.51.100.10",
        target_service="SERVICE:443/6",
        raw_feat_1d=np.zeros(len(FEATURE_COLS)),
        xgb_model=object(),
        feature_cols=FEATURE_COLS,
    )

    assert report["shap_available"] is False
    assert report["shap_status"] == "unavailable"
    assert not any("SHAP Confirmed" in reason for reason in report["why_this_attack_reasons"])
