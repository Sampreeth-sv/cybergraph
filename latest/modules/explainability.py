"""
explainability.py
=================
EXPLAINABLE AI ENGINE (SHAP TREEEXPLAINER INTEGRATION)

Provides exact SHAP feature attributions for XGBoost model predictions.
Computes feature-level shapley values:
  - Exact feature attributions for top suspicious signals
  - Direct integration into CYBERGRAPH COMMAND CENTER threat feed
"""

import logging

import shap
import numpy as np

logger = logging.getLogger(__name__)


class ExplainabilityEngine:
    """SHAP TreeExplainer Engine for Model Explainability."""

    def __init__(self):
        self.shap_explainer = None

    def load(self, xgb_model):
        """Loads SHAP TreeExplainer for the trained XGBoost classifier."""
        try:
            self.shap_explainer = shap.TreeExplainer(xgb_model)
        except Exception:
            logger.exception("Could not initialize the XGBoost SHAP explainer.")
            self.shap_explainer = None

    def explain_flow_shap(self, xgb_model, feature_names, sample_1d):
        """Computes top 5 SHAP feature contributions for a single flow sample."""
        if self.shap_explainer is None:
            self.load(xgb_model)

        if self.shap_explainer is None:
            return []

        try:
            sample_2d = np.array([sample_1d], dtype=np.float32)
            shap_result = self.shap_explainer.shap_values(sample_2d)
            if isinstance(shap_result, list):
                shap_result = shap_result[1] if len(shap_result) > 1 else shap_result[0]
            shap_vals = np.asarray(shap_result)

            if shap_vals.ndim == 3:
                shap_vals = shap_vals[0, :, 1 if shap_vals.shape[2] > 1 else 0]
            elif shap_vals.ndim == 2:
                shap_vals = shap_vals[0]
            elif shap_vals.ndim != 1:
                raise ValueError(
                    "SHAP returned an unsupported attribution shape: "
                    f"{shap_vals.shape!r}"
                )

            if len(shap_vals) != len(feature_names):
                raise ValueError(
                    "SHAP attribution count does not match the feature schema."
                )

            top_idx = np.argsort(np.abs(shap_vals))[-5:][::-1]
            results = []
            for i in top_idx:
                fname = feature_names[i] if i < len(feature_names) else f"feature_{i}"
                val = float(shap_vals[i])
                results.append((fname, val))

            return results
        except Exception:
            logger.exception("Could not calculate SHAP values for this flow.")
            return []