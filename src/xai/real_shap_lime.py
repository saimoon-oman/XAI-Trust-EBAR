"""Real SHAP + LIME wrapper and fidelity check against the custom
permutation-SHAP-style module (guideline Section 4).

- SHAP (`shap.PermutationExplainer`) gives fleet-wide GLOBAL feature
  importance.
- LIME (`lime.lime_tabular.LimeTabularExplainer`) gives per-incident
  LOCAL explanations ("why this flight was flagged").
- `fidelity_check` compares shap_lite's cheap custom attributions against
  real SHAP's on the same inputs via Spearman rank correlation — this is
  the validation that justifies using the fast custom module after every
  FL round instead of expensive real SHAP/LIME.
"""
from __future__ import annotations

from typing import Callable, List

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr


def real_shap_global_importance(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                                 background_size: int = 50, seed: int = 0) -> np.ndarray:
    """Fleet-wide global importance via shap.PermutationExplainer, scored as
    mean |SHAP value| per feature (standard global-importance aggregation)."""
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X), size=min(background_size, len(X)), replace=False)
    background = X[bg_idx]
    explainer = shap.PermutationExplainer(predict_fn, background, seed=seed)
    eval_idx = rng.choice(len(X), size=min(200, len(X)), replace=False)
    shap_values = explainer(X[eval_idx])
    return np.abs(shap_values.values).mean(axis=0)


def real_lime_local_explanation(predict_proba_fn: Callable[[np.ndarray], np.ndarray], X_train: np.ndarray,
                                 x_instance: np.ndarray, feature_names: List[str], num_features: int = 10,
                                 seed: int = 0):
    """Per-incident local explanation ("why this flight was flagged")."""
    explainer = LimeTabularExplainer(X_train, feature_names=feature_names, class_names=["benign", "flagged"],
                                      discretize_continuous=True, random_state=seed)
    return explainer.explain_instance(x_instance, predict_proba_fn, num_features=num_features)


def fidelity_check(custom_importance: np.ndarray, real_shap_importance: np.ndarray) -> dict:
    """Spearman rank correlation between the custom module's global
    importances and real SHAP's — the validation figure showing the
    lightweight module is a faithful, cheap stand-in."""
    rho, p_value = spearmanr(custom_importance, real_shap_importance)
    return {"spearman_rho": float(rho), "p_value": float(p_value)}
