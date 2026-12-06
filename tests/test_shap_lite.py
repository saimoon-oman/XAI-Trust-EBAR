import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai.shap_lite import global_importance, local_shap_values, pairwise_topk_consistency, topk_overlap


def _linear_predict_fn(weights):
    def predict_fn(X):
        return X @ weights
    return predict_fn


def test_global_importance_ranks_influential_feature_highest():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    weights = np.array([5.0, 0.0, 0.0, 0.0])
    predict_fn = _linear_predict_fn(weights)
    importance = global_importance(predict_fn, X, n_repeats=5, seed=0)
    assert np.argmax(importance) == 0
    assert importance[0] > importance[1:].max() * 5


def test_global_importance_zero_for_unused_feature():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 3))
    weights = np.array([2.0, 0.0, 1.0])
    predict_fn = _linear_predict_fn(weights)
    importance = global_importance(predict_fn, X, n_repeats=8, seed=1)
    assert importance[1] < importance[0]
    assert importance[1] < importance[2]


def test_local_shap_values_satisfy_efficiency_property_for_linear_model():
    rng = np.random.default_rng(2)
    weights = np.array([1.0, -2.0, 3.0])
    predict_fn = _linear_predict_fn(weights)
    background = rng.normal(size=(50, 3))
    x = np.array([1.0, 1.0, 1.0])

    shap_vals = local_shap_values(predict_fn, x, background, n_samples=300, seed=2)
    bg_mean_pred = predict_fn(background).mean()
    total = shap_vals.sum()
    assert np.isclose(total, predict_fn(x[None, :])[0] - bg_mean_pred, atol=0.5)


def test_local_shap_values_sign_matches_linear_weight_direction():
    weights = np.array([1.0, -1.0])
    predict_fn = _linear_predict_fn(weights)
    background = np.zeros((20, 2))
    x = np.array([1.0, 1.0])
    shap_vals = local_shap_values(predict_fn, x, background, n_samples=200, seed=3)
    assert shap_vals[0] > 0
    assert shap_vals[1] < 0


def test_topk_overlap_identical_vectors_is_one():
    a = np.array([0.1, 0.9, 0.3, 0.05])
    assert topk_overlap(a, a, k=2) == 1.0


def test_topk_overlap_disjoint_top_features():
    a = np.array([1.0, 0.9, 0.0, 0.0])
    b = np.array([0.0, 0.0, 1.0, 0.9])
    assert topk_overlap(a, b, k=2) == 0.0


def test_pairwise_topk_consistency_single_client_is_one():
    assert pairwise_topk_consistency([np.array([1.0, 2.0, 3.0])], k=2) == 1.0


def test_pairwise_topk_consistency_averages_across_clients():
    a = np.array([1.0, 0.9, 0.0])
    b = np.array([1.0, 0.9, 0.0])
    c = np.array([0.0, 0.0, 1.0])
    result = pairwise_topk_consistency([a, b, c], k=1)
    # a-b overlap=1, a-c overlap=0, b-c overlap=0 -> mean = 1/3
    assert np.isclose(result, 1 / 3)
