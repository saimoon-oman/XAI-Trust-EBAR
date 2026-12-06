"""Registered scoring model: canonical θ <-> numeric model (P04.4).

The model that scores a decision is always rebuilt from its canonical, quantised θ (the object whose
tagged hash is the modelId), so the registered model and the executed model are the same bytes.
Input handling is explicit and part of θ: z = (x - mean) / std, std < 1e-8 -> 1, NaN -> 0 after
standardisation (i.e. a missing feature sits at its training mean). Forward: ReLU hidden layers, sigmoid
output, logits clipped to [-30, 30] (as MLPTrust). Everything in float64.
"""
from __future__ import annotations

import numpy as np

from .canon import canon_array, dequantise


class ScoringModel:
    ARCH = "mlp_relu_sigmoid_v1"

    def __init__(self, Ws, bs, mean, std):
        self.Ws = [np.asarray(w, dtype=np.float64) for w in Ws]
        self.bs = [np.asarray(b, dtype=np.float64) for b in bs]
        self.mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)
        self.std = np.where(std < 1e-8, 1.0, std)

    @classmethod
    def from_mlp(cls, mlp, mean, std) -> "ScoringModel":
        """Quantise an MLPTrust (+ scaler) through θ, so the result equals what the registry stores."""
        raw = cls(mlp.W, mlp.b, mean, std)
        return cls.from_theta(raw.theta_obj())

    def theta_obj(self) -> dict:
        return {"arch": self.ARCH,
                "dims": [int(self.Ws[0].shape[0])] + [int(w.shape[1]) for w in self.Ws],
                "W": [canon_array(w) for w in self.Ws], "b": [canon_array(b) for b in self.bs],
                "mean": canon_array(self.mean), "std": canon_array(self.std),
                "impute": "nan_to_zero_after_standardisation"}

    @classmethod
    def from_theta(cls, obj: dict) -> "ScoringModel":
        if obj.get("arch") != cls.ARCH or obj.get("impute") != "nan_to_zero_after_standardisation":
            raise ValueError("unsupported model object")
        return cls([dequantise(w) for w in obj["W"]], [dequantise(b) for b in obj["b"]],
                   dequantise(obj["mean"]), dequantise(obj["std"]))

    def predict_p(self, X) -> np.ndarray:
        """Attack-risk score p in [0, 1] for each row of X (trust s = 1 - p)."""
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        Z = np.where(np.isnan(Z), 0.0, Z)
        a = Z
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            a = np.maximum(0.0, a @ W + b)
        z = (a @ self.Ws[-1] + self.bs[-1]).ravel()
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ---------------------------------------------------------------- X17: gradient-boosted trees
def f64_to_hex(values) -> list[str]:
    """Exact float64 bit patterns, big-endian, 16 lowercase hex characters each (canonical, no rounding)."""
    return [np.asarray([v], dtype=">f8").tobytes().hex() for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def f64_from_hex(values) -> np.ndarray:
    return np.frombuffer(b"".join(bytes.fromhex(s) for s in values), dtype=">f8").astype(np.float64)


class TreeScoringModel:
    """Binary gradient-boosted trees (scikit-learn HistGradientBoostingClassifier, numerical splits only).

    p = sigmoid(baseline + sum over trees, in order, of the leaf value reached). At a split: NaN goes to the side
    stored in missing_left, otherwise x <= threshold goes left. Thresholds, leaf values and the baseline are stored
    as exact float64 bit patterns, so the registered object makes exactly the fitted model's decisions.
    """
    ARCH = "gbt_binary_v1"
    FIELDS = ("feature", "thr", "missing_left", "left", "right", "leaf", "value")

    def __init__(self, n_features: int, baseline: float, trees: list[dict]):
        self.n_features = int(n_features)
        self.baseline = float(baseline)
        self.trees = []
        for t in trees:
            n = len(t["feature"])
            if any(len(t[k]) != n for k in self.FIELDS) or n == 0:
                raise ValueError("malformed tree: arrays of unequal length")
            tt = {"feature": np.asarray(t["feature"], dtype=np.int64), "thr": np.asarray(t["thr"], dtype=np.float64),
                  "missing_left": np.asarray(t["missing_left"], dtype=bool), "left": np.asarray(t["left"], dtype=np.int64),
                  "right": np.asarray(t["right"], dtype=np.int64), "leaf": np.asarray(t["leaf"], dtype=bool),
                  "value": np.asarray(t["value"], dtype=np.float64)}
            inner = ~tt["leaf"]
            if (np.any((tt["feature"][inner] < 0) | (tt["feature"][inner] >= self.n_features))
                    or np.any((tt["left"][inner] <= 0) | (tt["left"][inner] >= n))
                    or np.any((tt["right"][inner] <= 0) | (tt["right"][inner] >= n))):
                raise ValueError("malformed tree: index out of range")
            self.trees.append(tt)

    @classmethod
    def from_sklearn(cls, m) -> "TreeScoringModel":
        if getattr(m, "n_trees_per_iteration_", 1) != 1:
            raise ValueError("binary classifiers only")
        trees = []
        for (pred,) in m._predictors:
            nd = pred.nodes
            if np.any(nd["is_categorical"]):
                raise ValueError("categorical splits are not supported")
            trees.append({"feature": nd["feature_idx"].astype(int).tolist(), "thr": nd["num_threshold"].astype(np.float64),
                          "missing_left": nd["missing_go_to_left"].astype(bool).tolist(),
                          "left": nd["left"].astype(int).tolist(), "right": nd["right"].astype(int).tolist(),
                          "leaf": nd["is_leaf"].astype(bool).tolist(), "value": nd["value"].astype(np.float64)})
        raw = cls(m.n_features_in_, float(np.asarray(m._baseline_prediction).ravel()[0]), trees)
        return cls.from_theta(raw.theta_obj())

    def theta_obj(self) -> dict:
        return {"arch": self.ARCH, "n_features": self.n_features, "baseline": f64_to_hex([self.baseline])[0],
                "impute": "nan_follows_missing_left",
                "trees": [{"feature": t["feature"].tolist(), "thr": f64_to_hex(t["thr"]),
                           "missing_left": [int(v) for v in t["missing_left"]], "left": t["left"].tolist(),
                           "right": t["right"].tolist(), "leaf": [int(v) for v in t["leaf"]],
                           "value": f64_to_hex(t["value"])} for t in self.trees]}

    @classmethod
    def from_theta(cls, obj: dict) -> "TreeScoringModel":
        if obj.get("arch") != cls.ARCH or obj.get("impute") != "nan_follows_missing_left":
            raise ValueError("unsupported model object")
        try:
            trees = [{"feature": t["feature"], "thr": f64_from_hex(t["thr"]), "missing_left": t["missing_left"],
                      "left": t["left"], "right": t["right"], "leaf": t["leaf"], "value": f64_from_hex(t["value"])}
                     for t in obj["trees"]]
            base = float(f64_from_hex([obj["baseline"]])[0])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed tree model: {e}") from e
        return cls(obj["n_features"], base, trees)

    def predict_p(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("feature count does not match the model")
        rows = np.arange(len(X))
        raw = np.full(len(X), self.baseline)
        for t in self.trees:                                   # fixed order: tree 0, 1, 2, ...
            idx = np.zeros(len(X), dtype=np.int64)
            active = ~t["leaf"][idx]
            while active.any():
                r, n = rows[active], idx[active]
                x = X[r, t["feature"][n]]
                go_left = np.where(np.isnan(x), t["missing_left"][n], x <= t["thr"][n])
                idx[active] = np.where(go_left, t["left"][n], t["right"][n])
                active = ~t["leaf"][idx]
            raw = raw + t["value"][idx]
        return 1.0 / (1.0 + np.exp(-raw))


def model_from_theta(obj: dict):
    """The registered model object -> executable model, by its "arch" field."""
    arch = obj.get("arch") if isinstance(obj, dict) else None
    if arch == ScoringModel.ARCH:
        return ScoringModel.from_theta(obj)
    if arch == TreeScoringModel.ARCH:
        return TreeScoringModel.from_theta(obj)
    raise ValueError(f"unsupported model arch {arch!r}")
