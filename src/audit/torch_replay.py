"""X10 (exploratory): the registered scoring model re-implemented in PyTorch, to test replay on other hardware.

The NumPy ScoringModel (model_io) is the reference that RAP uses. This class runs the same forward pass
(standardise, NaN -> 0, ReLU layers, clipped logit, sigmoid) in PyTorch on a chosen device and dtype, so an operator or
auditor with a GPU can be simulated. Sampling inside the explainer stays on the host (NumPy Generator), only the model
evaluations move to the device. Inputs and outputs are NumPy float64.
"""
from __future__ import annotations

import numpy as np

from . import ebar
from .canon import canon_array, dequantise, quantise
from .model_io import ScoringModel


class TorchScoringModel:
    def __init__(self, Ws, bs, mean, std, device: str = "cpu", dtype: str = "float64"):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        self.dt = {"float64": torch.float64, "float32": torch.float32}[dtype]
        t = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=self.dt, device=self.dev)  # noqa: E731
        self.Ws, self.bs = [t(w) for w in Ws], [t(b) for b in bs]
        std = np.where(np.asarray(std, np.float64) < 1e-8, 1.0, np.asarray(std, np.float64))
        self.mean, self.std = t(mean), t(std)

    @classmethod
    def from_theta(cls, obj: dict, device: str = "cpu", dtype: str = "float64") -> "TorchScoringModel":
        if obj.get("arch") != ScoringModel.ARCH or obj.get("impute") != "nan_to_zero_after_standardisation":
            raise ValueError("unsupported model object")
        return cls([dequantise(w) for w in obj["W"]], [dequantise(b) for b in obj["b"]],
                   dequantise(obj["mean"]), dequantise(obj["std"]), device=device, dtype=dtype)

    def predict_p(self, X) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            Z = (torch.as_tensor(np.asarray(X, np.float64), dtype=self.dt, device=self.dev) - self.mean) / self.std
            Z = torch.nan_to_num(Z, nan=0.0)
            a = Z
            for W, b in zip(self.Ws[:-1], self.bs[:-1]):
                a = torch.clamp(a @ W + b, min=0.0)
            z = (a @ self.Ws[-1] + self.bs[-1]).reshape(-1)
            p = torch.sigmoid(torch.clamp(z, -30.0, 30.0))
        return p.to("cpu", torch.float64).numpy()


def compare_record(tm: TorchScoringModel, ref: ScoringModel, window, bg, cfg, seed: int, p_q: int, phi_obj: dict) -> dict:
    """Recompute p_q and phi with ``tm``; compare with the recorded values (RAP's equality test) and with the NumPy
    reference before quantisation (maximum absolute deviation)."""
    p_t, p_r = tm.predict_p(window[None, :])[0], ref.predict_p(window[None, :])[0]
    phi_t = ebar.explain(tm, window, bg, cfg, seed)
    phi_r = ebar.explain(ref, window, bg, cfg, seed)
    return {"p_match": quantise(p_t) == p_q, "phi_match": canon_array(phi_t) == phi_obj,
            "p_dev": float(abs(p_t - p_r)), "phi_dev": float(np.max(np.abs(phi_t - phi_r)))}
