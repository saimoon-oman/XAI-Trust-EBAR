"""From-scratch NumPy lightweight Tabular Transformer (guideline Section
3.2): a single-layer, single-head Feature-Tokenizer + self-attention
block over continuous telemetry features, kept edge-hardware-sized
(<50k parameters by default) and exposing the same FL weight interface
and predict_proba API as MLPTrust so it is a drop-in replacement in the
orchestrator / aggregators / SHAP-LIME pipeline.

A separate PyTorch nn.Module version of this architecture is built in
src/fl/flower_adapter.py for the real-Flower FL track (Section 5.3); this
file is the dependency-free scaffold used for the large parameter sweeps.

Architecture (FT-Transformer-style tokenization, single encoder layer to
keep from-scratch backprop tractable):
  1. Feature tokenizer: each of the D scalar input features gets its own
     learned (weight, bias) pair projecting it into a d_model-dim token;
     a learned [CLS] token is prepended.
  2. One single-head self-attention block with a residual connection
     (no layer norm — omitted to keep manual backprop simple; residuals
     + Adam + small init keep training stable at this scale).
  3. One position-wise feed-forward block with a residual connection.
  4. The CLS token's output feeds a linear head -> sigmoid.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def _relu(x):
    return np.maximum(0, x)


def _relu_grad(x):
    return (x > 0).astype(x.dtype)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class TabTransformer:
    def __init__(self, input_dim: int, d_model: int = 32, d_ff: int = 64, seed: int = 0, l2: float = 1e-4):
        self.input_dim = input_dim
        self.d_model = d_model
        self.d_ff = d_ff
        self.l2 = l2
        self._rng = np.random.default_rng(seed)
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._init_weights()
        self._adam_state = None

    def _init_weights(self):
        D, dm, df = self.input_dim, self.d_model, self.d_ff
        r = self._rng

        def he(fan_in, shape):
            return r.normal(0, np.sqrt(2.0 / fan_in), size=shape)

        self.W_tok = he(1, (D, dm))
        self.b_tok = np.zeros((D, dm))
        self.cls_token = he(dm, (dm,))
        self.WQ = he(dm, (dm, dm))
        self.WK = he(dm, (dm, dm))
        self.WV = he(dm, (dm, dm))
        self.WO = he(dm, (dm, dm))
        self.W1 = he(dm, (dm, df))
        self.b1 = np.zeros(df)
        self.W2 = he(df, (df, dm))
        self.b2 = np.zeros(dm)
        self.Wc = he(dm, (dm, 1))
        self.bc = np.zeros(1)

    def set_scaler(self, mean: np.ndarray, std: np.ndarray):
        self._mean = mean
        self._std = np.where(std < 1e-8, 1.0, std)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None:
            return X
        return (X - self._mean) / self._std

    # ---- FL weight interface --------------------------------------------------
    def get_weights(self) -> List[np.ndarray]:
        return [self.W_tok.copy(), self.b_tok.copy(), self.cls_token.copy(),
                self.WQ.copy(), self.WK.copy(), self.WV.copy(), self.WO.copy(),
                self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy(),
                self.Wc.copy(), self.bc.copy()]

    def set_weights(self, weights: List[np.ndarray]):
        (self.W_tok, self.b_tok, self.cls_token, self.WQ, self.WK, self.WV, self.WO,
         self.W1, self.b1, self.W2, self.b2, self.Wc, self.bc) = [w.copy() for w in weights]

    def num_parameters(self) -> int:
        return sum(w.size for w in self.get_weights())

    # ---- forward ----------------------------------------------------------
    def _forward(self, X: np.ndarray):
        B, D = X.shape
        dm = self.d_model
        token = X[:, :, None] * self.W_tok[None, :, :] + self.b_tok[None, :, :]  # (B,D,dm)
        cls = np.broadcast_to(self.cls_token, (B, 1, dm))
        seq = np.concatenate([cls, token], axis=1)  # (B, S, dm), S = D+1

        Q = seq @ self.WQ
        K = seq @ self.WK
        V = seq @ self.WV
        scores_raw = np.einsum("bsd,btd->bst", Q, K)
        scores = scores_raw / np.sqrt(dm)
        A = _softmax(scores, axis=-1)
        context = np.einsum("bst,btd->bsd", A, V)
        attn_out = context @ self.WO
        seq1 = seq + attn_out

        z1 = seq1 @ self.W1 + self.b1
        h = _relu(z1)
        ff_out = h @ self.W2 + self.b2
        seq2 = seq1 + ff_out

        cls_out = seq2[:, 0, :]
        logits = (cls_out @ self.Wc + self.bc).ravel()
        probs = _sigmoid(logits)

        cache = dict(X=X, seq=seq, Q=Q, K=K, V=V, A=A, context=context, seq1=seq1,
                     z1=z1, h=h, seq2=seq2, cls_out=cls_out, probs=probs)
        return probs, cache

    def predict_proba(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        # Chunked inference: full-batch _forward materializes (B,S,S)
        # attention arrays, which OOMs on 30k-row test sets (camera fix).
        X = self._scale(np.asarray(X, dtype=float))
        parts = []
        for start in range(0, len(X), batch_size):
            parts.append(self._forward(X[start:start + batch_size])[0])
        p1 = np.concatenate(parts)
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def trust_score(self, X: np.ndarray) -> np.ndarray:
        """On-chain trust score: 1 - P(label=1). High = trustworthy (R2-6)."""
        return 1.0 - self.predict_proba(X)[:, 1]

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        X = self._scale(np.asarray(X, dtype=float))
        probs = self._forward(X)[0]
        eps = 1e-9
        return float(-np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps)))

    # ---- backward -----------------------------------------------------------
    def _backward(self, y: np.ndarray, cache: dict):
        B = y.shape[0]
        dm = self.d_model
        S = cache["seq"].shape[1]

        dlogits = (cache["probs"] - y) / B  # (B,)
        dcls_out = dlogits[:, None] * self.Wc.T  # (B, dm)
        dWc = cache["cls_out"].T @ dlogits[:, None] + self.l2 * self.Wc
        dbc = np.array([dlogits.sum()])

        dseq2 = np.zeros_like(cache["seq2"])
        dseq2[:, 0, :] = dcls_out

        # feed-forward residual
        dseq1_a = dseq2
        dff_out = dseq2
        seq1_flat = cache["seq1"].reshape(-1, dm)
        h_flat = cache["h"].reshape(-1, self.d_ff)
        dff_out_flat = dff_out.reshape(-1, dm)
        dW2 = h_flat.T @ dff_out_flat + self.l2 * self.W2
        db2 = dff_out_flat.sum(axis=0)
        dh_flat = dff_out_flat @ self.W2.T
        dz1_flat = dh_flat * _relu_grad(cache["z1"].reshape(-1, self.d_ff))
        dW1 = seq1_flat.T @ dz1_flat + self.l2 * self.W1
        db1 = dz1_flat.sum(axis=0)
        dseq1_b = (dz1_flat @ self.W1.T).reshape(B, S, dm)
        dseq1 = dseq1_a + dseq1_b

        # attention residual
        dseq_a = dseq1
        dattn_out = dseq1
        context_flat = cache["context"].reshape(-1, dm)
        dattn_out_flat = dattn_out.reshape(-1, dm)
        dWO = context_flat.T @ dattn_out_flat + self.l2 * self.WO
        dcontext = (dattn_out_flat @ self.WO.T).reshape(B, S, dm)

        dA = np.einsum("bsd,btd->bst", dcontext, cache["V"])
        dV = np.einsum("bst,bsd->btd", cache["A"], dcontext)
        A = cache["A"]
        dscores = A * (dA - np.sum(A * dA, axis=-1, keepdims=True))
        dscores_raw = dscores / np.sqrt(dm)
        dQ = np.einsum("bst,btd->bsd", dscores_raw, cache["K"])
        dK = np.einsum("bst,bsd->btd", dscores_raw, cache["Q"])

        seq_flat = cache["seq"].reshape(-1, dm)
        dWQ = seq_flat.T @ dQ.reshape(-1, dm) + self.l2 * self.WQ
        dWK = seq_flat.T @ dK.reshape(-1, dm) + self.l2 * self.WK
        dWV = seq_flat.T @ dV.reshape(-1, dm) + self.l2 * self.WV

        dseq_from_qkv = (dQ.reshape(-1, dm) @ self.WQ.T
                          + dK.reshape(-1, dm) @ self.WK.T
                          + dV.reshape(-1, dm) @ self.WV.T).reshape(B, S, dm)
        dseq = dseq_a + dseq_from_qkv

        dcls_token = dseq[:, 0, :].sum(axis=0)
        dtoken = dseq[:, 1:, :]  # (B, D, dm)
        dW_tok = np.einsum("bd,bdm->dm", cache["X"], dtoken) + self.l2 * self.W_tok
        db_tok = dtoken.sum(axis=0)

        return dict(W_tok=dW_tok, b_tok=db_tok, cls_token=dcls_token,
                    WQ=dWQ, WK=dWK, WV=dWV, WO=dWO,
                    W1=dW1, b1=db1, W2=dW2, b2=db2, Wc=dWc, bc=dbc)

    def _init_adam(self):
        params = self._param_dict()
        self._adam_state = {k: {"m": np.zeros_like(v), "v": np.zeros_like(v)} for k, v in params.items()}
        self._adam_t = 0

    def _param_dict(self):
        return dict(W_tok=self.W_tok, b_tok=self.b_tok, cls_token=self.cls_token,
                    WQ=self.WQ, WK=self.WK, WV=self.WV, WO=self.WO,
                    W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, Wc=self.Wc, bc=self.bc)

    def _adam_step(self, grads: dict, lr: float, beta1=0.9, beta2=0.999, eps=1e-8):
        if self._adam_state is None:
            self._init_adam()
        self._adam_t += 1
        t = self._adam_t
        params = self._param_dict()
        for k in params:
            s = self._adam_state[k]
            s["m"] = beta1 * s["m"] + (1 - beta1) * grads[k]
            s["v"] = beta2 * s["v"] + (1 - beta2) * (grads[k] ** 2)
            m_hat = s["m"] / (1 - beta1 ** t)
            v_hat = s["v"] / (1 - beta2 ** t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        (self.W_tok, self.b_tok, self.cls_token, self.WQ, self.WK, self.WV, self.WO,
         self.W1, self.b1, self.W2, self.b2, self.Wc, self.bc) = (
            params["W_tok"], params["b_tok"], params["cls_token"], params["WQ"], params["WK"],
            params["WV"], params["WO"], params["W1"], params["b1"], params["W2"], params["b2"],
            params["Wc"], params["bc"])

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1, lr: float = 1e-3,
            batch_size: int = 32, rng: Optional[np.random.Generator] = None) -> float:
        rng = rng or self._rng
        X = self._scale(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        final_loss = 0.0
        for _ in range(epochs):
            order = rng.permutation(n)
            losses = []
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb = X[idx], y[idx]
                probs, cache = self._forward(xb)
                grads = self._backward(yb, cache)
                self._adam_step(grads, lr)
                eps = 1e-9
                losses.append(-np.mean(yb * np.log(probs + eps) + (1 - yb) * np.log(1 - probs + eps)))
            final_loss = float(np.mean(losses))
        return final_loss
