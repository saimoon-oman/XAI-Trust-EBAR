"""EBAR builder (P04.4): explainer configs, model-registry entries, seed rule, decision records.

Field bindings (docs/threat_model.md; every hash is htag(tag, canonical object) = CAS address):
  hWin    = htag("win",   canon_array(window))
  modelId = hTheta = htag("theta", ScoringModel.theta_obj())
  hBg     = htag("bg",    canon_array(background))
  cfgId   = htag("cfg",   explainer config)            (config contains hBg, M, method, libHash, validity)
  hPhi    = htag("phi",   canon_array(phi))
  hCtx    = htag("ctx",   {modelId, cfgId, hWin, p_q})
  casPtr  = htag("manifest", {"record": record-without-casPtr, "objects": {...}})
  seed_t  = per the config's seedRule (bound in cfgId):
            v1 "sha256(seed|cfgId|uavId|ctr)[:8]"  int.from_bytes(sha256(b"seed|" + cfgId + b"|" + uavId + b"|" + str(ctr))[:8])
            v2 "sha256(seed|cfgId)[:8]"            int.from_bytes(sha256(b"seed|" + cfgId)[:8])
  v1 lets an operator grind the seed by committing filler records (X9); v2 gives one seed per approved config (X9b).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from xai.shap_lite import local_shap_values

from .canon import canon_array, dequantise, htag, quantise
from .cas import CAS
from .merkle import merkle_root
from .model_io import ScoringModel

SCHEMA = json.loads((Path(__file__).resolve().parent / "ebar_record.schema.json").read_text())
CORE_FIELDS = ("v", "uavId", "ctr", "tsClient", "p_q", "hWin", "modelId", "round", "aggId",
               "cfgId", "hBg", "hPhi", "hCtx")
METHOD = "shap_lite_permutation_det_v1"
SEED_RULE_V1 = "sha256(seed|cfgId|uavId|ctr)[:8]"
SEED_RULE_V2 = "sha256(seed|cfgId)[:8]"
SEED_RULES = (SEED_RULE_V1, SEED_RULE_V2)


def explainer_config(M: int, h_bg: str, lib_hash: str, valid_from_ms: int, valid_to_ms: int,
                     seed_rule: str = SEED_RULE_V1) -> dict:
    """Default v1 keeps the frozen E1/E2 code paths byte-identical; new deployments should pass SEED_RULE_V2."""
    if seed_rule not in SEED_RULES:
        raise ValueError(f"unknown seed rule {seed_rule!r}")
    return {"method": METHOD, "M": int(M), "quant": 6, "seedRule": seed_rule,
            "libHash": lib_hash, "hBg": h_bg, "validFrom": int(valid_from_ms), "validTo": int(valid_to_ms)}


def cfg_id(cfg: dict) -> str:
    return htag("cfg", cfg)


def model_registry_entry(theta_digest: str, rnd: int, agg_id: str, update_digests: list[str],
                         anomaly_scores: list[float], prev_model_id: str | None) -> dict:
    return {"modelId": theta_digest, "hTheta": theta_digest, "round": int(rnd), "aggId": agg_id,
            "updRoot": merkle_root(update_digests), "anomalyScores_q": [quantise(s) for s in anomaly_scores],
            "prevModelId": prev_model_id}


def derive_seed(cfg_id_hex: str, uav_id: str, ctr: int) -> int:
    msg = b"seed|" + cfg_id_hex.encode("ascii") + b"|" + uav_id.encode("utf-8") + b"|" + str(int(ctr)).encode("ascii")
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big")


def seed_for(cfg: dict, cfg_id_hex: str, uav_id: str, ctr: int) -> int:
    """The explainer seed of one decision under the config's own seed rule."""
    rule = cfg.get("seedRule")
    if rule == SEED_RULE_V1:
        return derive_seed(cfg_id_hex, uav_id, ctr)
    if rule == SEED_RULE_V2:
        return int.from_bytes(hashlib.sha256(b"seed|" + cfg_id_hex.encode("ascii")).digest()[:8], "big")
    raise ValueError(f"unknown seed rule {rule!r}")


def explain(model: ScoringModel, window: np.ndarray, background: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    if cfg["method"] != METHOD:
        raise ValueError(f"unknown explainer method {cfg['method']}")
    rng = np.random.Generator(np.random.PCG64(seed))
    return local_shap_values(model.predict_p, window, background, n_samples=cfg["M"], mode="deterministic", rng=rng)


def h_ctx(model_id: str, cfg_id_hex: str, h_win: str, p_q: int) -> str:
    return htag("ctx", {"modelId": model_id, "cfgId": cfg_id_hex, "hWin": h_win, "p_q": int(p_q)})


def validate_record(record: dict) -> None:
    import jsonschema
    jsonschema.validate(record, SCHEMA)


def build_record(cas: CAS, *, uav_id: str, ctr: int, ts_client_ms: int, window: np.ndarray, model: ScoringModel,
                 model_id: str, rnd: int, agg_id: str, cfg: dict, cfg_id: str, bg: np.ndarray) -> dict:
    # Canonicalise first, then compute: score and explain exactly the bytes that are committed, so a
    # replay from CAS sees bit-identical inputs (raw floats differ from their 1e-6 grid by <= 5e-7).
    window = dequantise(canon_array(window))
    bg = dequantise(canon_array(bg))
    p_q = quantise(model.predict_p(window[None, :])[0])
    phi = explain(model, window, bg, cfg, seed_for(cfg, cfg_id, uav_id, ctr))
    h_win = cas.put_tagged("win", canon_array(window))
    h_phi = cas.put_tagged("phi", canon_array(phi))
    core = {"v": 2, "uavId": uav_id, "ctr": int(ctr), "tsClient": int(ts_client_ms), "p_q": p_q, "hWin": h_win,
            "modelId": model_id, "round": int(rnd), "aggId": agg_id, "cfgId": cfg_id, "hBg": cfg["hBg"],
            "hPhi": h_phi, "hCtx": h_ctx(model_id, cfg_id, h_win, p_q)}
    manifest = {"record": core, "objects": {"win": h_win, "theta": model_id, "bg": cfg["hBg"], "phi": h_phi}}
    record = dict(core, casPtr=cas.put_tagged("manifest", manifest))
    validate_record(record)
    return record
