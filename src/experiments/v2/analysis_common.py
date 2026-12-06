"""Shared helpers for the P11 analysis scripts: read only results/v2/tables/*.csv, write summary_*.csv + figures.

Palette: the validated 8-slot categorical order (dataviz reference palette, light mode; adjacent CVD dE >= 11.8).
Each entity keeps its slot in every figure (colour follows the entity, never its rank). Four slots are below 3:1
contrast on white, so every figure also carries markers / direct labels / a legend, and the paper carries tables.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stats.bootstrap import ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TAB = ROOT / "results" / "v2" / "tables"
FIG = ROOT / "results" / "v2" / "figures"
plt.style.use(str(Path(__file__).with_name("style.mplstyle")))

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT2 = "#666666"
NEUTRAL = "#9c9c9c"
SEQ = "Blues"            # sequential: one hue, light -> dark

AGGS = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "bulyan", "cclip", "repgate"]
AGG_LABEL = {"fedavg": "FedAvg", "krum": "Krum", "multikrum": "Multi-Krum", "trimmed_mean": "Trimmed-mean",
             "median": "Median", "bulyan": "Bulyan", "cclip": "CClip", "repgate": "Rep-Gated"}
AGG_COLOR = dict(zip(AGGS, SLOTS))
AGG_MARK = dict(zip(AGGS, ["o", "v", "^", "s", "D", "P", "X", "*"]))
ROBUST = [a for a in AGGS if a != "fedavg"]

ATTACK_LABEL = {"none": "clean", "label_flip": "Label flip", "scale": "Scaling", "alie": "ALIE", "ipm_0.1": "IPM (0.1)",
                "ipm_10": "IPM (10)", "minmax": "Min-Max", "minsum": "Min-Sum"}
DS_LABEL = {"px4sih": "D2 PX4-SIH", "uav_attack": "D1 UAV-Attack", "synthetic": "D5 Synthetic",
            "uav_sead": "D8 UAV-SEAD", "rflymad": "D9 RflyMAD", "alfa": "D4 ALFA", "mendeley": "D3 Mendeley",
            "uav_nidd": "D10 UAV-NIDD", "px4sih>uav_attack": "D2 → D1", "uav_sead>uav_attack": "D8 → D1"}
ORD_LABEL = {"raft4": "Raft-4", "bft": "SmartBFT-4"}
ORD_COLOR = {"raft4": SLOTS[0], "bft": SLOTS[1]}


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / f"{name}.csv")


def fl_table(name: str) -> pd.DataFrame:
    """FL grid table with the pre-registered handling: diverged -> F1 0, AUROC 0.5; invalid (not run) dropped."""
    d = table(name)
    d = d[d.status != "invalid"].copy()
    div = d.status == "diverged"
    d.loc[div, "f1"] = 0.0
    d.loc[div, "auroc"] = 0.5
    d["diverged"] = div
    return d


def describe(d: pd.DataFrame, by: list[str], col: str = "f1") -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = ci(g[col].to_numpy())
        rows.append({**dict(zip(by, key)), "n": len(g), "mean": g[col].mean(), "sd": g[col].std(ddof=1),
                     "ci_lo": lo, "ci_hi": hi, **({"diverged": int(g["diverged"].sum())} if "diverged" in g else {})})
    return pd.DataFrame(rows)


def paired(d: pd.DataFrame, cond_a: dict, cond_b: dict, col: str = "f1") -> tuple[np.ndarray, np.ndarray]:
    """Seed-matched vectors for two conditions (each a column -> value filter)."""
    def pick(c):
        m = np.ones(len(d), bool)
        for k, v in c.items():
            m &= (d[k] == v).to_numpy() if v is not None else d[k].isna().to_numpy()
        return d[m].set_index("seed")[col]
    a, b = pick(cond_a), pick(cond_b)
    assert a.index.is_unique and b.index.is_unique, (cond_a, cond_b)
    seeds = sorted(set(a.index) & set(b.index))
    return a.loc[seeds].to_numpy(), b.loc[seeds].to_numpy()


def save(fig, name: str) -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {"Software": None})
        out.append(str(p.relative_to(ROOT)))
    plt.close(fig)
    return out


def write_summary(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TAB / f"summary_{name}.csv", index=False, float_format="%.6g")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def dump_json(obj, name: str) -> None:
    (TAB / f"summary_{name}.json").write_text(json.dumps(obj, indent=1, default=float) + "\n")
