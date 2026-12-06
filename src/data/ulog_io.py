"""Readers that turn PX4 logs into ``{topic: DataFrame}`` (P02.2).

Three on-disk layouts occur in our datasets:
  * raw ULog (``*.ulg``)                         -> load_ulog
  * pyulog ``ulog2csv`` exports, one CSV per topic (``<log>_<topic>_<multi>.csv``) -> load_ulog2csv
  * one merged CSV with ``topic.field`` columns (UAV-SEAD)                         -> load_merged_csv
Only multi-instance 0 of each topic is kept. Timestamps are PX4 boot-time microseconds.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import TOPIC_ALIASES

# Topics the schema can use; loading only these keeps memory low on 8 GB WSL.
NEEDED_TOPICS: tuple[str, ...] = tuple(sorted({t for alts in TOPIC_ALIASES.values() for t in alts}))


def ulog_version(path: str | Path) -> str | None:
    """PX4 software release as 'vMAJ.MIN.PATCH' from the ULog info header, if present."""
    from pyulog import ULog
    u = ULog(str(path), [])
    raw = u.msg_info_dict.get("ver_sw_release")
    if raw is None:
        return None
    raw = int(raw)
    return f"v{(raw >> 24) & 0xFF}.{(raw >> 16) & 0xFF}.{(raw >> 8) & 0xFF}"


def load_ulog(path: str | Path, topics: tuple[str, ...] = NEEDED_TOPICS) -> dict[str, pd.DataFrame]:
    from pyulog import ULog
    u = ULog(str(path), list(topics))
    out: dict[str, pd.DataFrame] = {}
    for d in u.data_list:
        if d.multi_id != 0:
            continue
        out[d.name] = pd.DataFrame({k: np.asarray(v) for k, v in d.data.items()})
    return out


_CSV_RE = re.compile(r"^(?P<prefix>.+?)_(?P<topic>[a-z0-9_]+?)_(?P<multi>\d+)\.csv$")


def load_ulog2csv(folder: str | Path, prefix: str, topics: tuple[str, ...] = NEEDED_TOPICS) -> dict[str, pd.DataFrame]:
    """Read ``<prefix>_<topic>_0.csv`` files written by pyulog's ulog2csv."""
    folder = Path(folder)
    out: dict[str, pd.DataFrame] = {}
    for t in topics:
        p = folder / f"{prefix}_{t}_0.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "timestamp" in df.columns and len(df):
                out[t] = df
    return out


def ulog2csv_prefixes(folder: str | Path) -> list[str]:
    """Distinct log prefixes in a ulog2csv export folder (one per flight)."""
    seen = set()
    for p in Path(folder).glob("*.csv"):
        for t in sorted(NEEDED_TOPICS + ("vehicle_attitude", "sensor_accel", "actuator_outputs"), key=len, reverse=True):
            suffix = f"_{t}_0.csv"
            if p.name.endswith(suffix):
                seen.add(p.name[: -len(suffix)])
                break
    return sorted(seen)


def load_merged_csv(path: str | Path, topics: tuple[str, ...] = NEEDED_TOPICS) -> dict[str, pd.DataFrame]:
    """Split a merged CSV with ``timestamp`` + ``topic.field`` columns into per-topic frames.

    A topic's rows are those where at least one of its fields is non-NaN, so a topic logged
    at a lower rate is not padded with repeated values.
    """
    head = pd.read_csv(path, nrows=0).columns
    keep = ["timestamp"] + [c for c in head if c.split(".", 1)[0] in topics]
    df = pd.read_csv(path, usecols=keep)
    out: dict[str, pd.DataFrame] = {}
    by_topic: dict[str, list[str]] = {}
    for c in keep[1:]:
        by_topic.setdefault(c.split(".", 1)[0], []).append(c)
    for t, cols in by_topic.items():
        sub = df[["timestamp"] + cols]
        sub = sub[sub[cols].notna().any(axis=1)]
        if len(sub):
            out[t] = sub.rename(columns={c: c.split(".", 1)[1] for c in cols}).reset_index(drop=True)
    return out
