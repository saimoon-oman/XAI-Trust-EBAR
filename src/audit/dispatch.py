"""Dispatch manifest (P5 omission evidence). Shared rules for the mock ledger, the audit side and (mirrored) the chaincode.

A dispatch is committed by the operator before a flight: {missionId, uavId, startMs, endMs, count}. Rules (in order):
schema (SCHEMA), duplicate missionId (DUPLICATE), startMs >= txTs - DELTA (LATE_DISPATCH: no after-the-fact dispatch),
count >= floor((endMs - startMs) / DECISION_INTERVAL_MS) (COUNT_TOO_LOW: no under-declared flight), and no overlap with
an earlier dispatch window of the same UAV (OVERLAP). The audit check counts the UAV's committed records whose tsClient
lies in [startMs, endMs]; because the chaincode bounds |tsClient - txTs| <= 30 s, records cannot be backdated into a
window, so a shortfall is evidence of omission, including omission of the last records of a mission.
"""
from __future__ import annotations

import re

DECISION_INTERVAL_MS = 20_000
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FIELDS = ("missionId", "uavId", "startMs", "endMs", "count")


def validate_dispatch(d) -> str | None:
    """Return None if the dispatch is well-formed, else a short reason."""
    if not isinstance(d, dict) or set(d) != set(FIELDS):
        return "fields must be exactly " + ",".join(FIELDS)
    for k in ("missionId", "uavId"):
        if not isinstance(d[k], str) or not _ID.match(d[k]):
            return k
    for k in ("startMs", "endMs", "count"):
        if not isinstance(d[k], int) or isinstance(d[k], bool):
            return f"{k} must be an integer"
    if d["count"] < 1:
        return "count >= 1"
    if d["endMs"] <= d["startMs"]:
        return "endMs > startMs"
    return None


def min_count(d: dict) -> int:
    return (d["endMs"] - d["startMs"]) // DECISION_INTERVAL_MS


def check_mission(dispatch: dict, records) -> dict:
    """Count committed records of the dispatched UAV inside the mission window."""
    present = sum(1 for r in records if r["uavId"] == dispatch["uavId"]
                  and dispatch["startMs"] <= int(r["tsClient"]) <= dispatch["endMs"])
    return {"expected": dispatch["count"], "present": present, "shortfall": max(0, dispatch["count"] - present)}
