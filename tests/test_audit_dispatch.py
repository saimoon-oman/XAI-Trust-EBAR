"""Dispatch manifest (P5 omission evidence, added 2026-12-04 for the BCRA revision). Written before the code
(CLAUDE.md rule 9). A dispatch commits, before the flight, the mission window [startMs, endMs] and the planned number of
decisions of one UAV. The audit check counts the UAV's committed records whose tsClient lies in the window; a shortfall
is omission evidence even when the LAST records of a mission are dropped (a counter gap cannot show that)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit.rap import check_mission  # noqa: E402
from chain.mock_ledger_v2 import DECISION_INTERVAL_MS, LedgerReject, MockLedgerV2  # noqa: E402

T0 = 1_780_000_000_000
END = {"Org1MSP", "Org3MSP"}


def _d(**kw):
    d = {"missionId": "m-001", "uavId": "uav-7", "startMs": T0 + 60_000, "endMs": T0 + 60_000 + 10 * DECISION_INTERVAL_MS,
         "count": 10}
    d.update(kw)
    return d


def test_interval_constant_matches_paper():
    assert DECISION_INTERVAL_MS == 20_000


def test_dispatch_ok_and_stored():
    led = MockLedgerV2()
    led.commit_dispatch(_d(), tx_ts_ms=T0, endorsers=END)
    assert led.dispatch("m-001")["count"] == 10
    assert led.dispatch("m-001")["txTs"] == T0


@pytest.mark.parametrize("creator", ["Org2MSP", "Org3MSP"])
def test_dispatch_only_operator(creator):
    with pytest.raises(LedgerReject) as e:
        MockLedgerV2().commit_dispatch(_d(), tx_ts_ms=T0, endorsers=END, creator_msp=creator)
    assert e.value.code == "MSP"


def test_dispatch_needs_two_orgs():
    with pytest.raises(LedgerReject) as e:
        MockLedgerV2().commit_dispatch(_d(), tx_ts_ms=T0, endorsers={"Org1MSP"})
    assert e.value.code == "ENDORSEMENT"


@pytest.mark.parametrize("bad", [dict(count=0), dict(endMs=T0 + 60_000), dict(missionId=""), dict(missionId="a b"),
                                 dict(uavId="x" * 80), dict(count=1.5), dict(extra=1)])
def test_dispatch_schema(bad):
    with pytest.raises(LedgerReject) as e:
        MockLedgerV2().commit_dispatch(_d(**bad), tx_ts_ms=T0, endorsers=END)
    assert e.value.code == "SCHEMA"


def test_dispatch_must_precede_mission():
    """startMs may be at most DELTA (30 s) before the commit time: a dispatch cannot be written after the fact."""
    with pytest.raises(LedgerReject) as e:
        MockLedgerV2().commit_dispatch(_d(startMs=T0 - 30_001, endMs=T0 - 30_001 + 10 * DECISION_INTERVAL_MS), tx_ts_ms=T0,
                                       endorsers=END)
    assert e.value.code == "LATE_DISPATCH"
    MockLedgerV2().commit_dispatch(_d(startMs=T0 - 30_000, endMs=T0 - 30_000 + 10 * DECISION_INTERVAL_MS), tx_ts_ms=T0,
                                   endorsers=END)  # at the tolerance: OK


def test_dispatch_count_covers_planned_duration():
    """count >= floor((endMs - startMs) / 20 s): the operator cannot under-declare a planned flight."""
    with pytest.raises(LedgerReject) as e:
        MockLedgerV2().commit_dispatch(_d(count=9), tx_ts_ms=T0, endorsers=END)
    assert e.value.code == "COUNT_TOO_LOW"
    MockLedgerV2().commit_dispatch(_d(count=11), tx_ts_ms=T0, endorsers=END)  # over-declaring is allowed


def test_dispatch_duplicate_and_overlap():
    led = MockLedgerV2()
    led.commit_dispatch(_d(), tx_ts_ms=T0, endorsers=END)
    with pytest.raises(LedgerReject) as e:
        led.commit_dispatch(_d(), tx_ts_ms=T0, endorsers=END)
    assert e.value.code == "DUPLICATE"
    end1 = _d()["endMs"]
    with pytest.raises(LedgerReject) as e:  # same UAV, window starts before the previous one ends
        led.commit_dispatch(_d(missionId="m-002", startMs=end1 - 1, endMs=end1 + 10 * DECISION_INTERVAL_MS), tx_ts_ms=T0,
                            endorsers=END)
    assert e.value.code == "OVERLAP"
    led.commit_dispatch(_d(missionId="m-002", startMs=end1, endMs=end1 + 10 * DECISION_INTERVAL_MS), tx_ts_ms=T0,
                        endorsers=END)  # back-to-back is fine
    led.commit_dispatch(_d(missionId="m-003", uavId="uav-8"), tx_ts_ms=T0, endorsers=END)  # other UAV: no overlap


def _recs(ts_list, uav="uav-7"):
    return [{"uavId": uav, "ctr": i + 1, "tsClient": t} for i, t in enumerate(ts_list)]


def test_check_mission_complete_and_tail_omission():
    d = _d()
    full = _recs([d["startMs"] + k * DECISION_INTERVAL_MS for k in range(10)])
    assert check_mission(d, full) == {"expected": 10, "present": 10, "shortfall": 0}
    # the operator drops the last three records: no counter gap, but a shortfall
    r = check_mission(d, full[:7])
    assert r["shortfall"] == 3 and r["present"] == 7


def test_check_mission_ignores_other_uavs_and_out_of_window_records():
    d = _d()
    recs = _recs([d["startMs"] + k * DECISION_INTERVAL_MS for k in range(8)])
    recs += _recs([d["startMs"] + 1000], uav="uav-8")          # another UAV
    recs += _recs([d["endMs"] + 1, d["startMs"] - 1])          # outside the window
    assert check_mission(d, recs)["present"] == 8


def test_mock_ledger_check_mission_uses_committed_records(tmp_path):
    """End to end through the mock ledger: commit a dispatch, then records via the audit-side helper."""
    led = MockLedgerV2()
    led.commit_dispatch(_d(), tx_ts_ms=T0, endorsers=END)
    assert led.check_mission("m-001") == {"expected": 10, "present": 0, "shortfall": 10}
    with pytest.raises(LedgerReject) as e:
        led.check_mission("nope")
    assert e.value.code == "NOT_FOUND"
