"""P11.4: write paper/journal/generated/numbers.tex, one \\newcommand per quoted number, from results/v2/tables only.

Macro names are camelCase with no digits (digits are spelled out). Formatting is fixed per kind:
f1 / auroc / r -> 3 decimals; pct -> 1 decimal; ms -> integer with thousands separator; s -> 1 decimal;
tps -> 1 decimal; int -> integer; p -> 2 significant digits (scientific below 0.001); kib -> 2 decimals.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "v2" / "tables"
OUT = ROOT / "paper" / "journal" / "generated" / "numbers.tex"
WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
         "8": "eight", "9": "nine"}


def macro(*parts) -> str:
    s = "".join(str(p)[:1].upper() + str(p)[1:] for p in parts)
    s = re.sub(r"\d", lambda m: WORDS[m.group()].capitalize(), s)
    s = re.sub(r"[^A-Za-z]", "", s)
    return s


def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        raise ValueError("refusing to export a missing number")
    if kind in ("f1", "auroc", "r"):
        return f"{v:.3f}"
    if kind == "pct":
        return f"{100 * v:.1f}"
    if kind == "ms":
        return f"{v:,.0f}".replace(",", "{,}")
    if kind in ("s", "tps"):
        return f"{v:.1f}"
    if kind == "kib":
        return f"{v:.2f}"
    if kind == "int":
        return f"{int(round(v)):,}".replace(",", "{,}")
    if kind == "p":
        return f"{v:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}" if v < 1e-3 else f"{v:.2g}"
    raise ValueError(kind)


class Numbers:
    def __init__(self):
        self.rows: dict[str, tuple[str, str]] = {}

    def add(self, name: str, v, kind: str, src: str):
        assert name not in self.rows, f"duplicate macro {name}"
        assert not re.search(r"\d", name)
        self.rows[name] = (fmt(v, kind), src)


def t(name):
    return pd.read_csv(TAB / f"{name}.csv")


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy() if not (isinstance(v, float) and np.isinf(v)) else np.isinf(df[k].to_numpy())
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def build() -> Numbers:
    N = Numbers()
    # ---- E1
    e1 = t("summary_e1")
    for ds, dsn in (("px4sih", "DTwo"), ("uav_attack", "DOne"), ("synthetic", "DFive")):
        for att in ("none", "S1", "S2", "S3", "S4"):
            a = "Honest" if att == "none" else att
            N.add(macro("Eone", dsn, "VOne", a), one(e1, dataset=ds, variant="v1", attack=att)["mean"], "pct", "summary_e1")
            for c in (1, 2, 4):
                N.add(macro("Eone", dsn, "Ebar", f"Cfg{c}", a), one(e1, dataset=ds, variant=f"EBAR, {c} cfg", attack=att)["mean"],
                      "pct", "summary_e1")
    fid = pd.read_csv(TAB / "e1_fidelity.csv")
    for ds, n in (("px4sih", "DTwo"), ("uav_attack", "DOne")):
        g = fid[fid.dataset == ds]
        N.add(macro("Eone", n, "FidelitySpearman"), g.spearman_mean.mean(), "f1", "e1_fidelity")
        N.add(macro("Eone", n, "FidelityTopFive"), g.top5_mean.mean(), "pct", "e1_fidelity")
    # ---- E2
    e2 = t("summary_e2")
    N.add("EtwoReplays", e2.n.sum(), "int", "summary_e2")
    N.add("EtwoBitExact", e2.bit_exact.sum(), "int", "summary_e2")
    N.add("EtwoDirections", len(e2), "int", "summary_e2")
    for b, r_ in (("local", "local"), ("local", "docker"), ("local", "kaggle"), ("kaggle", "kaggle"), ("kaggle", "local")):
        row = one(e2, build_env=b, replay_env=r_)
        N.add(macro("Etwo", b, "To", r_, "BitExact"), row.bit_exact, "int", "summary_e2")
        N.add(macro("Etwo", b, "To", r_, "MeanMs"), row.mean_ms, "ms", "summary_e2")
        N.add(macro("Etwo", b, "To", r_, "PNinetyFiveMs"), row.p95_ms, "ms", "summary_e2")
    N.add("EtwoRapMeanMsLocal", one(e2, build_env="local", replay_env="local").mean_ms, "ms", "summary_e2")
    # ---- E3
    e3 = t("summary_e3")
    dsn = {"px4sih": "DTwo", "synthetic": "DFive", "uav_sead": "DEight", "rflymad": "DNine", "alfa": "DFour",
           "mendeley": "DThree", "uav_nidd": "DTen"}
    for ds, n in dsn.items():
        for m, mn in (("mlp", "Mlp"), ("tabtransformer", "Tt")):
            for mode, mo in (("fl", "Fl"), ("central", "Central")):
                N.add(macro("Ethree", n, mn, mo), one(e3, dataset=ds, model=m, mode=mode)["mean"], "f1", "summary_e3")
        N.add(macro("Ethree", n, "Gbt"), one(e3, dataset=ds, model="gbt", mode="central")["mean"], "f1", "summary_e3")
        N.add(macro("Ethree", n, "MlpFlAuroc"), one(e3, dataset=ds, model="mlp", mode="fl")["auroc_mean"], "auroc", "summary_e3")
    for m, mn in (("mlp", "Mlp"), ("tabtransformer", "Tt")):   # D3 accuracy: compared with Ajakwe & Kim, who report accuracy
        for mode, mo in (("fl", "Fl"), ("central", "Central")):
            N.add(macro("Ethree", "DThree", mn, mo, "Accuracy"), one(e3, dataset="mendeley", model=m, mode=mode)["accuracy_mean"],
                  "pct", "summary_e3")
    for ds, n in (("px4sih>uav_attack", "DTwoToDOne"), ("uav_sead>uav_attack", "DEightToDOne")):
        r = one(e3, dataset=ds, model="mlp", mode="central")
        N.add(macro("Ethree", n, "Fone"), r["mean"], "f1", "summary_e3")
        N.add(macro("Ethree", n, "Auroc"), r["auroc_mean"], "auroc", "summary_e3")
    h1 = t("summary_tost_e3")
    N.add("HoneEquivalent", h1.equivalent.sum(), "int", "summary_tost_e3")
    N.add("HoneTests", len(h1), "int", "summary_tost_e3")
    N.add("HoneDTwoMlpDiff", one(h1, dataset="px4sih", model="mlp").mean_diff, "f1", "summary_tost_e3")
    # ---- E4
    e4 = t("summary_e4")
    for ag, an in (("fedavg", "FedAvg"), ("krum", "Krum"), ("multikrum", "MultiKrum"), ("trimmed_mean", "TrimmedMean"),
                   ("median", "Median"), ("bulyan", "Bulyan"), ("cclip", "Cclip"), ("repgate", "RepGated")):
        N.add(macro("Efour", an, "Clean"), one(e4, aggregator=ag, attack="none", f=0)["mean"], "f1", "summary_e4")
        for att, at in (("scale", "Scale"), ("alie", "Alie"), ("minmax", "MinMax"), ("minsum", "MinSum"),
                        ("label_flip", "LabelFlip"), ("ipm_0.1", "Ipm")):
            for f in (3, 4):
                if ag == "bulyan" and f == 4:
                    continue
                N.add(macro("Efour", an, at, f"F{f}"), one(e4, aggregator=ag, attack=att, f=f)["mean"], "f1", "summary_e4")
    te4 = t("summary_tests_e4")
    for fam in ("H2", "H3", "H5"):
        g = te4[te4.family == fam]
        N.add(macro(fam.replace("H", "H"), "Significant").replace("HTwo", "Htwo").replace("HThree", "Hthree").replace("HFive", "Hfive"),
              g.significant.sum(), "int", "summary_tests_e4")
        N.add(macro(fam, "Tests").replace("HTwo", "Htwo").replace("HThree", "Hthree").replace("HFive", "Hfive"), len(g), "int",
              "summary_tests_e4")
    h4 = t("summary_tost_e4").iloc[0]
    N.add("HfourDiff", h4.mean_diff, "f1", "summary_tost_e4")
    N.add("HfourP", h4.p, "p", "summary_tost_e4")
    # ---- E5
    te5 = t("summary_tests_e5")
    N.add("EfiveSignificant", te5.significant.sum(), "int", "summary_tests_e5")
    N.add("EfiveTests", len(te5), "int", "summary_tests_e5")
    e5 = t("summary_e5")
    for ag, an in (("fedavg", "FedAvg"), ("multikrum", "MultiKrum"), ("repgate", "RepGated"), ("trimmed_mean", "TrimmedMean")):
        N.add(macro("Efive", "DFive", an, "ScaleFFour"), one(e5, dataset="synthetic", aggregator=ag, attack="scale", f=4)["mean"],
              "f1", "summary_e5")
    for ds, dn in (("uav_sead", "DEight"), ("synthetic", "DFive")):
        for ag, an in (("fedavg", "FedAvg"), ("multikrum", "MultiKrum"), ("repgate", "RepGated"), ("trimmed_mean", "TrimmedMean")):
            N.add(macro("Efive", dn, an, "Clean"), one(e5, dataset=ds, aggregator=ag, attack="none", f=0)["mean"], "f1", "summary_e5")
    # ---- E6
    e6 = t("summary_e6")
    N.add("EsixKrumKFifteenMinMaxFFour", one(e6, aggregator="krum", K=15, f=4, attack="minmax")["mean"], "f1", "summary_e6")
    N.add("EsixMultiKrumKFifteenAlieFSix", one(e6, aggregator="multikrum", K=15, f=6, attack="alie")["mean"], "f1", "summary_e6")
    # ---- E7
    e7 = t("summary_e7")
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        for pol, pn in (("default", "OutOfTwo"), ("and3", "AndThree")):
            for mode, mn in (("record", "Record"), ("batch", "Batch")):
                g = e7[(e7.orderer == o) & (e7.policy == pol) & (e7["mode"] == mode)]
                N.add(macro("Eseven", on, pn, mn, "MaxTps"), g.achieved_tps.max(), "tps", "summary_e7")
            r = one(e7, orderer=o, policy=pol, mode="record", offered=50)
            for q in ("p50", "p95", "p99"):
                N.add(macro("Eseven", on, pn, "FiftyTps", q.upper().replace("P", "P")), r[q], "ms", "summary_e7")
        r = one(e7, orderer=o, policy="default", mode="record", offered=50)
        N.add(macro("Eseven", on, "RecordKib"), r.bytes_per_record / 1024, "kib", "summary_e7")
        rb = one(e7, orderer=o, policy="default", mode="batch", offered=50)
        N.add(macro("Eseven", on, "BatchBytes"), rb.bytes_per_record, "int", "summary_e7")
    # derived fleet-sizing model (Discussion): decision interval 20 s per UAV, 32 records per batched transaction,
    # 180 decisions per flight-hour; capacity = measured saturation throughput x records per tx x interval
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        g = e7[(e7.orderer == o) & (e7.policy == "default")]
        for mode, mn, per_tx in (("record", "Record", 1), ("batch", "Batch", 32)):
            gm = g[g["mode"] == mode]
            safe = gm[(gm.p99 < 20_000) & (gm.fail_rate == 0)].offered.max()   # latency-bounded: p99 below the 20 s interval
            N.add(macro("Fleet", on, mn), safe * per_tx * 20, "int", "summary_e7 (derived, p99 < 20 s)")
            N.add(macro("Fleet", on, mn, "SafeTps"), safe, "int", "summary_e7 (derived, p99 < 20 s)")
            N.add(macro("Fleet", on, mn, "SafeRecordsPerSecond"), safe * per_tx, "int", "summary_e7 (derived, p99 < 20 s)")
            N.add(macro("Fleet", on, mn, "Saturation"), gm.achieved_tps.max() * per_tx * 20, "int", "summary_e7 (derived, saturation)")
        r = one(e7, orderer=o, policy="default", mode="record", offered=50)
        rb = one(e7, orderer=o, policy="default", mode="batch", offered=50)
        N.add(macro("Storage", on, "RecordMibPerFlightHour"), 180 * r.bytes_per_record / 2**20, "kib", "summary_e7 (derived)")
        N.add(macro("Storage", on, "BatchKibPerFlightHour"), 180 * rb.bytes_per_record / 1024, "kib", "summary_e7 (derived)")
    # deployment sizing scenarios (BCRA revision, 2026-12-04): fleets of 50 / 500 / 5,000 UAVs, one decision per 20 s,
    # an assumed 8 flight-hours per UAV per day (stated in the paper), ledger growth per peer per year on Raft-4 (OutOf(2))
    r = one(e7, orderer="raft4", policy="default", mode="record", offered=50)
    rb = one(e7, orderer="raft4", policy="default", mode="batch", offered=50)
    for n, nn in ((50, "Fifty"), (500, "FiveHundred"), (5000, "FiveThousand")):
        fh_year = n * 8 * 365
        N.add(macro("Size", nn, "DecisionsPerSecond"), n / 20, "tps", "derived: fleet / 20 s")
        N.add(macro("Size", nn, "RecordGibPerYear"), fh_year * 180 * r.bytes_per_record / 2**30, "int", "summary_e7 (derived)")
        N.add(macro("Size", nn, "BatchGibPerYear"), fh_year * 180 * rb.bytes_per_record / 2**30, "kib", "summary_e7 (derived)")
    raw = pd.read_csv(TAB / "e7_ledger.csv")
    N.add("EsevenDegradedRounds", raw.degraded.notna().sum(), "int", "e7_ledger")
    N.add("EsevenRounds", len(raw), "int", "e7_ledger")
    # ---- E8
    e8 = t("summary_e8")
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        for _, r in e8[e8.orderer == o].iterrows():
            sc = macro(r.scenario.replace("N", "N"))
            N.add(macro("Eeight", on, sc, "FaultSuccess"), r.fault_success, "pct", "summary_e8")
            N.add(macro("Eeight", on, sc, "RecoverySuccess"), r.recovery_success, "pct", "summary_e8")
            N.add(macro("Eeight", on, sc, "RecoveredReps"), r.recovered_reps, "int", "summary_e8")
            N.add(macro("Eeight", on, sc, "ValidReps"), r.valid_reps, "int", "summary_e8")
            if np.isfinite(r.ttr_s):
                N.add(macro("Eeight", on, sc, "Ttr"), r.ttr_s, "s", "summary_e8")
    # ---- E9
    e9 = t("summary_e9")
    for ag, an in (("fedavg", "FedAvg"), ("trimmed_mean", "TrimmedMean"), ("krum", "Krum")):
        for att, at in (("none", "Clean"), ("alie", "Alie")):
            for eps, en in ((np.inf, "NoDp"), (8.0, "EpsEight"), (1.0, "EpsOne")):
                N.add(macro("Enine", an, at, en), one(e9, aggregator=ag, attack=att, eps=eps)["mean"], "f1", "summary_e9")
    h6 = t("summary_tost_e9")
    N.add("HsixEquivalent", h6.equivalent.sum(), "int", "summary_tost_e9")
    N.add("HsixTests", len(h6), "int", "summary_tost_e9")
    rk = t("summary_e9_rkrum")
    for m in (1, 3, 5):
        N.add(macro("Enine", "RkrumM", m, "CleanCosMatch"), one(rk, m=m, attack="none").cos_match, "pct", "summary_e9_rkrum")
        N.add(macro("Enine", "RkrumM", m, "AlieCosMatch"), one(rk, m=m, attack="alie").cos_match, "pct", "summary_e9_rkrum")
    sig = json.loads((ROOT / "results/v2/raw/p10/dp_sigma_table.json").read_text())
    # ---- X1
    x1 = t("summary_x1")
    for ds, n in (("px4sih", "DTwo"), ("rflymad", "DNine")):
        for p, pn in (("non-IID", "NonIid"), ("IID", "Iid"), ("central", "Central")):
            for r_ in (25, 50, 100):
                g = x1[(x1.dataset == ds) & (x1.partition == p) & (x1.rounds == r_)]
                if len(g):
                    N.add(macro("Xone", n, pn, "R", {25: "TwentyFive", 50: "Fifty", 100: "Hundred"}[r_]), g["mean"].iloc[0],
                          "f1", "summary_x1")
    # ---- X2
    x2 = t("summary_x2")
    for ds, n in (("px4sih", "DTwo"), ("synthetic", "DFive")):
        for ag, an in (("fedavg", "FedAvg"), ("median", "Median"), ("trimmed_mean", "TrimmedMean"), ("repgate", "RepGated"),
                       ("multikrum", "MultiKrum")):
            for att, at in (("alie", "Alie"), ("minmax", "MinMax"), ("scale", "Scale")):
                for f in (1, 6, 7):
                    g = x2[(x2.dataset == ds) & (x2.aggregator == ag) & (x2.attack == att) & (x2.f == f)]
                    if len(g):
                        N.add(macro("Xtwo", n, an, at, f"F{f}"), g["mean"].iloc[0], "f1", "summary_x2")
    # ---- X3
    x3 = t("summary_x3")
    dev = 0.0
    for att in ("none", "alie", "minmax", "scale"):
        g = x3[x3.attack == att]
        d0 = g[g.setting.str.startswith("default")]["mean"].iloc[0]
        dev = max(dev, (g["mean"] - d0).abs().max())
    N.add("XthreeMaxDeviation", dev, "f1", "summary_x3")
    # ---- X4
    x4 = t("summary_x4")
    N.add("XfourNFourCleanReps", ((x4.scenario == "N4") & (x4.fault_success >= 0.999)).sum(), "int", "summary_x4")
    xm = t("summary_x4_mem")
    o4 = xm[xm.container == "orderer4"].sort_values("order")
    N.add("XfourOrdererFourBeforeMib", o4.mem_mib.iloc[0], "int", "summary_x4_mem (before its first disconnection)")
    first_after = o4[o4.run.str.startswith("N4")].order.min()      # first reading after orderer4 was disconnected
    N.add("XfourOrdererFourFirstMib", o4[o4.order == first_after].mem_mib.iloc[0], "int", "summary_x4_mem (after first rejoin)")
    N.add("XfourOrdererFourLastMib", o4.mem_mib.iloc[-1], "int", "summary_x4_mem")
    oth = xm[xm.container != "orderer4"]
    N.add("XfourOtherOrderersMinMib", oth.mem_mib.min(), "int", "summary_x4_mem")
    N.add("XfourOtherOrderersMaxMib", oth.mem_mib.max(), "int", "summary_x4_mem")
    N.add("XfourRuns", o4.run.nunique(), "int", "summary_x4_mem")
    # ---- X5
    x5 = t("summary_x5")
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        for st, sn in (("score_ms", "Score"), ("explain_ms", "Explain"), ("hash_cas_ms", "HashCas"), ("submit_ms", "Submit"),
                       ("commit_ms", "Commit"), ("rap_ms", "Rap")):
            N.add(macro("Xfive", on, sn, "PFifty"), one(x5, orderer=o, stage=st).p50, "ms", "summary_x5")
        r = one(x5, orderer=o, stage="edge_plus_ledger_ms")
        N.add(macro("Xfive", on, "TotalPFifty"), r.p50, "ms", "summary_x5")
        N.add(macro("Xfive", on, "TotalPNinetyNine"), r.p99, "ms", "summary_x5")
    # ---- X7 (EBAR vs plain anchoring) and X8 (live dispatch check), BCRA revision 2026-12-04
    if (TAB / "summary_x7.csv").exists():
        x7 = t("summary_x7")
        for o, on in (("raft4", "Raft"), ("bft", "Bft")):
            for r_, rn in ((10, "Ten"), (25, "TwentyFive"), (50, "Fifty")):
                for mo, mn in (("plain", "Plain"), ("ebar", "Ebar")):
                    g = one(x7, orderer=o, mode=mo, offered=r_)
                    for q, qn in (("p50", "PFifty"), ("p95", "PNinetyFive"), ("p99", "PNinetyNine")):
                        N.add(macro("Xseven", on, mn, rn, qn), g[q], "ms", "summary_x7")
                    N.add(macro("Xseven", on, mn, rn, "Bytes"), g.bytes_per_decision, "int", "summary_x7")
                    N.add(macro("Xseven", on, mn, rn, "FailPct"), g.fail_rate_max, "pct", "summary_x7")
                e, pl = one(x7, orderer=o, mode="ebar", offered=r_), one(x7, orderer=o, mode="plain", offered=r_)
                N.add(macro("Xseven", on, rn, "DeltaPFifty"), e.p50 - pl.p50, "ms", "summary_x7 (derived)")
                N.add(macro("Xseven", on, rn, "DeltaPNinetyFive"), e.p95 - pl.p95, "ms", "summary_x7 (derived)")
                N.add(macro("Xseven", on, rn, "DeltaBytes"), e.bytes_per_decision - pl.bytes_per_decision, "int",
                      "summary_x7 (derived)")
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        f = ROOT / "results" / "v2" / "ledger" / "x7" / o / "x8_dispatch.json"
        if f.exists():
            d = json.loads(f.read_text())
            N.add(macro("Xeight", on, "ChecksPassed"), sum(d["checks"].values()), "int", "x8_dispatch.json")
            N.add(macro("Xeight", on, "Checks"), len(d["checks"]), "int", "x8_dispatch.json")
            N.add(macro("Xeight", on, "Shortfall"), d["checkA"]["shortfall"], "int", "x8_dispatch.json")
    # ---- X14 (UAV-signed inputs), BCRA revision 2026-12-05
    cb = ROOT / "results" / "v2" / "ledger" / "x14" / "crypto_bench.json"
    if cb.exists():
        c = json.loads(cb.read_text())
        for k, kn in (("python_sign", "PySign"), ("python_verify", "PyVerify"), ("node_sign", "NodeSign"), ("node_verify", "NodeVerify")):
            N.add(macro("Xfourteen", kn, "Us"), c[k]["median_us"], "s", "x14 crypto_bench.json (median)")
            N.add(macro("Xfourteen", kn, "PNinetyNineUs"), c[k]["p99_us"], "s", "x14 crypto_bench.json (p99)")
    if (TAB / "summary_x14.csv").exists():
        x14 = t("summary_x14")
        for o, on in (("raft4", "Raft"), ("bft", "Bft")):
            if not (x14.orderer == o).any():
                continue
            for r_, rn in ((10, "Ten"), (25, "TwentyFive"), (50, "Fifty")):
                for mo, mn in (("record", "Record"), ("signed", "Signed")):
                    g = one(x14, orderer=o, mode=mo, offered=r_)
                    for q, qn in (("p50", "PFifty"), ("p95", "PNinetyFive"), ("p99", "PNinetyNine")):
                        N.add(macro("Xfourteen", on, mn, rn, qn), g[q], "ms", "summary_x14")
                    N.add(macro("Xfourteen", on, mn, rn, "Bytes"), g.bytes_per_decision, "int", "summary_x14")
                    N.add(macro("Xfourteen", on, mn, rn, "FailPct"), g.fail_rate_max, "pct", "summary_x14")
                    N.add(macro("Xfourteen", on, mn, rn, "PFiftyMax"), g.p50_max, "ms", "summary_x14 (max over reps)")
                    N.add(macro("Xfourteen", on, mn, rn, "PNinetyNineMax"), g.p99_max, "ms", "summary_x14 (max over reps)")
                    N.add(macro("Xfourteen", on, mn, rn, "PFiftyMin"), g.p50_min, "ms", "summary_x14 (min over reps)")
                sg, rc = one(x14, orderer=o, mode="signed", offered=r_), one(x14, orderer=o, mode="record", offered=r_)
                N.add(macro("Xfourteen", on, rn, "DeltaPFifty"), sg.p50 - rc.p50, "ms", "summary_x14 (derived)")
                N.add(macro("Xfourteen", on, rn, "DeltaPNinetyFive"), sg.p95 - rc.p95, "ms", "summary_x14 (derived)")
                N.add(macro("Xfourteen", on, rn, "DeltaBytes"), sg.bytes_per_decision - rc.bytes_per_decision, "int", "summary_x14 (derived)")
        # size of the added field, computed from the record format (Caliper submits compact JSON with sorted keys)
        from audit import device as _dev
        _r = {"v": 2, "uavId": "u", "ctr": 1, "tsClient": 1, "p_q": 1, "hWin": "a" * 64}
        _s = _dev.sign(_r, _dev.derived_key("u"))
        N.add("XfourteenSigFieldBytes", len(json.dumps(_s, separators=(",", ":"))) - len(json.dumps(_r, separators=(",", ":"))),
              "int", "computed: len(record JSON with sigDev) - len(without)")
        # between-run spread of EBAR ledger growth on Raft-4 (X7 ebar and X14 record rows, medians per rate)
        x7s = t("summary_x7")
        eb = list(x7s[(x7s.orderer == "raft4") & (x7s["mode"] == "ebar")].bytes_per_decision) + \
            list(x14[(x14.orderer == "raft4") & (x14["mode"] == "record")].bytes_per_decision)
        N.add("LedgerRaftEbarBytesMin", min(eb), "int", "summary_x7 + summary_x14 (EBAR rows, Raft-4)")
        N.add("LedgerRaftEbarBytesMax", max(eb), "int", "summary_x7 + summary_x14 (EBAR rows, Raft-4)")
        pl = x7s[(x7s.orderer == "raft4") & (x7s["mode"] == "plain")].bytes_per_decision
        N.add("LedgerRaftEbarOverPlainMinKib", (min(eb) - pl.median()) / 1024, "kib", "derived: min EBAR - median plain (Raft-4)")
        N.add("LedgerRaftEbarOverPlainMaxKib", (max(eb) - pl.median()) / 1024, "kib", "derived: max EBAR - median plain (Raft-4)")
        if set(x14.orderer) >= {"raft4", "bft"}:
            low = [abs(one(x14, orderer=o, mode="signed", offered=r_).p50 - one(x14, orderer=o, mode="record", offered=r_).p50)
                   for o in ("raft4", "bft") for r_ in (10, 25)]
            N.add("XfourteenMaxAbsDeltaPFiftyLow", max(low), "ms", "summary_x14 (max |signed - record| p50, rates 10 and 25)")
    for o, on in (("raft4", "Raft"), ("bft", "Bft")):
        f = ROOT / "results" / "v2" / "ledger" / "x14" / o / "x14_signed.json"
        if f.exists():
            d = json.loads(f.read_text())
            N.add(macro("Xfourteen", on, "ChecksPassed"), sum(d["checks"].values()), "int", "x14_signed.json")
            N.add(macro("Xfourteen", on, "Checks"), len(d["checks"]), "int", "x14_signed.json")
    # ---- X6 (AK-RepW, our reading of Ajakwe & Kim 2025)
    x6 = t("summary_x6")
    for blk, ds, att, f, nm in (("E4", "px4sih", "scale", 4, "DTwoScaleFFour"), ("E4", "px4sih", "minmax", 4, "DTwoMinMaxFFour"),
                                ("E4", "px4sih", "alie", 4, "DTwoAlieFFour"), ("E4", "px4sih", "none", 0, "DTwoClean"),
                                ("X2", "px4sih", "alie", 7, "DTwoAlieFSeven"), ("X2", "synthetic", "scale", 7, "DFiveScaleFSeven"),
                                ("E5", "uav_sead", "minmax", 4, "DEightMinMaxFFour")):
        r = x6[(x6.block == blk) & (x6.dataset == ds) & (x6.attack == att) & (x6.f == f)].iloc[0]
        N.add(macro("Xsix", "AkRepW", nm), r.akrepw, "f1", "summary_x6")
        N.add(macro("Xsix", "RepGated", nm), r.repgate, "f1", "summary_x6")
    tx6 = t("summary_tests_x6")
    for blk in ("E4", "E5", "X2"):
        g = tx6[tx6.block == blk]
        bn = {"E4": "Efour", "E5": "Efive", "X2": "Xtwo"}[blk]
        N.add(macro("Xsix", bn, "Tests"), len(g), "int", "summary_tests_x6")
        N.add(macro("Xsix", bn, "Significant"), g.significant.sum(), "int", "summary_tests_x6")
        N.add(macro("Xsix", bn, "SignificantPostHoc"), g.significant_posthoc_ds_attack.sum(), "int", "summary_tests_x6")
        N.add(macro("Xsix", bn, "AkBetterPostHoc"), (g.significant_posthoc_ds_attack & (g.mean_diff > 0)).sum(), "int",
              "summary_tests_x6")
    # worst-case F1 over the X2 dose cells (all attacks, f = 0..7) per rule, descriptive
    x2s = t("summary_x2")
    x6x = x6[x6.block == "X2"]
    for ds, dn in (("px4sih", "DTwo"), ("synthetic", "DFive")):
        w = {ag: x2s[(x2s.dataset == ds) & (x2s.aggregator == ag)]["mean"].min() for ag in x2s.aggregator.unique()}
        w["akrepw"] = x6x[x6x.dataset == ds].akrepw.min()
        N.add(macro("Xsix", dn, "WorstAkRepW"), w.pop("akrepw"), "f1", "summary_x2 + summary_x6 (min over cells)")
        best = max(w, key=w.get)
        N.add(macro("Xsix", dn, "WorstNextBest"), w[best], "f1", f"summary_x2 (min over cells, {best})")
    # ---- X9 / X9b (stronger operator, counter grinding, seed rule v2)
    BW = {10: "Ten", 100: "Hundred", 1000: "Thousand"}
    x9 = t("summary_x9")
    for att in ("S1", "S2", "S12", "G1", "G4"):
        for b, g in x9[x9.attack == att].groupby("budget"):
            N.add(macro("Xnine", att, BW[b], "Asr"), g.ASR.mean(), "pct", "summary_x9 (mean over seeds)")
    for b in (10, 100, 1000):
        g = x9[(x9.attack == "G1") & (x9.budget == b)]
        N.add(macro("Xnine", "GOne", BW[b], "Fillers"), g.fillers_median.median(), "int", "summary_x9 (median of seed medians)")
    N.add("XnineSeeds", x9.seed.nunique(), "int", "summary_x9")
    N.add("XnineWindows", x9[(x9.attack == "G1") & (x9.budget == 10)].n_windows.sum(), "int", "summary_x9")
    xg = t("summary_x9b_grind")
    for att, b in (("G1", 10), ("G1", 100), ("G1", 1000), ("P", 10), ("P", 100)):
        g = xg[(xg.attack == att) & (xg.budget == b)]
        N.add(macro("Xninebv", att, BW[b], "Asr"), g.ASR_v2rule.mean(), "pct", "summary_x9b_grind")
    xe = t("summary_x9b_e1")
    for ds, dn in (("px4sih", "DTwo"), ("uav_attack", "DOne"), ("synthetic", "DFive")):
        for n, nn in ((1, "One"), (2, "Two"), (4, "Four")):
            g = xe[(xe.dataset == ds) & (xe.n_cfg == n)]
            N.add(macro("Xninebe", dn, "Cfg", nn, "New"), g.ASR_v2rule.mean(), "pct", "summary_x9b_e1")
            N.add(macro("Xninebe", dn, "Cfg", nn, "Old"), g.ASR_v1rule_frozen.mean(), "pct", "summary_x9b_e1")
            if ds == "px4sih":
                N.add(macro("Xninebe", dn, "Cfg", nn, "NewMin"), g.ASR_v2rule.min(), "pct", "summary_x9b_e1 (min over seeds)")
                N.add(macro("Xninebe", dn, "Cfg", nn, "NewMax"), g.ASR_v2rule.max(), "pct", "summary_x9b_e1 (max over seeds)")
    e2b = json.loads((ROOT / "results" / "v2" / "raw" / "x9b" / "e2_v2rule.json").read_text())
    N.add("XninebETwoExact", e2b["bit_exact"], "int", "x9b/e2_v2rule.json")
    N.add("XninebETwoN", e2b["n"], "int", "x9b/e2_v2rule.json")
    # ---- X10 (GPU replay)
    x10 = t("summary_x10").set_index("setting")
    for st, sn in (("cpu64", "CpuSixtyFour"), ("cuda64", "CudaSixtyFour"), ("cuda64_det", "CudaDet"), ("cuda32", "CudaThirtyTwo")):
        N.add(macro("Xten", sn, "Accept"), x10.loc[st, "accept"], "int", "summary_x10")
    N.add("XtenN", x10.loc["cuda64", "n"], "int", "summary_x10")
    N.add("XtenCudaThirtyTwoPMatch", x10.loc["cuda32", "p_match"], "int", "summary_x10")
    N.add("XtenCudaThirtyTwoPhiMatch", x10.loc["cuda32", "phi_match"], "int", "summary_x10")
    # ---- X11 (best-effort centralised detectors)
    x11 = t("summary_x11")
    for ds, dn in (("px4sih", "DTwo"), ("mendeley", "DThree"), ("uav_sead", "DEight")):
        for m in ("hgb", "cnn"):
            r = one(x11, dataset=ds, model=m)
            N.add(macro("Xeleven", dn, m, "FOne"), r.f1_05_mean, "f1", "summary_x11")
            N.add(macro("Xeleven", dn, m, "FOneSd"), r.f1_05_std, "f1", "summary_x11")
            N.add(macro("Xeleven", dn, m, "FOneThr"), r.f1_thr_mean, "f1", "summary_x11")
            N.add(macro("Xeleven", dn, m, "Auroc"), r.auroc_mean, "auroc", "summary_x11")
    # ---- X12 (E4 with 30 seeds)
    x12 = t("summary_x12").set_index("family")
    for fam in ("H2", "H3"):
        fn = {"H2": "HTwo", "H3": "HThree"}[fam]
        for col, cn in (("tests", "Tests"), ("sig_10", "SigTen"), ("sig_30", "SigThirty"), ("gained", "Gained"),
                        ("lost", "Lost"), ("sig30_a_better", "Better"), ("sig30_a_worse", "Worse")):
            N.add(macro("Xtwelve", fn, cn), x12.loc[fam, col], "int", "summary_x12")
    xt = t("x12_tests")
    flip = (xt.mean_diff_10 * xt.mean_diff_30) < 0
    N.add("XtwelveSignFlipsSig", int((flip & (xt.significant_10 | xt.significant_30)).sum()), "int", "x12_tests (flips among tests significant at 10 or 30 seeds)")
    N.add("XtwelveSignFlipsAll", int(flip.sum()), "int", "x12_tests (all, mostly |diff| < 0.02)")
    N.add("XtwelveFlipMaxAbs", float(xt[flip][["mean_diff_10", "mean_diff_30"]].abs().max().max()), "f1", "x12_tests")
    # ---- X13 (multi-host Fabric on Azure)
    if (TAB / "summary_x13.csv").exists():
        x13 = t("summary_x13")
        for lay in sorted(x13.layout.unique()):
            for o, on in (("raft4", "Raft"), ("bft", "Bft")):
                for mode, rate, mn in (("record", 10, "RecordTen"), ("record", 50, "RecordFifty"), ("batch", 50, "BatchFifty")):
                    g = x13[(x13.layout == lay) & (x13.orderer == o) & (x13["mode"] == mode) & (x13.offered == rate)]
                    if len(g) != 1:
                        continue
                    r = g.iloc[0]
                    N.add(macro("Xthirteen", lay, on, mn, "PFifty"), r.p50, "ms", "summary_x13 (median over reps)")
                    N.add(macro("Xthirteen", lay, on, mn, "PNinetyNine"), r.p99, "ms", "summary_x13 (median over reps)")
                    N.add(macro("Xthirteen", lay, on, mn, "PNinetyNineMax"), r.p99_max, "ms", "summary_x13 (max over reps)")
                    N.add(macro("Xthirteen", lay, on, mn, "FailPct"), r.fail_pct_max / 100, "pct", "summary_x13 (max over reps)")
                    N.add(macro("Xthirteen", lay, on, mn, "LaptopPFifty"), r.laptop_p50, "ms", "e7_ledger (median over reps)")
                    N.add(macro("Xthirteen", lay, on, mn, "LaptopPNinetyNine"), r.laptop_p99, "ms", "e7_ledger (median over reps)")
            N.add(macro("Xthirteen", lay, "RttMs"), x13[x13.layout == lay].rtt_ms.mean(), "s", "summary_x13 (rtt.txt, mean over blocks)")
        xs = t("summary_x13_x5")
        for _, r in xs.iterrows():
            on = {"raft4": "Raft", "bft": "Bft"}[r.orderer]
            N.add(macro("Xthirteen", r.layout, on, "XfiveTotalPFifty"), r.total_p50, "ms", "summary_x13_x5")
            N.add(macro("Xthirteen", r.layout, on, "XfiveRapAccept"), int(str(r.rap_accept).split("/")[0]), "int", "summary_x13_x5")
            N.add(macro("Xthirteen", r.layout, on, "XfiveCommitted"), r.committed, "int", "summary_x13_x5")
    # ---- X15 (shopping on stronger detectors: D10 uav_nidd, D9 rflymad)
    x15 = t("summary_x15a")
    for ds, dn in (("uav_nidd", "DTen"), ("rflymad", "DNine")):
        d = x15[x15.dataset == ds]
        N.add(macro("Xfifteen", dn, "FOne"), d.groupby("seed").test_f1.first().mean(), "f1", "summary_x15a (mean over seeds)")
        N.add(macro("Xfifteen", dn, "Seeds"), d.seed.nunique(), "int", "summary_x15a")
        N.add(macro("Xfifteen", dn, "Margin"), d.groupby("seed").margin_median.first().mean(), "f1", "summary_x15a (mean of seed medians)")
        v1 = d[d.version == "v1"]
        for att, an in (("none", "Honest"), ("S1", "SOne"), ("S2", "STwo"), ("S3", "SThree"), ("S4", "SFour")):
            N.add(macro("Xfifteen", dn, "VOne", an), v1[v1.attack == att].ASR.mean(), "pct", "summary_x15a (mean over seeds)")
        eb = d[(d.version == "ebar_v2rule") & (d.attack == "best_of_approved")]
        for n, nn in ((1, "One"), (2, "Two"), (4, "Four")):
            g = eb[eb.n_cfg == n]
            N.add(macro("Xfifteen", dn, "Ebar", "Cfg", nn), g.ASR.mean(), "pct", "summary_x15a (mean over seeds)")
            if n == 1:
                N.add(macro("Xfifteen", dn, "Ebar", "Cfg", nn, "Min"), g.ASR.min(), "pct", "summary_x15a (min over seeds)")
                N.add(macro("Xfifteen", dn, "Ebar", "Cfg", nn, "Max"), g.ASR.max(), "pct", "summary_x15a (max over seeds)")
        g = d[(d.version == "ebar_v2rule") & (d.attack == "S3")]
        N.add(macro("Xfifteen", dn, "Ebar", "SThree"), g.ASR.mean(), "pct", "summary_x15a (mean over seeds)")
        honest = v1[v1.attack == "none"].ASR.mean()
        N.add(macro("Xfifteen", dn, "EbarMinusHonest"), abs(eb[eb.n_cfg == 1].ASR.mean() - honest), "pct",
              "summary_x15a (|EBAR 1 cfg - honest|, sign stated in text)")
    xb = t("summary_x15b")
    for ds, dn in (("uav_nidd", "DTen"), ("rflymad", "DNine")):
        for att, an in (("S2", "STwo"), ("S12", "SOneTwo")):
            for b in (10, 100, 1000):
                g = xb[(xb.dataset == ds) & (xb.attack == att) & (xb.budget == b)]
                N.add(macro("Xfifteenb", dn, an, BW[b]), g.ASR.mean(), "pct", "summary_x15b (mean over seeds)")
    # ---- X17 (tree-model replay)
    bi = json.loads((ROOT / "results" / "v2" / "raw" / "x17" / "built_laptop" / "build_info.json").read_text())
    N.add("XseventeenFOne", bi["test_f1_05"], "f1", "x17 build_info.json")
    N.add("XseventeenTrees", bi["n_trees"], "int", "x17 build_info.json")
    N.add("XseventeenNodes", bi["n_nodes"], "int", "x17 build_info.json")
    for f, fn in (("replay_venv", "Venv"), ("replay_docker", "Docker"), ("replay_docker_built", "DockerBuilt"),
                  ("replay_laptop_built_on_kaggle", "Kaggle"), ("replay_kaggle_built_on_kaggle", "KaggleBuilt")):
        q = ROOT / "results" / "v2" / "raw" / "x17" / f"{f}.json"
        if q.exists():
            r = json.loads(q.read_text())
            N.add(macro("Xseventeen", fn, "Exact"), r["bit_exact"], "int", f"x17 {f}.json")
            N.add(macro("Xseventeen", fn, "N"), r["n"], "int", f"x17 {f}.json")
            N.add(macro("Xseventeen", fn, "MeanMs"), r["mean_ms"], "ms", f"x17 {f}.json")
            if "identical_records" in r:
                N.add(macro("Xseventeen", fn, "Identical"), r["identical_records"], "int", f"x17 {f}.json")
    # ---- X18 (ProVerif)
    x18 = t("x18_proverif")
    for v, vn in (("main", "Main"), ("v1seed", "Vseed"), ("noreadset", "Noreadset")):
        g = x18[x18.variant == v]
        N.add(macro("Xeighteen", vn, "True"), (g.result.astype(str).str.lower() == "true").sum(), "int", "x18_proverif")
        N.add(macro("Xeighteen", vn, "Queries"), len(g), "int", "x18_proverif")
    # ---- X19 (three regions, 4-vCPU machines incl. ARM64 Org3)
    if (TAB / "summary_x19.csv").exists():
        RW = {10: "Ten", 50: "Fifty", 100: "Hundred", 200: "TwoHundred"}
        x19 = t("summary_x19")
        for _, r in x19.iterrows():
            on = {"raft4": "Raft", "bft": "Bft"}[r.orderer]
            k = macro("Xnineteen", on, RW[int(r.offered)])
            N.add(k + "PFifty", r.p50, "ms", "summary_x19 (median over reps)")
            N.add(k + "PNinetyNine", r.p99, "ms", "summary_x19 (median over reps)")
            N.add(k + "PNinetyNineMax", r.p99_max, "ms", "summary_x19 (max over reps)")
            N.add(k + "FailPct", r.fail_pct_max / 100, "pct", "summary_x19 (max over reps)")
            if np.isfinite(r.laptop_p99):
                N.add(k + "LaptopPNinetyNine", r.laptop_p99, "ms", "e7_ledger (median over reps)")
                N.add(k + "LaptopFailPct", r.laptop_fail_pct / 100, "pct", "e7_ledger (median over reps)")
        N.add("XnineteenRttMs", x19.rtt_ms.mean(), "s", "summary_x19 (rtt.txt, mean of the three pairs)")
        lg = t("x19_ledger").query("kind == 'perf'")
        for o, on in (("raft4", "Raft"), ("bft", "Bft")):
            g = lg[lg.orderer == o]
            N.add(macro("Xnineteen", on, "ZeroCommitRounds"), int((g.committed == 0).sum()), "int", "x19_ledger (rounds with no commit)")
            ok12 = g[(g.rep <= 2) & (g.offered <= 100)]
            N.add(macro("Xnineteen", on, "RepsOneTwoUpToHundredFailPct"), ok12.fail_rate.max(), "pct", "x19_ledger (reps 1-2, rates 10-100, max)")
            g2 = g[(g.rep <= 2) & (g.offered == 200)]
            N.add(macro("Xnineteen", on, "TwoHundredRepsOneTwoFailMin"), g2.fail_rate.min(), "pct", "x19_ledger (reps 1-2)")
            N.add(macro("Xnineteen", on, "TwoHundredRepsOneTwoFailMax"), g2.fail_rate.max(), "pct", "x19_ledger (reps 1-2)")
            N.add(macro("Xnineteen", on, "TwoHundredRepsOneTwoPNinetyNineMax"), g2.p99.max(), "ms", "x19_ledger (reps 1-2)")
        N.add("XnineteenRounds", t("x19_ledger").query("kind == 'perf'").shape[0], "int", "x19_ledger")
        lg = t("x19_ledger").query("kind == 'perf'")
        N.add("XnineteenSubmitted", lg.submitted.sum(), "int", "x19_ledger")
        N.add("XnineteenCommitted", lg.committed.sum(), "int", "x19_ledger")
    if (TAB / "x19_fail_phases.csv").exists():
        ph = t("x19_fail_phases")
        for _, r in ph.iterrows():
            k = macro("Xnineteen", {"raft4": "Raft", "bft": "Bft"}[r.orderer], "Fail", r.phase)
            N.add(k + "Submitted", r.submitted, "int", "x19_fail_phases")
            N.add(k + "Failed", r.failed, "int", "x19_fail_phases")
            if np.isfinite(r.p50):
                N.add(k + "PFifty", r.p50, "ms", "x19_fail_phases")
                N.add(k + "PNinetyNine", r.p99, "ms", "x19_fail_phases")
                N.add(k + "Max", r["max"], "ms", "x19_fail_phases")
    # ---- X21: failure causes (re-analysis of the Caliper logs)
    ft = t("fail_taxonomy")
    N.add("XtwentyoneRounds", len(ft), "int", "fail_taxonomy")
    N.add("XtwentyoneMismatch", int((ft.classified != ft.failed_lat).sum()), "int", "fail_taxonomy")
    e7r = ft[(ft.exp == "e7") & (ft["mode"] == "record") & ft.block.str.endswith("default/record")]
    for on, name in (("raft4", "Raft"), ("bft", "Bft")):
        for rate, rw in ((100, "Hundred"), (200, "TwoHundred")):
            g = e7r[e7r.block.str.startswith(on) & (e7r.offered == rate)]
            N.add(macro("Xtwentyone", "Esevenrec", name, rw, "BadCounterPct"), g.bad_counter.sum() / g.failed_lat.sum(), "pct", "fail_taxonomy (E7 record, default policy)")
            N.add(macro("Xtwentyone", "Esevenrec", name, rw, "TimeoutPct"), g.commit_timeout.sum() / g.failed_lat.sum(), "pct", "fail_taxonomy (E7 record, default policy)")
    allrec = ft[(ft["mode"] == "record") & (ft.failed_lat > 0)]
    N.add("XtwentyoneRecordBadCounterPct", allrec.bad_counter.sum() / allrec.failed_lat.sum(), "pct", "fail_taxonomy (all per-record rounds)")
    allb = ft[(ft["mode"] == "batch") & (ft.failed_lat > 0)]
    N.add("XtwentyoneBatchTimeoutPct", allb.commit_timeout.sum() / allb.failed_lat.sum(), "pct", "fail_taxonomy (all batched rounds)")
    N.add("XtwentyoneBatchBadCounter", int(allb.bad_counter.sum()), "int", "fail_taxonomy (all batched rounds)")
    for on, name in (("raft4", "Raft"), ("bft", "Bft")):
        g = ft[(ft.exp == "x19") & (ft.block == f"C/{on}_fail")]
        N.add(macro("Xtwentyone", "Failtest", name, "BadCounter"), int(g.bad_counter.sum()), "int", "fail_taxonomy (X19 failure test)")
    b3 = ft[(ft.exp == "x19") & (ft.block == "C/bft_perf") & (ft.rep == 3)]
    N.add("XtwentyoneBftRepThreeTimeoutPct", b3.commit_timeout.sum() / b3.failed_lat.sum(), "pct", "fail_taxonomy (X19 SmartBFT rep 3)")
    N.add("XtwentyoneBftRepThreeBadCounterPct", b3.bad_counter.sum() / b3.failed_lat.sum(), "pct", "fail_taxonomy (X19 SmartBFT rep 3)")
    N.add("XtwentyoneBftRepThreeNoGrowthRounds", int((b3.ledger_growth_bytes == 0).sum()), "int", "fail_taxonomy (Org1 ledger growth = 0)")
    # ---- X20: explainer sample size M (EBAR spread across seeds)
    x20 = t("summary_x20")
    for ds, dn in (("px4sih", "DTwo"), ("rflymad", "DNine"), ("uav_nidd", "DTen")):
        for m, mw in ((32, "ThirtyTwo"), (128, "OneTwentyEight"), (512, "FiveTwelve")):
            r = one(x20, dataset=ds, M=m)
            k = macro("Xtwenty", dn, "M", mw)
            N.add(k + "Honest", r.honest_pct / 100, "pct", "summary_x20 (mean over seeds)")
            N.add(k + "Ebar", r.ebar_pct / 100, "pct", "summary_x20 (mean over seeds)")
            N.add(k + "Sd", r.ebar_sd_pct / 100, "pct", "summary_x20 (SD over seeds, points)")
            N.add(k + "Min", r.ebar_min_pct / 100, "pct", "summary_x20 (min over seeds)")
            N.add(k + "Max", r.ebar_max_pct / 100, "pct", "summary_x20 (max over seeds)")
            N.add(k + "Gap", abs(r.gap_pts) / 100, "pct", "summary_x20 (|EBAR - honest|, points, sign in text)")
            N.add(k + "Ms", r.explain_ms_median, "ms", "summary_x20 (median explanation time per window, Kaggle CPU)")
        N.add(macro("Xtwenty", dn, "Seeds"), int(one(x20, dataset=ds, M=512).seeds), "int", "summary_x20")
    x20r = t("x20_m_sweep")
    for sd, sw in ((3, "Three"), (7, "Seven")):
        r = one(x20r, dataset="uav_nidd", M=512, seed=sd)
        N.add(macro("XtwentyDTenSeed", sw, "Ebar"), r.ebar, "pct", "x20_m_sweep (D10, M=512)")
        N.add(macro("XtwentyDTenSeed", sw, "Honest"), r.honest, "pct", "x20_m_sweep (D10, M=512)")
    # ---- X22: SmartBFT stall after overload, laptop, arms L (no delay) and W (38 ms on every orderer)
    if (TAB / "summary_x22.csv").exists():
        x22, x22r, x22v = t("summary_x22"), t("x22_rounds"), t("x22_views")
        for arm in ("L", "W"):
            sm = one(x22, arm=arm)
            N.add(macro("Xtwentytwo", arm, "Probes"), int(sm.probe_rounds), "int", "summary_x22")
            N.add(macro("Xtwentytwo", arm, "StalledProbes"), int(sm.stalled_probe_rounds), "int", "summary_x22")
            N.add(macro("Xtwentytwo", arm, "ProbeFailMax"), sm.max_probe_fail_pct / 100, "pct", "summary_x22 (max over probe rounds)")
            N.add(macro("Xtwentytwo", arm, "Restarts"), int(sm.restarts), "int", "summary_x22 (container restarts)")
            N.add(macro("Xtwentytwo", arm, "Oom"), int(sm.oom), "int", "summary_x22 (OOM kills)")
            N.add(macro("Xtwentytwo", arm, "PoolEvents"), int(sm.pool_total), "int", "summary_x22 (pool/submit-rejected events)")
            ov = x22r[(x22r.arm == arm) & (x22r["round"] == "record_r200_rep2")].iloc[0]
            N.add(macro("Xtwentytwo", arm, "OverloadFail"), ov.fail_pct / 100, "pct", "x22_rounds (second 200 tx/s round)")
        w = x22r[x22r.arm == "W"]
        probes = w[w["round"].str.startswith("probe")]
        N.add("XtwentytwoWStallMin", probes.duration_s.sum() / 60, "s", "x22_rounds (sum of probe-round durations, minutes)")
        N.add("XtwentytwoWProbeViewEvents", probes.view_change.sum(), "int", "x22_rounds (view-change/complaint lines in probes)")
        N.add("XtwentytwoWProbeGrowMax", max(probes[[f"grow_{n}" for n in ("p1", "p2", "p3", "o1", "o2", "o3", "o4")]].max()), "int",
              "x22_rounds (max height growth of any node in a probe round)")
        ov = w[w["round"] == "record_r200_rep2"].iloc[0]
        N.add("XtwentytwoWOrdFourGrow", ov.grow_o4, "int", "x22_rounds (orderer4 blocks in the second overload)")
        N.add("XtwentytwoWOrdOthersGrow", min(ov.grow_o1, ov.grow_o2, ov.grow_o3), "int", "x22_rounds (other orderers, min)")
        for o, ow in (("orderer", "One"), ("orderer2", "Two"), ("orderer3", "Three"), ("orderer4", "Four")):
            v = one(x22v, arm="W", orderer=o)
            N.add(macro("XtwentytwoWView", ow), int(v.last_view), "int", "x22_views (last view started)")
        N.add("XtwentytwoLViewMax", int(x22v[x22v.arm == "L"].last_view.max()), "int", "x22_views (arm L)")
    # ---- X23: repeat of the X22 stall (W2, 38 ms) and a 50 tx/s admission cap (C, 38 ms), one run each
    if (TAB / "summary_x23.csv").exists():
        x23, x23r, x23v, x23d = t("summary_x23"), t("x23_rounds"), t("x23_views"), t("x23_drain")
        for arm, aw in (("W2", "WTwo"), ("C", "C")):
            sm = one(x23, arm=arm)
            N.add(macro("Xtwentythree", aw, "Probes"), int(sm.probe_rounds), "int", "summary_x23")
            N.add(macro("Xtwentythree", aw, "StalledProbes"), int(sm.stalled_probe_rounds), "int", "summary_x23 (X22 reading (a))")
            N.add(macro("Xtwentythree", aw, "ProbeFailMax"), sm.max_probe_fail_pct / 100, "pct", "summary_x23 (max over probe rounds)")
            N.add(macro("Xtwentythree", aw, "Restarts"), int(sm.restarts), "int", "summary_x23 (container restarts)")
            N.add(macro("Xtwentythree", aw, "Oom"), int(sm.oom), "int", "summary_x23 (OOM kills)")
            rr = x23r[x23r.arm == arm]
            main = rr[rr["round"].str.startswith("record")]
            N.add(macro("Xtwentythree", aw, "RoundFailMax"), main.fail_pct.max() / 100, "pct", "x23_rounds (max over load rounds)")
            pr = rr[rr["round"].str.startswith("probe")]
            N.add(macro("Xtwentythree", aw, "ProbeFailMin"), pr.fail_pct.min() / 100, "pct", "x23_rounds (min over probe rounds)")
            d = one(x23d, arm=arm)
            N.add(macro("Xtwentythree", aw, "DrainBlocks"), int(d.blocks_after_probe1), "int", "x23_drain (Org1 blocks after probe 1 start)")
            N.add(macro("Xtwentythree", aw, "DrainTxs"), int(d.txs_after_probe1), "int", "x23_drain (Org1 transactions after probe 1 start)")
            N.add(macro("Xtwentythree", aw, "DrainDup"), int(d.duplicate_txid_after_probe1), "int", "x23_drain (DUPLICATE_TXID after probe 1 start)")
        w2 = x23r[x23r.arm == "W2"]
        N.add("XtwentythreeWTwoOverloadFail", one(w2, round="record_r200_rep2").fail_pct / 100, "pct", "x23_rounds (second 200 tx/s round)")
        N.add("XtwentythreeWTwoQuietMin", one(x23d, arm="W2").quiet_min_at_end, "s", "x23_drain (minutes without an Org1 block at the end)")
        p4 = one(w2, round="probe4")
        N.add("XtwentythreeWTwoProbeFourGrow", max(p4.grow_p1, p4.grow_p2, p4.grow_p3), "int", "x23_rounds (peer growth in probe 4)")
        ov1 = one(w2, round="record_r200_rep1")
        N.add("XtwentythreeWTwoOrdTwoFirstGrow", int(ov1.grow_o2), "int", "x23_rounds (orderer2 blocks in the first overload)")
        N.add("XtwentythreeWTwoOrdOthersFirstGrow", int(min(ov1.grow_o1, ov1.grow_o3, ov1.grow_o4)), "int", "x23_rounds (other orderers, min)")
        later = w2[w2.index > ov1.name]
        N.add("XtwentythreeWTwoOrdTwoLaterGrow", int(later.grow_o2.max()), "int", "x23_rounds (orderer2, max growth in any later round)")
        for o, ow in (("orderer", "One"), ("orderer2", "Two"), ("orderer3", "Three"), ("orderer4", "Four")):
            N.add(macro("XtwentythreeWTwoView", ow), int(one(x23v, arm="W2", orderer=o).last_view), "int", "x23_views (last view started)")
        N.add("XtwentythreeCViewMax", int(x23v[x23v.arm == "C"].last_view.max()), "int", "x23_views (arm C)")
        N.add("XtwentythreeCap", 50, "int", "preregistration X23 (admission cap, tx/s)")
    # ---- design constants quoted in text
    s8 = next(r for r in sig["rows"] if r["eps_target"] == 8.0)
    N.add("DpSigmaEpsEight", s8["sigma"], "kib", "dp_sigma_table")
    N.add("DpClip", sig["clip"], "kib", "dp_sigma_table")
    return N


def main() -> int:
    N = build()
    lines = ["% Generated by tools/export_numbers.py from results/v2/tables. Do not edit by hand.", ""]
    for k, (v, src) in N.rows.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}% {src}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(N.rows)} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
