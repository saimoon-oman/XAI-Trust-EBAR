"""Write the Caliper network + benchmark configs for one E7 mode (P09.1).

    python make_bench.py <mode: record|batch> <out_dir> [--rates 10 25 50 100 150 200] [--reps 3] [--main 60] [--warm 10]
Rounds: for rep in 1..reps, for rate in rates: a warm-up round (warm s) and a measured round (main s), fixed-rate,
1 Caliper worker. Labels: <mode>_r<rate>_rep<k> (measured) and warm_<mode>_r<rate>_rep<k>.
"""
import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TN = Path(os.environ.get("TN", Path.home() / "fabric3/fabric-samples/test-network"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "batch", "plain", "signed"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--rates", type=int, nargs="+", default=[10, 25, 50, 100, 150, 200])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--main", type=int, default=60)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--rep-start", type=int, default=1, help="first repetition label (X7 launches one round per call)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    org1 = TN / "organizations/peerOrganizations/org1.example.com"
    msp = org1 / "users/User1@org1.example.com/msp"
    key = next((msp / "keystore").iterdir())
    cert = next((msp / "signcerts").iterdir())
    (a.out / "networkconfig.yaml").write_text(f"""name: Fabric
version: "2.0.0"
caliper:
  blockchain: fabric
  sutOptions:
    mutualTls: false
channels:
  - channelName: ebarchannel
    contracts:
      - id: ebar
organizations:
  - mspid: Org1MSP
    identities:
      certificates:
        - name: 'User1'
          clientPrivateKey:
            path: {key}
          clientSignedCert:
            path: {cert}
    connectionProfile:
      path: {org1 / 'connection-org1.json'}
      discover: true
""")
    module = {"record": "recordDecision.js", "batch": "anchorBatch.js", "plain": "anchorPlain.js", "signed": "signedDecision.js"}[a.mode]
    rounds = []
    for rep in range(a.rep_start, a.rep_start + a.reps):
        for r in a.rates:
            for label, dur in ((f"warm_{a.mode}_r{r}_rep{rep}", a.warm), (f"{a.mode}_r{r}_rep{rep}", a.main)):
                rounds.append(f"""    - label: {label}
      txDuration: {dur}
      rateControl:
        type: fixed-rate
        opts:
          tps: {r}
      workload:
        module: {HERE / 'workload' / module}
        arguments:
          label: {label}
          tps: {r}
          batch: 32
          outDir: {a.out / 'lat'}
          setup: {a.out.parent / 'setup.json'}""")
    (a.out / "bench.yaml").write_text("test:\n  name: e7-" + a.mode + "\n  workers:\n    number: 1\n  rounds:\n" + "\n".join(rounds) + "\n")
    print(a.out / "bench.yaml", len(rounds), "rounds")


if __name__ == "__main__":
    main()
