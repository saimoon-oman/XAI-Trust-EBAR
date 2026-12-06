"""Python client for the EBAR chaincode through the Node fabric-gateway bridge (gateway.js), P05.5.

    with FabricEbar() as fab:
        fab.register_cfg(cfg)            # submitted as Org2 (regulator)
        fab.register_model(entry)        # submitted as Org1, endorsed 2-of-3
        res = fab.record(record)         # Org1; returns dict with ok, code, submit_ms, commit_ms, total_ms
        view = fab.registry_view(model_ids, cfg_ids)
        recs = fab.history(uav_id)
"""
from __future__ import annotations

import itertools
import json
import subprocess
from pathlib import Path

from chain.mock_ledger_v2 import RegistryView

HERE = Path(__file__).resolve().parent


class FabricEbar:
    def __init__(self, channel: str = "ebarchannel", cc: str = "ebar"):
        env = dict(__import__("os").environ, CHANNEL=channel, CC=cc)
        self.p = subprocess.Popen(["node", str(HERE / "gateway.js")], cwd=HERE, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self._ids = itertools.count(1)

    def _call(self, op: str, fn: str, args: list, org: str) -> dict:
        cmd = {"id": next(self._ids), "op": op, "org": org, "fn": fn, "args": [str(a) for a in args]}
        self.p.stdin.write(json.dumps(cmd) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("gateway exited: " + self.p.stderr.read()[-2000:])
        return json.loads(line)

    def submit(self, fn, *args, org="org1"):
        return self._call("submit", fn, list(args), org)

    def evaluate(self, fn, *args, org="org3"):
        return self._call("evaluate", fn, list(args), org)

    def register_cfg(self, cfg: dict, org="org2"):
        return self.submit("RegisterExplainerConfig", json.dumps(cfg, sort_keys=True), org=org)

    def register_model(self, entry: dict, org="org1"):
        return self.submit("RegisterModel", json.dumps(entry, sort_keys=True), org=org)

    def record(self, record: dict, org="org1"):
        return self.submit("RecordDecision", json.dumps(record, sort_keys=True), org=org)

    def history(self, uav_id: str) -> list[dict]:
        r = self.evaluate("GetHistory", uav_id)
        if not r["ok"]:
            raise RuntimeError(r)
        return json.loads(r["result"])

    def registry_view(self, model_ids, cfg_ids) -> RegistryView:
        models, cfgs = {}, {}
        for m in model_ids:
            r = self.evaluate("GetModel", m)
            if r["ok"]:
                models[m] = json.loads(r["result"])
        for c in cfg_ids:
            r = self.evaluate("GetConfig", c)
            if r["ok"]:
                cfgs[c] = json.loads(r["result"])
        return RegistryView(models=models, cfgs=cfgs)

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
