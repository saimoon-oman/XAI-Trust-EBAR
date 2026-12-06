'use strict';
// Shared E7 workload logic (P09.1/P09.2). Records are built at send time (tsClient = now, so TS_SKEW passes)
// against the model/explainer config registered by setup_registry.py (setup.json). Each worker uses its own
// disjoint uavIds (prefix = run label + worker), round-robin over a pool large enough that one UAV's
// consecutive records are >= 20 s apart; a UAV whose record failed is replaced by a fresh one so one failure
// never cascades into BAD_COUNTER. Every transaction's submit->commit latency (the connector waits for the
// commit status) is measured here and written to <outDir>/<label>.w<k>.lat.jsonl (Caliper reports only avg/min/max).
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { WorkloadModuleBase } = require('@hyperledger/caliper-core');
const { htag } = require('../../chaincode-ebar/lib/canon');

const rhex = () => crypto.randomBytes(32).toString('hex');

class EbarWorkload extends WorkloadModuleBase {
    async initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext) {
        await super.initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext);
        this.args = roundArguments;
        this.setup = JSON.parse(fs.readFileSync(roundArguments.setup, 'utf8'));
        this.prefix = `${roundArguments.label}-w${workerIndex}`.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 48);
        this.poolSize = Math.max(100, Math.ceil((roundArguments.tps || 50) * 20));
        this.next = 0;
        this.fresh = 0;
        this.slots = Array.from({ length: this.poolSize }, (_, i) => ({ uav: `${this.prefix}-u${i}`, ctr: 0 }));
        this.lat = [];
        this.i = 0;
    }

    slot() {
        const s = this.slots[this.next];
        this.next = (this.next + 1) % this.poolSize;
        return s;
    }

    async send(fn, args) {
        const t0 = Date.now();
        let st;
        try {
            st = await this.sutAdapter.sendRequests({ contractId: 'ebar', contractFunction: fn, contractArguments: args,
                invokerIdentity: 'User1', invokerMspId: 'Org1MSP', readOnly: false });
        } catch (e) {
            this.lat.push({ t: t0, ms: Date.now() - t0, ok: false, err: String(e.message || e).slice(0, 200) });
            return false;
        }
        const ok = st.GetStatus() === 'success';
        const err = ok ? undefined : JSON.stringify(st.GetErrMsg() || '').slice(0, 300);
        this.lat.push({ t: t0, ms: Date.now() - t0, ok, err });
        return ok;
    }

    async cleanupWorkloadModule() {
        fs.mkdirSync(this.args.outDir, { recursive: true });
        fs.writeFileSync(path.join(this.args.outDir, `${this.args.label}.w${this.workerIndex}.lat.jsonl`),
            this.lat.map((x) => JSON.stringify(x)).join('\n') + '\n');
    }
}

class RecordDecision extends EbarWorkload {
    async submitTransaction() {
        const s = this.slot();
        const S = this.setup;
        const ctr = s.ctr + 1;
        s.ctr = ctr;
        const hWin = rhex();
        const pq = crypto.randomInt(0, 1000001);
        const rec = { v: 2, uavId: s.uav, ctr, tsClient: Date.now(), p_q: pq, hWin, modelId: S.modelId, round: S.round,
            aggId: S.aggId, cfgId: S.cfgId, hBg: S.hBg, hPhi: rhex(), casPtr: rhex(),
            hCtx: htag('ctx', { modelId: S.modelId, cfgId: S.cfgId, hWin, p_q: pq }) };
        const keys = Object.keys(rec).sort();
        const json = JSON.stringify(rec, keys);
        const ok = await this.send('RecordDecision', [json]);
        if (!ok) { // retire this UAV: its counter state is now unknown
            s.uav = `${this.prefix}-f${this.fresh++}`;
            s.ctr = 0;
        }
    }
}

class AnchorBatch extends EbarWorkload {
    async submitTransaction() {
        const s = this.slot();
        const B = this.args.batch || 32;
        const first = s.ctr + 1;
        s.ctr += B;
        const id = `${this.prefix}-b${this.i++}`;
        await this.send('AnchorBatch', [id, rhex(), String(B), String(first), String(s.ctr), s.uav]);
    }
}

// X7 baseline (2026-12-04): score + explanation hash in one transaction (CSDE version / Wang 2026), same UAV pool and rate.
class AnchorPlain extends EbarWorkload {
    async submitTransaction() {
        const s = this.slot();
        s.ctr += 1;
        await this.send('AnchorPlain', [s.uav, String(s.ctr), String(crypto.randomInt(0, 1000001)), rhex()]);
    }
}

// X14 (2026-12-05): as RecordDecision, plus the UAV's Ed25519 signature sigDev over htag('dev', {uavId, ctr, tsClient,
// hWin}). Keys are derived from the UAV id exactly as src/audit/device.py derived_key (seed = sha256("x14dev|" + uavId));
// tools/x14_enrol.py enrols the same ids before the launch. The signature is computed inside the timed send path's
// caller, i.e. before t0 of send(), as on the UAV.
const PKCS8_ED25519 = Buffer.from('302e020100300506032b657004220420', 'hex');
function derivedKey(uavId) {
    const seed = crypto.createHash('sha256').update('x14dev|' + uavId).digest();
    return crypto.createPrivateKey({ key: Buffer.concat([PKCS8_ED25519, seed]), format: 'der', type: 'pkcs8' });
}

class SignedDecision extends EbarWorkload {
    async submitTransaction() {
        const s = this.slot();
        const S = this.setup;
        if (!s.key) s.key = derivedKey(s.uav);
        const ctr = s.ctr + 1;
        s.ctr = ctr;
        const hWin = rhex();
        const pq = crypto.randomInt(0, 1000001);
        const rec = { v: 2, uavId: s.uav, ctr, tsClient: Date.now(), p_q: pq, hWin, modelId: S.modelId, round: S.round,
            aggId: S.aggId, cfgId: S.cfgId, hBg: S.hBg, hPhi: rhex(), casPtr: rhex(),
            hCtx: htag('ctx', { modelId: S.modelId, cfgId: S.cfgId, hWin, p_q: pq }) };
        const msg = Buffer.from(htag('dev', { uavId: rec.uavId, ctr, tsClient: rec.tsClient, hWin }), 'ascii');
        rec.sigDev = crypto.sign(null, msg, s.key).toString('hex');
        const keys = Object.keys(rec).sort();
        const ok = await this.send('RecordDecision', [JSON.stringify(rec, keys)]);
        if (!ok) {
            s.uav = `${this.prefix}-f${this.fresh++}`;
            s.ctr = 0;
            s.key = null;
        }
    }
}

module.exports = { RecordDecision, AnchorBatch, AnchorPlain, SignedDecision, derivedKey };
