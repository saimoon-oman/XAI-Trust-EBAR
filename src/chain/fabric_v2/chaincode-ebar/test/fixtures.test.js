'use strict';
// Runs the shared fixture set (tests/fixtures/ebar_cases, expected verdicts from the Python oracle
// src/chain/mock_ledger_v2.py) through the real chaincode with an in-memory stub. P05 acceptance:
// chaincode and mock-ledger-v2 agree on 100% of the fixtures.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const EbarContract = require('../lib/ebarContract');
const { htag, verifyInclusion } = require('../lib/canon');

const FIX = path.resolve(__dirname, '../../../../../tests/fixtures/ebar_cases');

class MockStub {
    constructor() { this.state = new Map(); this.events = []; this.txMs = 0; }
    async getState(k) { return this.state.has(k) ? Buffer.from(this.state.get(k)) : Buffer.alloc(0); }
    async putState(k, v) { this.state.set(k, Buffer.from(v)); }
    createCompositeKey(type, attrs) { return '\u0000' + type + '\u0000' + attrs.map((a) => a + '\u0000').join(''); }
    async getStateByPartialCompositeKey(type, attrs) {
        const prefix = this.createCompositeKey(type, attrs);
        const keys = [...this.state.keys()].filter((k) => k.startsWith(prefix)).sort();
        let i = 0;
        const self = this;
        return { async next() { return i < keys.length ? { done: false, value: { key: keys[i], value: self.state.get(keys[i++]) } } : { done: true }; }, async close() {} };
    }
    getTxTimestamp() { return { seconds: Math.floor(this.txMs / 1000), nanos: (this.txMs % 1000) * 1e6 }; }
    setEvent(name, payload) { this.events.push([name, payload.toString()]); }
}

function ctxFor(stub, msp) { return { stub, clientIdentity: { getMSPID: () => msp } }; }

async function runOp(cc, stub, op) {
    stub.txMs = op.tx_ts_ms;
    const ctx = ctxFor(stub, op.creator);
    try {
        if (op.fn === 'RegisterModel') await cc.RegisterModel(ctx, JSON.stringify(op.arg));
        else if (op.fn === 'RegisterExplainerConfig') await cc.RegisterExplainerConfig(ctx, JSON.stringify(op.arg));
        else if (op.fn === 'RecordDecision') await cc.RecordDecision(ctx, JSON.stringify(op.arg));
        else if (op.fn === 'RegisterDevices') await cc.RegisterDevices(ctx, JSON.stringify(op.arg));
        else if (op.fn === 'CommitDispatch') await cc.CommitDispatch(ctx, JSON.stringify(op.arg));
        else throw new Error(`unknown fn ${op.fn}`);
        return 'OK';
    } catch (e) {
        return e.message.split(':')[0];
    }
}

const files = fs.readdirSync(FIX).filter((f) => f.endsWith('.json')).sort();
test('fixture set is present', () => assert.ok(files.length >= 20, `found ${files.length} fixtures`));

for (const f of files) {
    const c = JSON.parse(fs.readFileSync(path.join(FIX, f)));
    test(`fixture ${c.name} -> ${c.expected}`, async () => {
        const cc = new EbarContract();
        const stub = new MockStub();
        for (const s of c.setup) assert.strictEqual(await runOp(cc, stub, s), 'OK', `setup ${s.fn}`);
        assert.strictEqual(await runOp(cc, stub, c.op), c.expected);
    });
}

test('cfgId computed in chaincode equals the Python htag (cross-language canonicalisation)', async () => {
    const c = JSON.parse(fs.readFileSync(path.join(FIX, files.find((f) => f.includes('ok_first_record')))));
    const cfgOp = c.setup.find((s) => s.fn === 'RegisterExplainerConfig');
    assert.strictEqual(htag('cfg', cfgOp.arg), c.op.arg.cfgId);
    const r = c.op.arg;
    assert.strictEqual(htag('ctx', { modelId: r.modelId, cfgId: r.cfgId, hWin: r.hWin, p_q: r.p_q }), r.hCtx);
});

test('history, events and getters after two decisions', async () => {
    const c = JSON.parse(fs.readFileSync(path.join(FIX, files.find((f) => f.includes('ok_second_record')))));
    const cc = new EbarContract();
    const stub = new MockStub();
    for (const s of c.setup) await runOp(cc, stub, s);
    await runOp(cc, stub, c.op);
    const hist = JSON.parse(await cc.GetHistory(ctxFor(stub, 'Org3MSP'), c.op.arg.uavId));
    assert.deepStrictEqual(hist.map((r) => r.ctr), [1, 2]);
    assert.strictEqual(stub.events.filter(([n]) => n === 'DecisionRecorded').length, 2);
    const got = JSON.parse(await cc.GetDecision(ctxFor(stub, 'Org3MSP'), c.op.arg.uavId, '2'));
    assert.strictEqual(got.casPtr, c.op.arg.casPtr);
    const m = JSON.parse(await cc.GetModel(ctxFor(stub, 'Org3MSP'), c.op.arg.modelId));
    assert.strictEqual(m.active, true);
});

test('AnchorBatch + VerifyInclusion use the same Merkle rules as src/audit/merkle.py', async () => {
    const crypto = require('crypto');
    const leaf = (h) => crypto.createHash('sha256').update(Buffer.concat([Buffer.from([0]), Buffer.from(h, 'hex')])).digest();
    const node = (l, r) => crypto.createHash('sha256').update(Buffer.concat([Buffer.from([1]), l, r])).digest();
    const hs = [0, 1, 2].map((i) => crypto.createHash('sha256').update(Buffer.from([i])).digest('hex'));
    const l = hs.map(leaf);
    const n01 = node(l[0], l[1]);
    const n22 = node(l[2], l[2]);
    const root = node(n01, n22).toString('hex');
    const proof2 = [[l[2].toString('hex'), 'R'], [n01.toString('hex'), 'L']];
    assert.ok(verifyInclusion(hs[2], proof2, root));
    assert.ok(!verifyInclusion(hs[1], proof2, root));
    const cc = new EbarContract();
    const stub = new MockStub();
    stub.txMs = 1;
    await cc.AnchorBatch(ctxFor(stub, 'Org1MSP'), 'b1', root, '3', '1', '3', 'uav-7');
    assert.strictEqual(await cc.VerifyInclusion(ctxFor(stub, 'Org3MSP'), 'b1', hs[2], JSON.stringify(proof2)), 'true');
    await assert.rejects(cc.AnchorBatch(ctxFor(stub, 'Org2MSP'), 'b2', root, '3', '1', '3', 'uav-7'), /MSP/);
});

test('CheckMission counts records in the window: tail omission shows as a shortfall (P5)', async () => {
    const c = JSON.parse(fs.readFileSync(path.join(FIX, files.find((f) => f.includes('ok_second_record')))));
    const cc = new EbarContract();
    const stub = new MockStub();
    for (const s of c.setup) await runOp(cc, stub, s); // config, model, record ctr=1
    const r1 = c.setup.find((s) => s.fn === 'RecordDecision').arg;
    stub.txMs = r1.tsClient - 1000;
    // window covers ctr 1 and 2 (tsClient T0+1000, T0+2000); the operator planned 3 decisions
    const d = { missionId: 'm-9', uavId: r1.uavId, startMs: r1.tsClient - 500, endMs: r1.tsClient + 1500, count: 3 };
    await cc.CommitDispatch(ctxFor(stub, 'Org1MSP'), JSON.stringify(d));
    assert.deepStrictEqual(JSON.parse(await cc.CheckMission(ctxFor(stub, 'Org3MSP'), 'm-9')), { expected: 3, present: 1, shortfall: 2 });
    await runOp(cc, stub, c.op); // record ctr=2
    assert.deepStrictEqual(JSON.parse(await cc.CheckMission(ctxFor(stub, 'Org3MSP'), 'm-9')), { expected: 3, present: 2, shortfall: 1 });
    assert.strictEqual(JSON.parse(await cc.GetDispatch(ctxFor(stub, 'Org2MSP'), 'm-9')).count, 3);
    await assert.rejects(cc.CheckMission(ctxFor(stub, 'Org3MSP'), 'nope'), /NOT_FOUND/);
});

test('AnchorPlain (X7 baseline) stores score + explanation hash and checks creator and schema', async () => {
    const cc = new EbarContract();
    const stub = new MockStub();
    stub.txMs = 5;
    const h = 'a'.repeat(64);
    await cc.AnchorPlain(ctxFor(stub, 'Org1MSP'), 'uav-1', '1', '123456', h);
    const k = stub.createCompositeKey('plain', ['uav-1', '0000000001']);
    assert.deepStrictEqual(JSON.parse(stub.state.get(k).toString()), { uavId: 'uav-1', ctr: 1, p_q: 123456, hPhi: h, txTs: 5 });
    await assert.rejects(cc.AnchorPlain(ctxFor(stub, 'Org2MSP'), 'uav-1', '2', '1', h), /MSP/);
    await assert.rejects(cc.AnchorPlain(ctxFor(stub, 'Org1MSP'), 'uav-1', '2', '1000001', h), /SCHEMA/);
    await assert.rejects(cc.AnchorPlain(ctxFor(stub, 'Org1MSP'), 'uav-1', '2', '1', 'zz'), /SCHEMA/);
});
