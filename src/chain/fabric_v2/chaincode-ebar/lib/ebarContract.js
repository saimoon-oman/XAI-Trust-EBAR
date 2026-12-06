'use strict';
// EBAR chaincode (P05.3). Mirrors src/chain/mock_ledger_v2.py check-for-check (same reject codes).
// Endorsement: chaincode-level policy OutOf(2, Org1, Org2, Org3) (set with -ccep at deploy time).
// Creator checks inside the chaincode: RegisterExplainerConfig only from Org2MSP (regulator),
// RecordDecision / AnchorBatch / CommitDispatch / AnchorPlain only from Org1MSP (operator).
// RegisterDevices (X14) only from Org2MSP: the regulator enrols each UAV's Ed25519 public key.
const crypto = require('crypto');
const { Contract } = require('fabric-contract-api');
const schema = require('./ebar_record.schema.json');
const { htag, verifyInclusion } = require('./canon');

const DELTA_MS = 30000;
const DECISION_INTERVAL_MS = 20000; // P5 dispatch rule, mirrors src/audit/dispatch.py
const ID64 = /^[A-Za-z0-9_-]{1,64}$/;
const DISPATCH_FIELDS = ['missionId', 'uavId', 'startMs', 'endMs', 'count'];
const HEX64 = /^[0-9a-f]{64}$/;
const HEX128 = /^[0-9a-f]{128}$/;
const ED25519_SPKI = Buffer.from('302a300506032b6570032100', 'hex'); // DER prefix of a raw 32-byte Ed25519 public key

// X14: true iff sigDev is the UAV's Ed25519 signature over htag('dev', {uavId, ctr, tsClient, hWin}).
// Mirrors src/audit/device.py. Deterministic, so all endorsing peers agree.
function deviceSigOk(r, pubHex) {
    if (!HEX128.test(r.sigDev) || !HEX64.test(pubHex)) return false;
    const msg = Buffer.from(htag('dev', { uavId: r.uavId, ctr: r.ctr, tsClient: r.tsClient, hWin: r.hWin }), 'ascii');
    try {
        const key = crypto.createPublicKey({ key: Buffer.concat([ED25519_SPKI, Buffer.from(pubHex, 'hex')]), format: 'der', type: 'spki' });
        return crypto.verify(null, msg, key, Buffer.from(r.sigDev, 'hex'));
    } catch (err) {
        return false;
    }
}

function reject(code, detail) {
    throw new Error(detail ? `${code}: ${detail}` : code);
}

function txMs(ctx) {
    const ts = ctx.stub.getTxTimestamp();
    const secs = typeof ts.seconds === 'object' && ts.seconds !== null ? ts.seconds.toNumber() : Number(ts.seconds);
    return secs * 1000 + Math.floor((ts.nanos || 0) / 1e6);
}

function validateRecord(r) {
    if (typeof r !== 'object' || r === null || Array.isArray(r)) reject('SCHEMA', 'record must be an object');
    for (const k of schema.required) if (!(k in r)) reject('SCHEMA', `missing ${k}`);
    for (const k of Object.keys(r)) if (!(k in schema.properties)) reject('SCHEMA', `unexpected field ${k}`);
    const P = schema.properties;
    if (r.v !== 2) reject('SCHEMA', 'v must be 2');
    if (typeof r.uavId !== 'string' || !new RegExp(P.uavId.pattern).test(r.uavId)) reject('SCHEMA', 'uavId');
    for (const k of ['ctr', 'tsClient', 'p_q', 'round']) if (!Number.isSafeInteger(r[k])) reject('SCHEMA', `${k} must be an integer`);
    if (r.ctr < 1) reject('SCHEMA', 'ctr >= 1');
    if (r.round < 0) reject('SCHEMA', 'round >= 0');
    if (r.p_q < 0 || r.p_q > 1000000) reject('SCHEMA', 'p_q out of [0, 1e6]');
    if (!P.aggId.enum.includes(r.aggId)) reject('SCHEMA', 'aggId');
    for (const k of ['hWin', 'modelId', 'cfgId', 'hBg', 'hPhi', 'hCtx', 'casPtr']) {
        if (typeof r[k] !== 'string' || !HEX64.test(r[k])) reject('SCHEMA', `${k} must be a sha256 hex digest`);
    }
    if ('sigDev' in r && (typeof r.sigDev !== 'string' || !HEX128.test(r.sigDev))) reject('SCHEMA', 'sigDev must be 128 hex characters');
}

async function getJson(ctx, key) {
    const b = await ctx.stub.getState(key);
    return b && b.length ? JSON.parse(b.toString()) : null;
}

async function putJson(ctx, key, obj) {
    await ctx.stub.putState(key, Buffer.from(JSON.stringify(obj)));
}

class EbarContract extends Contract {
    constructor() { super('ebar'); }

    async RegisterModel(ctx, entryJson) {
        const e = JSON.parse(entryJson);
        if (e.modelId !== e.hTheta || !HEX64.test(e.modelId)) reject('SCHEMA', 'modelId must equal hTheta');
        if (await getJson(ctx, `model:${e.modelId}`)) reject('DUPLICATE', 'model already registered');
        const prev = await getJson(ctx, 'activeModel');
        if (prev) {
            const p = await getJson(ctx, `model:${prev.modelId}`);
            p.active = false;
            await putJson(ctx, `model:${prev.modelId}`, p);
        }
        await putJson(ctx, `model:${e.modelId}`, Object.assign({}, e, { active: true }));
        await putJson(ctx, 'activeModel', { modelId: e.modelId });
        return e.modelId;
    }

    async RegisterExplainerConfig(ctx, cfgJson) {
        if (ctx.clientIdentity.getMSPID() !== 'Org2MSP') reject('MSP', 'only the regulator (Org2MSP) may register explainer configs');
        const cfg = JSON.parse(cfgJson);
        const cfgId = htag('cfg', cfg);
        if (await getJson(ctx, `cfg:${cfgId}`)) reject('DUPLICATE', 'config already registered');
        await putJson(ctx, `cfg:${cfgId}`, cfg);
        return cfgId;
    }

    // X14: enrol UAV public keys, all-or-nothing. No re-enrolment (key rotation is out of scope).
    async RegisterDevices(ctx, entriesJson) {
        if (ctx.clientIdentity.getMSPID() !== 'Org2MSP') reject('MSP', 'only the regulator (Org2MSP) may enrol device keys');
        let es;
        try { es = JSON.parse(entriesJson); } catch (err) { reject('SCHEMA', 'not JSON'); }
        if (!Array.isArray(es) || es.length === 0) reject('SCHEMA', 'entries must be a non-empty list');
        const seen = new Set();
        for (const e of es) {
            if (typeof e !== 'object' || e === null || Array.isArray(e) || Object.keys(e).sort().join(',') !== 'pubKey,uavId') {
                reject('SCHEMA', 'entry fields must be exactly pubKey,uavId');
            }
            if (typeof e.uavId !== 'string' || !ID64.test(e.uavId)) reject('SCHEMA', 'uavId');
            if (typeof e.pubKey !== 'string' || !HEX64.test(e.pubKey)) reject('SCHEMA', 'pubKey must be 64 hex characters');
            if (seen.has(e.uavId) || await getJson(ctx, `dev:${e.uavId}`)) reject('DUPLICATE', `device ${e.uavId} already enrolled`);
            // Added after the X14 runs (prereg Deviations): enrol before the UAV's first per-record decision, so RAP can
            // require a signature on every record of an enrolled UAV without rejecting honest earlier records.
            if (await getJson(ctx, `lastctr:${e.uavId}`)) reject('ALREADY_ACTIVE', `${e.uavId} has decisions, enrol keys before the first one`);
            seen.add(e.uavId);
        }
        const now = txMs(ctx);
        for (const e of es) await putJson(ctx, `dev:${e.uavId}`, { pubKey: e.pubKey, txTs: now });
        return String(es.length);
    }

    async GetDevice(ctx, uavId) {
        const d = await getJson(ctx, `dev:${uavId}`);
        if (!d) reject('NOT_FOUND');
        return JSON.stringify(d);
    }

    async RecordDecision(ctx, ebarJson) {
        if (ctx.clientIdentity.getMSPID() !== 'Org1MSP') reject('MSP', 'decisions are submitted by the operator (Org1MSP)');
        let r;
        try { r = JSON.parse(ebarJson); } catch (err) { reject('SCHEMA', 'not JSON'); }
        validateRecord(r);
        const m = await getJson(ctx, `model:${r.modelId}`);
        if (!m) reject('UNREGISTERED_MODEL');
        if (!m.active) reject('INACTIVE_MODEL');
        if (m.round !== r.round || m.aggId !== r.aggId) reject('MODEL_MISMATCH');
        const cfg = await getJson(ctx, `cfg:${r.cfgId}`);
        if (!cfg) reject('UNREGISTERED_CFG');
        const now = txMs(ctx);
        if (!(cfg.validFrom <= now && now <= cfg.validTo)) reject('CFG_EXPIRED');
        if (cfg.hBg !== r.hBg) reject('HBG_MISMATCH');
        const last = (await getJson(ctx, `lastctr:${r.uavId}`)) || 0;
        if (r.ctr !== last + 1) reject('BAD_COUNTER', `expected ${last + 1}, got ${r.ctr}`);
        if (Math.abs(r.tsClient - now) > DELTA_MS) reject('TS_SKEW');
        if (htag('ctx', { modelId: r.modelId, cfgId: r.cfgId, hWin: r.hWin, p_q: r.p_q }) !== r.hCtx) reject('BAD_HCTX');
        const dev = await getJson(ctx, `dev:${r.uavId}`); // X14
        if (dev && !('sigDev' in r)) reject('SIG_MISSING', "the UAV's key is enrolled");
        if (!dev && 'sigDev' in r) reject('UNREGISTERED_DEVICE', "sigDev given but the UAV's key is not enrolled");
        if (dev && !deviceSigOk(r, dev.pubKey)) reject('BAD_SIG');
        const key = ctx.stub.createCompositeKey('ebar', [r.uavId, String(r.ctr).padStart(10, '0')]);
        await ctx.stub.putState(key, Buffer.from(ebarJson));
        await putJson(ctx, `lastctr:${r.uavId}`, r.ctr);
        ctx.stub.setEvent('DecisionRecorded', Buffer.from(JSON.stringify({ uavId: r.uavId, ctr: r.ctr, casPtr: r.casPtr })));
        return key;
    }

    async AnchorBatch(ctx, batchId, merkleRoot, count, firstCtr, lastCtr, uavId) {
        if (ctx.clientIdentity.getMSPID() !== 'Org1MSP') reject('MSP', 'batches are anchored by the operator (Org1MSP)');
        if (!HEX64.test(merkleRoot)) reject('SCHEMA', 'merkleRoot');
        if (await getJson(ctx, `batch:${batchId}`)) reject('DUPLICATE', 'batch exists');
        const a = { merkleRoot, count: parseInt(count, 10), firstCtr: parseInt(firstCtr, 10), lastCtr: parseInt(lastCtr, 10), uavId, txTs: txMs(ctx) };
        if (a.lastCtr - a.firstCtr + 1 !== a.count) reject('SCHEMA', 'count must equal lastCtr - firstCtr + 1');
        await putJson(ctx, `batch:${batchId}`, a);
        ctx.stub.setEvent('BatchAnchored', Buffer.from(JSON.stringify({ batchId, count: a.count })));
        return batchId;
    }

    async GetDecision(ctx, uavId, ctr) {
        const b = await ctx.stub.getState(ctx.stub.createCompositeKey('ebar', [uavId, String(parseInt(ctr, 10)).padStart(10, '0')]));
        if (!b || !b.length) reject('NOT_FOUND');
        return b.toString();
    }

    async GetHistory(ctx, uavId) {
        const it = await ctx.stub.getStateByPartialCompositeKey('ebar', [uavId]);
        const out = [];
        for (let res = await it.next(); !res.done; res = await it.next()) out.push(JSON.parse(res.value.value.toString()));
        await it.close();
        return JSON.stringify(out);
    }

    async GetModel(ctx, modelId) {
        const m = await getJson(ctx, `model:${modelId}`);
        if (!m) reject('NOT_FOUND');
        return JSON.stringify(m);
    }

    async GetConfig(ctx, cfgId) {
        const c = await getJson(ctx, `cfg:${cfgId}`);
        if (!c) reject('NOT_FOUND');
        return JSON.stringify(c);
    }

    async VerifyInclusion(ctx, batchId, leafHash, proofJson) {
        const a = await getJson(ctx, `batch:${batchId}`);
        if (!a) reject('NOT_FOUND');
        return JSON.stringify(verifyInclusion(leafHash, JSON.parse(proofJson), a.merkleRoot));
    }

    // ---- P5 dispatch manifest (2026-12-04). Rules and order mirror src/audit/dispatch.py + mock_ledger_v2.commit_dispatch.
    async CommitDispatch(ctx, dispatchJson) {
        if (ctx.clientIdentity.getMSPID() !== 'Org1MSP') reject('MSP', 'dispatches are committed by the operator (Org1MSP)');
        let d;
        try { d = JSON.parse(dispatchJson); } catch (err) { reject('SCHEMA', 'not JSON'); }
        if (typeof d !== 'object' || d === null || Array.isArray(d)) reject('SCHEMA', 'dispatch must be an object');
        const keys = Object.keys(d).sort();
        if (keys.join(',') !== [...DISPATCH_FIELDS].sort().join(',')) reject('SCHEMA', 'fields must be exactly ' + DISPATCH_FIELDS.join(','));
        for (const k of ['missionId', 'uavId']) if (typeof d[k] !== 'string' || !ID64.test(d[k])) reject('SCHEMA', k);
        for (const k of ['startMs', 'endMs', 'count']) if (!Number.isSafeInteger(d[k])) reject('SCHEMA', `${k} must be an integer`);
        if (d.count < 1) reject('SCHEMA', 'count >= 1');
        if (d.endMs <= d.startMs) reject('SCHEMA', 'endMs > startMs');
        if (await getJson(ctx, `dispatch:${d.missionId}`)) reject('DUPLICATE', 'mission already dispatched');
        const now = txMs(ctx);
        if (d.startMs < now - DELTA_MS) reject('LATE_DISPATCH', 'the dispatch must be committed before the mission starts');
        const minCount = Math.floor((d.endMs - d.startMs) / DECISION_INTERVAL_MS);
        if (d.count < minCount) reject('COUNT_TOO_LOW', `count must be >= ${minCount} for this window`);
        const it = await ctx.stub.getStateByPartialCompositeKey('dsp', [d.uavId]);
        for (let res = await it.next(); !res.done; res = await it.next()) {
            const o = JSON.parse(res.value.value.toString());
            if (d.startMs < o.endMs && o.startMs < d.endMs) { await it.close(); reject('OVERLAP', `overlaps mission ${o.missionId}`); }
        }
        await it.close();
        const entry = Object.assign({}, d, { txTs: now });
        await putJson(ctx, `dispatch:${d.missionId}`, entry);
        await ctx.stub.putState(ctx.stub.createCompositeKey('dsp', [d.uavId, d.missionId]), Buffer.from(JSON.stringify(entry)));
        ctx.stub.setEvent('MissionDispatched', Buffer.from(JSON.stringify({ missionId: d.missionId, uavId: d.uavId, count: d.count })));
        return d.missionId;
    }

    async GetDispatch(ctx, missionId) {
        const d = await getJson(ctx, `dispatch:${missionId}`);
        if (!d) reject('NOT_FOUND');
        return JSON.stringify(d);
    }

    // Counts the UAV's committed per-record EBARs whose tsClient lies in the mission window (omission evidence, P5).
    async CheckMission(ctx, missionId) {
        const d = await getJson(ctx, `dispatch:${missionId}`);
        if (!d) reject('NOT_FOUND');
        const it = await ctx.stub.getStateByPartialCompositeKey('ebar', [d.uavId]);
        let present = 0;
        for (let res = await it.next(); !res.done; res = await it.next()) {
            const r = JSON.parse(res.value.value.toString());
            if (r.tsClient >= d.startMs && r.tsClient <= d.endMs) present += 1;
        }
        await it.close();
        return JSON.stringify({ expected: d.count, present, shortfall: Math.max(0, d.count - present) });
    }

    // ---- Baseline for X7 (cost of EBAR over plain anchoring): score + explanation hash in one transaction, as in the
    // CSDE version and Wang (2026). No registries, no counter, no context hash. Not part of the EBAR security argument.
    async AnchorPlain(ctx, uavId, ctr, pQ, hPhi) {
        if (ctx.clientIdentity.getMSPID() !== 'Org1MSP') reject('MSP', 'plain anchors are submitted by the operator (Org1MSP)');
        if (typeof uavId !== 'string' || !ID64.test(uavId)) reject('SCHEMA', 'uavId');
        const c = parseInt(ctr, 10);
        const p = parseInt(pQ, 10);
        if (!Number.isSafeInteger(c) || c < 1) reject('SCHEMA', 'ctr');
        if (!Number.isSafeInteger(p) || p < 0 || p > 1000000) reject('SCHEMA', 'p_q');
        if (!HEX64.test(hPhi)) reject('SCHEMA', 'hPhi');
        const key = ctx.stub.createCompositeKey('plain', [uavId, String(c).padStart(10, '0')]);
        await ctx.stub.putState(key, Buffer.from(JSON.stringify({ uavId, ctr: c, p_q: p, hPhi, txTs: txMs(ctx) })));
        return key;
    }
}

module.exports = EbarContract;
