'use strict';
// fabric-gateway bridge (P05.5). One JSON command per stdin line, one JSON result per stdout line:
//   {"id":1,"op":"submit"|"evaluate","org":"org1"|"org2"|"org3","fn":"RecordDecision","args":["..."]}
// -> {"id":1,"ok":true,"result":"...","txId":"...","submit_ms":..,"commit_ms":..,"total_ms":..}
//    {"id":1,"ok":false,"error":"<chaincode message>",...}
// submit_ms = endorse + send to orderer; commit_ms = wait for the commit-status event of that transaction.
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const readline = require('readline');
const grpc = require('@grpc/grpc-js');
const { connect, signers } = require('@hyperledger/fabric-gateway');

const TN = process.env.TN || path.join(process.env.HOME, 'fabric3/fabric-samples/test-network');
const CHANNEL = process.env.CHANNEL || 'ebarchannel';
const CC = process.env.CC || 'ebar';
const PEERS = { org1: 'localhost:7051', org2: 'localhost:9051', org3: 'localhost:11051' };

function identity(org) {
    const base = `${TN}/organizations/peerOrganizations/${org}.example.com`;
    const msp = `${base}/users/User1@${org}.example.com/msp`;
    const keyDir = `${msp}/keystore`;
    const key = fs.readFileSync(path.join(keyDir, fs.readdirSync(keyDir)[0]));
    const cert = fs.readFileSync(`${msp}/signcerts/${fs.readdirSync(`${msp}/signcerts`)[0]}`);
    const tls = fs.readFileSync(`${base}/peers/peer0.${org}.example.com/tls/ca.crt`);
    return { key, cert, tls, mspId: `${org[0].toUpperCase()}${org.slice(1)}MSP` };
}

const conns = {};
function contractFor(org) {
    if (!conns[org]) {
        const id = identity(org);
        const client = new grpc.Client(PEERS[org], grpc.credentials.createSsl(id.tls),
            { 'grpc.ssl_target_name_override': `peer0.${org}.example.com` });
        const gateway = connect({
            client, identity: { mspId: id.mspId, credentials: id.cert },
            signer: signers.newPrivateKeySigner(crypto.createPrivateKey(id.key)),
            evaluateOptions: () => ({ deadline: Date.now() + 15000 }),
            endorseOptions: () => ({ deadline: Date.now() + 30000 }),
            submitOptions: () => ({ deadline: Date.now() + 15000 }),
            commitStatusOptions: () => ({ deadline: Date.now() + 120000 }),
        });
        conns[org] = { client, gateway, contract: gateway.getNetwork(CHANNEL).getContract(CC) };
    }
    return conns[org].contract;
}

function errMsg(e) {
    const details = (e.details || []).map((d) => d.message).join(' | ');
    const m = `${e.message || e} ${details}`;
    const code = m.match(/\b(SCHEMA|MSP|DUPLICATE|UNREGISTERED_MODEL|INACTIVE_MODEL|MODEL_MISMATCH|UNREGISTERED_CFG|CFG_EXPIRED|HBG_MISMATCH|BAD_COUNTER|TS_SKEW|BAD_HCTX|NOT_FOUND)\b/);
    return { error: m.slice(0, 600), code: code ? code[1] : null };
}

async function handle(cmd) {
    const contract = contractFor(cmd.org || 'org1');
    const t0 = process.hrtime.bigint();
    const ms = (a, b) => Number(b - a) / 1e6;
    if (cmd.op === 'evaluate') {
        try {
            const r = Buffer.from(await contract.evaluateTransaction(cmd.fn, ...cmd.args)).toString();
            return { id: cmd.id, ok: true, result: r, total_ms: ms(t0, process.hrtime.bigint()) };
        } catch (e) { return Object.assign({ id: cmd.id, ok: false, total_ms: ms(t0, process.hrtime.bigint()) }, errMsg(e)); }
    }
    let submitted;
    try {
        submitted = await contract.submitAsync(cmd.fn, { arguments: cmd.args });
    } catch (e) { return Object.assign({ id: cmd.id, ok: false, stage: 'endorse', total_ms: ms(t0, process.hrtime.bigint()) }, errMsg(e)); }
    const t1 = process.hrtime.bigint();
    const status = await submitted.getStatus();
    const t2 = process.hrtime.bigint();
    const out = { id: cmd.id, txId: submitted.getTransactionId(), blockNumber: Number(status.blockNumber),
                  submit_ms: ms(t0, t1), commit_ms: ms(t1, t2), total_ms: ms(t0, t2) };
    if (!status.successful) return Object.assign(out, { ok: false, stage: 'commit', error: `validation code ${status.code}` });
    return Object.assign(out, { ok: true, result: Buffer.from(submitted.getResult()).toString() });
}

const rl = readline.createInterface({ input: process.stdin });
let chain = Promise.resolve();
rl.on('line', (line) => {
    if (!line.trim()) return;
    const cmd = JSON.parse(line);
    chain = chain.then(() => handle(cmd)).then((r) => process.stdout.write(JSON.stringify(r) + '\n'));
});
rl.on('close', () => chain.then(() => { for (const c of Object.values(conns)) { c.gateway.close(); c.client.close(); } }));
