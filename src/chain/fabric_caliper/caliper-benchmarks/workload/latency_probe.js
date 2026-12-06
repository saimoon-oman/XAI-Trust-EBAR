'use strict';
// Camera revision (R2-11): per-transaction latency percentiles at several
// offered rates. Submits UpdateTrustScore (full 9-arg provenance form) via
// fabric-gateway, paced at a target TPS, and reports success count plus
// latency mean/p50/p95/p99/max. Complements Caliper throughput numbers
// (Caliper 0.7 HTML only reports min/max/avg, with clock-skew artifacts).
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const grpc = require('@grpc/grpc-js');
const { connect, signers } = require('@hyperledger/fabric-gateway');

const TN = path.resolve(__dirname, '../../fabric-samples/test-network');
const ORG1 = `${TN}/organizations/peerOrganizations/org1.example.com`;
const MSP = `${ORG1}/users/Admin@org1.example.com/msp`;
const privKeyPem = fs.readFileSync(`${MSP}/keystore/priv_sk`);
const certPem = fs.readFileSync(`${MSP}/signcerts/Admin@org1.example.com-cert.pem`);
const tlsCertPem = fs.readFileSync(`${ORG1}/tlsca/tlsca.org1.example.com-cert.pem`);

function percentile(sorted, p) {
    if (!sorted.length) return NaN;
    const i = Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1);
    return sorted[Math.max(0, i)];
}

async function runRate(targetTps, nTx) {
    const client = new grpc.Client('localhost:7051',
        grpc.credentials.createSsl(tlsCertPem), {});
    const gateway = connect({
        client,
        identity: { mspId: 'Org1MSP', credentials: certPem },
        signer: signers.newPrivateKeySigner(crypto.createPrivateKey(privKeyPem)),
    });
    const contract = gateway.getNetwork('mychannel').getContract('xai-trust-cc');
    const lat = [];
    let ok = 0;
    const intervalMs = 1000 / targetTps;
    const t0 = Date.now();
    const pending = [];
    for (let i = 0; i < nTx; i++) {
        // Fire concurrently on schedule: awaiting here would serialize
        // submissions and collapse the offered rate to 1/latency.
        const slot = t0 + i * intervalMs;
        const wait = slot - Date.now();
        if (wait > 0) await new Promise((r) => setTimeout(r, wait));
        const uavId = `probe-uav-${i % 25}`;
        const attackP = (Math.sin(i) * 0.5 + 0.5).toFixed(4);
        const trust = (1 - parseFloat(attackP)).toFixed(4);
        const h = (s) => crypto.createHash('sha256').update(s).digest('hex');
        const args = [uavId, trust,
            h(`expl-${targetTps}-${i}`), Date.now().toString(),
            h(`tel-${targetTps}-${i}`), 'tabtransformer-v1.0', '25',
            h('shap-perm-bg30-M50'), h('background-ref-v1')];
        const tStart = Date.now();
        pending.push(contract.submitTransaction('UpdateTrustScore', ...args).then(
            () => { lat.push(Date.now() - tStart); ok++; },
            (e) => { lat.push(Date.now() - tStart); console.error(`tx ${i} failed: ${e.message}`); }));
    }
    await Promise.all(pending);
    const elapsed = (Date.now() - t0) / 1000;
    gateway.close();
    client.close();
    lat.sort((a, b) => a - b);
    return {
        offered_tps: targetTps, n: nTx, ok,
        measured_tps: +(ok / elapsed).toFixed(2),
        mean_ms: Math.round(lat.reduce((a, b) => a + b, 0) / lat.length),
        p50_ms: percentile(lat, 50), p95_ms: percentile(lat, 95),
        p99_ms: percentile(lat, 99), max_ms: lat[lat.length - 1],
    };
}

(async () => {
    const results = [];
    for (const [tps, n] of [[20, 120], [50, 150], [100, 150]]) {
        console.log(`probing ${tps} TPS x ${n}...`);
        results.push(await runRate(tps, n));
        console.log(JSON.stringify(results[results.length - 1]));
    }
    fs.writeFileSync(path.join(__dirname, 'latency_percentiles.json'), JSON.stringify(results, null, 2));
    console.log('wrote latency_percentiles.json');
})().catch((e) => { console.error(e); process.exit(1); });
