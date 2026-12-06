'use strict';
// Canonical JSON + domain-separated hashing, byte-identical to src/audit/canon.py:
//   canonJson: sorted keys, no whitespace, integers only (floats rejected), UTF-8
//   htag(tag, obj) = sha256(tag || 0x00 || canonJson(obj)) hex
const crypto = require('crypto');

function check(v, path) {
    if (v === null || typeof v === 'string' || typeof v === 'boolean') return v;
    if (typeof v === 'number') {
        if (!Number.isInteger(v)) throw new Error(`SCHEMA: non-integer number at ${path}`);
        if (!Number.isSafeInteger(v)) throw new Error(`SCHEMA: integer out of safe range at ${path}`);
        return v;
    }
    if (Array.isArray(v)) return v.map((x, i) => check(x, `${path}[${i}]`));
    if (typeof v === 'object') {
        const out = {};
        for (const k of Object.keys(v).sort()) out[k] = check(v[k], `${path}.${k}`);
        return out;
    }
    throw new Error(`SCHEMA: unsupported type at ${path}`);
}

function canonJson(obj) {
    return Buffer.from(JSON.stringify(check(obj, '$')), 'utf8');
}

function sha256hex(buf) {
    return crypto.createHash('sha256').update(buf).digest('hex');
}

function htag(tag, obj) {
    return sha256hex(Buffer.concat([Buffer.from(tag, 'ascii'), Buffer.from([0]), canonJson(obj)]));
}

// Merkle (src/audit/merkle.py): leaf = H(0x00||h), node = H(0x01||l||r), proof = [[siblingHex, 'L'|'R'], ...]
function verifyInclusion(leafHex, proof, rootHex) {
    let h = crypto.createHash('sha256').update(Buffer.concat([Buffer.from([0]), Buffer.from(leafHex, 'hex')])).digest();
    for (const [sib, side] of proof) {
        const s = Buffer.from(sib, 'hex');
        const parts = side === 'L' ? [Buffer.from([1]), s, h] : [Buffer.from([1]), h, s];
        h = crypto.createHash('sha256').update(Buffer.concat(parts)).digest();
    }
    return h.toString('hex') === rootHex;
}

module.exports = { canonJson, htag, sha256hex, verifyInclusion };
