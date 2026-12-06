/*
 * XAI-Trust chaincode (guideline Section 6.1): trust-score + explanation-hash
 * audit-trail contract. Extends the proposal's "P6 credit-scoring contract"
 * pattern with an atomic (score, explanationHash) commit per transaction, so
 * a flagged flight's trust score and the SHAP/LIME explanation that produced
 * it are always linked on-chain in the same write (Section 6.1 step 6).
 */
'use strict';

const { Contract } = require('fabric-contract-api');

const TRUST_INDEX = 'trust';

class XaiTrustContract extends Contract {

    async InitLedger(ctx) {
        // No seed data required; ledger starts empty.
        return;
    }

    // updateTrustScore(uavId, score, explanationHash, timestamp,
    //   telemetryHash, modelVersion, flRound, explainerConfigHash, backgroundHash):
    // atomically commits a UAV's TRUST score (trust = 1 - P(attack); high =
    // trustworthy, R2-6) together with the hash of the LOCAL explanation
    // (SHAP/LIME output for this prediction) that justified it, plus
    // provenance bindings (R2-8): hash/identifier of the input telemetry
    // window, model version, FL round, explainer configuration, and
    // background/reference data. Provenance args are optional (empty string
    // = not bound) so pre-revision 4-arg clients keep working.
    async UpdateTrustScore(ctx, uavId, score, explanationHash, timestamp,
                           telemetryHash, modelVersion, flRound,
                           explainerConfigHash, backgroundHash) {
        if (!uavId) {
            throw new Error('uavId is required');
        }
        const scoreNum = parseFloat(score);
        if (Number.isNaN(scoreNum) || scoreNum < 0 || scoreNum > 1) {
            throw new Error(`score must be a number in [0, 1], got: ${score}`);
        }
        if (!explanationHash) {
            throw new Error('explanationHash is required');
        }

        const record = {
            docType: 'trustRecord',
            uavId,
            score: scoreNum,
            explanationHash,
            timestamp: timestamp || ctx.stub.getTxTimestamp().seconds.low.toString(),
            txId: ctx.stub.getTxID(),
            // Provenance bindings (R2-8 camera revision). Empty string means
            // the committer did not bind that field for this record.
            telemetryHash: telemetryHash || '',
            modelVersion: modelVersion || '',
            flRound: flRound || '',
            explainerConfigHash: explainerConfigHash || '',
            backgroundHash: backgroundHash || '',
        };

        const compositeKey = ctx.stub.createCompositeKey(TRUST_INDEX, [uavId, record.timestamp, record.txId]);
        await ctx.stub.putState(compositeKey, Buffer.from(JSON.stringify(record)));

        ctx.stub.setEvent('TrustScoreUpdated', Buffer.from(JSON.stringify(record)));
        return JSON.stringify(record);
    }

    // getTrustHistory(uavId): full audit trail for one UAV, in ledger order.
    async GetTrustHistory(ctx, uavId) {
        if (!uavId) {
            throw new Error('uavId is required');
        }
        const iterator = await ctx.stub.getStateByPartialCompositeKey(TRUST_INDEX, [uavId]);
        const records = [];
        let result = await iterator.next();
        while (!result.done) {
            const record = JSON.parse(result.value.value.toString('utf8'));
            records.push(record);
            result = await iterator.next();
        }
        await iterator.close();
        return JSON.stringify(records);
    }
}

module.exports = XaiTrustContract;
