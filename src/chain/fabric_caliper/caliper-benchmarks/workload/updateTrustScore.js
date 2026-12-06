'use strict';

const { WorkloadModuleBase } = require('@hyperledger/caliper-core');
const crypto = require('crypto');

/**
 * Caliper workload module (guideline Section 6.1 step 4): repeatedly
 * submits updateTrustScore transactions against the xai-trust-cc
 * chaincode, matching the pattern of the sample benchmarks in
 * hyperledger/caliper-benchmarks.
 */
class UpdateTrustScoreWorkload extends WorkloadModuleBase {
    constructor() {
        super();
        this.txIndex = 0;
    }

    async initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext) {
        await super.initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, roundArguments, sutAdapter, sutContext);
        this.numUavs = this.roundArguments.numUavs || 50;
    }

    async submitTransaction() {
        this.txIndex++;
        const uavId = `uav-${this.txIndex % this.numUavs}`;
        // Trust score (R2-6): trust = 1 - P(attack); sampled uniform here
        // because the benchmark measures ledger cost, not model quality.
        const score = Math.random().toFixed(4);
        const explanationHash = crypto.createHash('sha256').update(`expl-${this.txIndex}`).digest('hex');
        const timestamp = Date.now().toString();
        // Deterministic provenance bindings (R2-8): same-input same-hash so
        // the benchmark exercises the full 9-arg atomic commit path.
        const telemetryHash = crypto.createHash('sha256').update(`telemetry-window-${this.txIndex}`).digest('hex');
        const modelVersion = 'tabtransformer-v1.0';
        const flRound = '25';
        const explainerConfigHash = crypto.createHash('sha256').update('shap-perm-bg50-M100').digest('hex');
        const backgroundHash = crypto.createHash('sha256').update('background-ref-v1').digest('hex');

        const request = {
            contractId: 'xai-trust-cc',
            contractFunction: 'UpdateTrustScore',
            contractArguments: [uavId, score, explanationHash, timestamp,
                telemetryHash, modelVersion, flRound, explainerConfigHash, backgroundHash],
            invokerIdentity: 'Admin@org1.example.com',
            readOnly: false,
        };
        await this.sutAdapter.sendRequests(request);
    }
}

function createWorkloadModule() {
    return new UpdateTrustScoreWorkload();
}

module.exports.createWorkloadModule = createWorkloadModule;
