// web/worker.js -- WebWorker Runtime for Zero-Import Pure-Alien `alien_dllm.wasm` (v128 SIMD)
//
// Supports two roles inside real parallel Browser WebWorkers:
//   1. `trainer`     -- Initializes an isolated `alien_dllm.wasm` instance, ingests the shared
//                       `DLLM` token shard, and runs either:
//                         (a) Mode 1 (`connected`): autonomous HTTP/HTTPS `fetch()` DiLoCo rounds
//                             (`POST /v1/sync-q8` + `H` inner steps + `POST /v1/push` `Q8_0+EF21`)
//                             directly against Pure-Alien `./build/alien-dllm coord`, OR
//                         (b) Mode 2 (`serverless`): lock-step / semi-async inner rounds driven by
//                             the In-Browser Coordinator Worker using raw `Q8_0` broadcast & push.
//   2. `coordinator` -- Mode 2 100% In-Browser Serverless DiLoCo Coordinator running `O(P)`
//                       streaming `Q8_0` pseudo-gradient aggregation, Outer Nesterov momentum,
//                       validation NELBO evaluation, and step-by-step `[MASK]` denoising in WASM.

import {
  DllmWasmEngine,
  DllmMeshHttpClient,
} from './dllm_wasm_sdk.mjs';

let engine = null;
let role = 'trainer';
let workerId = 'wasm-0';
let rank = 0;
let stopRequested = false;
let activeAbort = null;
let forceReanchorReset = false;
let lastResetEpoch = null;

function reply(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function handleInit(data) {
  role = data.role || 'trainer';
  workerId = data.workerId || `wasm-${data.rank ?? 0}`;
  rank = data.rank ?? 0;
  stopRequested = false;

  engine = await DllmWasmEngine.create(data.wasmModuleOrBytes);
  const paramCount = engine.init({
    ...data.modelConfig,
    seed: (data.modelConfig?.seed ?? 42) + (role === 'coordinator' ? 0 : 0),
  });
  let numTokens = 0;
  if (data.corpusBytes) {
    numTokens = engine.loadTokens(new Uint8Array(data.corpusBytes), 0);
  }
  const startRound = Number.isInteger(data.startRound) && data.startRound > 0 ? data.startRound : 0;
  if (data.initWeightsQ8) {
    const restoredQ8 = data.initWeightsQ8 instanceof Uint8Array
      ? data.initWeightsQ8
      : new Uint8Array(data.initWeightsQ8);
    if (restoredQ8.byteLength === engine.q8WireBytes()) {
      engine.setWeightsQ8(restoredQ8, false);
    }
  }
  const info = engine.modelInfo();
  let initQ8 = null;
  let initEval = null;
  if (role === 'coordinator') {
    engine.coordAccumReset();
    initQ8 = engine.getWeightsQ8();
    if (numTokens > 0) {
      initEval = engine.evalLoss({ batchSize: 4, numBatches: 4, seed: 777 });
    }
  }
  reply({
    type: 'inited',
    reqId: data.reqId,
    workerId,
    rank,
    role,
    startRound,
    paramCount,
    q8WireBytes: engine.q8WireBytes(),
    f32WireBytes: paramCount * 4,
    numTokens,
    info,
    initQ8Buffer: initQ8 ? initQ8.buffer : null,
    initEval,
  }, initQ8 ? [initQ8.buffer] : []);
}

// Mode 2 (`serverless`) single inner DiLoCo round executed on a `trainer` WebWorker.
function handleTrainLocalRound(data) {
  if (!engine) throw new Error('Engine not initialized');
  const {
    round,
    assignedRank,
    worldSize,
    shardStart,
    shardEnd,
    innerSteps,
    batchSize,
    weightsQ8Buffer,
    resetInnerOpt,
  } = data;

  let pullWireBytes = 0;
  if (weightsQ8Buffer) {
    const q8 = new Uint8Array(weightsQ8Buffer);
    engine.setWeightsQ8(q8, Boolean(resetInnerOpt));
    pullWireBytes = q8.byteLength;
  }

  reply({
    type: 'worker_state',
    workerId,
    rank: assignedRank,
    state: 'TRAIN H',
    round,
    shardStart,
    shardEnd,
  });

  const stats = engine.trainRound({
    round,
    rank: assignedRank,
    world: worldSize,
    shardStart,
    shardEnd,
    innerSteps,
    batchSize,
  });

  const pgQ8 = engine.packPseudoGradQ8({
    round,
    tokensProcessed: Math.round(stats.tokensProcessed),
    meanLoss: stats.meanLoss,
    workerId,
    frameDlpg: false,
  });

  reply({
    type: 'local_round_done',
    reqId: data.reqId,
    workerId,
    rank: assignedRank,
    round,
    stats,
    pullWireBytes,
    pushWireBytes: pgQ8.byteLength,
    f32EquivBytes: engine.paramCount() * 4 * (pullWireBytes > 0 ? 2 : 1),
    pgQ8Buffer: pgQ8.buffer,
  }, [pgQ8.buffer]);
}

// Mode 2 (`serverless`) outer DiLoCo Nesterov aggregation on the In-Browser Coordinator Worker.
function handleCoordOuterStep(data) {
  if (!engine) throw new Error('Coordinator WASM engine not initialized');
  const {
    round,
    contributions,
    outerLr = 0.75,
    outerMu = 0.85,
    evalBatches = 4,
    samplePromptIds = null,
    sampleGenLen = 20,
    sampleSteps = 10,
  } = data;

  engine.coordAccumReset();
  let roundTokens = 0;
  let weightedLossSum = 0;
  for (const c of contributions) {
    const q8 = new Uint8Array(c.pgQ8Buffer);
    const weight = Math.max(1, c.tokensProcessed) / (1.0 + (c.staleness || 0));
    engine.coordAccumQ8(q8, weight);
    roundTokens += c.tokensProcessed;
    weightedLossSum += c.tokensProcessed * c.meanLoss;
  }

  const nextWeightsQ8 = engine.coordOuterStep(outerLr, outerMu);
  const val = engine.evalLoss({ batchSize: 4, numBatches: evalBatches, seed: 777 });
  let denoise = null;
  if (Array.isArray(samplePromptIds)) {
    denoise = engine.sampleDenoise({
      promptIds: samplePromptIds,
      genLen: sampleGenLen,
      denoiseSteps: sampleSteps,
      temp: 0.35,
      seed: 100 + round,
    });
  }

  reply({
    type: 'coord_outer_done',
    reqId: data.reqId,
    round: round + 1,
    roundTokens,
    meanInnerLoss: roundTokens > 0 ? weightedLossSum / roundTokens : val.loss,
    valLoss: val.loss,
    valPerplexity: val.perplexity,
    denoise,
    nextWeightsQ8Buffer: nextWeightsQ8.buffer,
  }, [nextWeightsQ8.buffer]);
}

function handleSampleDenoise(data) {
  if (!engine) throw new Error('Engine not initialized');
  const res = engine.sampleDenoise({
    promptIds: data.promptIds || [],
    genLen: data.genLen ?? 20,
    denoiseSteps: data.denoiseSteps ?? 10,
    temp: data.temp ?? 0.35,
    seed: data.seed ?? 42,
  });
  reply({
    type: 'sample_done',
    reqId: data.reqId,
    workerId,
    denoise: res,
  });
}

// Mode 1 (`connected`) autonomous HTTP/HTTPS DiLoCo worker loop syncing directly with `alien-dllm coord`
// or Cloudflare Edge Durable Object `DllmSwarmCoordinatorDO` across multiple concurrent browsers!
async function handleRunConnectedLoop(data) {
  if (!engine) throw new Error('Engine not initialized');
  stopRequested = false;
  forceReanchorReset = false;
  activeAbort = new AbortController();
  const {
    coordUrl,
    token,
    innerSteps = 4,
    batchSize = 2,
    maxRounds = 0,
    pullQ8 = true,
    resetInnerOpt = false,
    preferredRank = -1,
    workerKind = 'wasm',
    browserSession = '',
    room = 'global',
    expectedSessionWorkers = 0,
  } = data;

  if (data.initialResetEpoch !== undefined) {
    lastResetEpoch = data.initialResetEpoch;
  }

  const client = new DllmMeshHttpClient({
    baseUrl: coordUrl,
    token,
    workerId,
    preferredRank,
    pullQ8,
    workerKind,
    browserSession,
    room,
    expectedSessionWorkers,
  });

  reply({ type: 'worker_state', workerId, rank, state: 'PULL Q8', round: 0 });
  let sp = await client.syncPull(-1, activeAbort.signal);
  let completedRounds = 0;
  let lastTrainedRound = -1;

  while (!stopRequested && !sp.done && (maxRounds <= 0 || completedRounds < maxRounds)) {
    if (forceReanchorReset) {
      forceReanchorReset = false;
      sp = await client.syncPull(-1, activeAbort.signal);
      sp.wasReset = true;
      if (sp.done) break;
    }

    const detectedReset = Boolean(sp.wasReset) || (lastTrainedRound >= 0 && sp.globalRound < lastTrainedRound);
    if (detectedReset && !sp.hasWeights) {
      sp = await client.syncPull(-1, activeAbort.signal);
      sp.wasReset = true;
      if (sp.done) break;
    }

    const r = sp.globalRound;
    rank = sp.assignedRank;

    if (detectedReset) {
      completedRounds = 0;
      lastTrainedRound = -1;
      reply({
        type: 'worker_reset_detected',
        workerId,
        rank: sp.assignedRank,
        round: r,
      });
    }

    let pullBytes = 0;
    const shouldResetOpt = Boolean(resetInnerOpt || detectedReset);
    if (sp.hasWeights && sp.payloadBytes > 0) {
      if (sp.isQ8) {
        engine.setWeightsQ8(sp.payload, shouldResetOpt);
      } else {
        engine.setWeightsF32(sp.payload, shouldResetOpt);
      }
      pullBytes = sp.payloadBytes;
    }

    reply({
      type: 'worker_state',
      workerId,
      rank: sp.assignedRank,
      state: 'TRAIN H',
      round: r,
      shardStart: sp.shardStart,
      shardEnd: sp.shardEnd,
    });

    const stats = engine.trainRound({
      round: r,
      rank: sp.assignedRank,
      world: sp.worldSize,
      shardStart: sp.shardStart,
      shardEnd: sp.shardEnd,
      innerSteps,
      batchSize,
    });

    reply({
      type: 'worker_state',
      workerId,
      rank: sp.assignedRank,
      state: 'PUSH EF21',
      round: r,
      shardStart: sp.shardStart,
      shardEnd: sp.shardEnd,
      loss: stats.meanLoss,
      tokensPerSec: stats.tokensPerSec,
    });

    const dlpgFrame = engine.packPseudoGradQ8({
      round: r,
      tokensProcessed: Math.round(stats.tokensProcessed),
      meanLoss: stats.meanLoss,
      workerId,
      frameDlpg: true,
    });

    let ack = null;
    try {
      ack = await client.pushPseudoGradFrame(dlpgFrame, activeAbort.signal);
    } catch (err) {
      if (err?.status === 409) {
        // Coordinator either advanced via dynamic quorum OR reset back to round 0!
        let nextSp = await client.syncPull(r, activeAbort.signal);
        if (nextSp.globalRound < r || forceReanchorReset) {
          forceReanchorReset = false;
          nextSp = await client.syncPull(-1, activeAbort.signal);
          nextSp.wasReset = true;
        }
        sp = nextSp;
        continue;
      }
      throw err;
    }

    lastTrainedRound = r;
    completedRounds += 1;
    const f32ParamBytes = engine.paramCount() * 4;
    reply({
      type: 'connected_round_telemetry',
      workerId,
      rank: sp.assignedRank,
      worldSize: sp.worldSize,
      round: r,
      shardStart: sp.shardStart,
      shardEnd: sp.shardEnd,
      stats,
      pullWireBytes: pullBytes,
      pushWireBytes: engine.q8WireBytes(),
      f32EquivBytes: f32ParamBytes * (pullBytes > 0 ? 2 : 1),
      ack,
    });

    if (stopRequested || (maxRounds > 0 && completedRounds >= maxRounds)) break;

    if (forceReanchorReset) {
      forceReanchorReset = false;
      sp = await client.syncPull(-1, activeAbort.signal);
      sp.wasReset = true;
      continue;
    }

    reply({
      type: 'worker_state',
      workerId,
      rank: sp.assignedRank,
      state: 'QUORUM OK',
      round: r,
      shardStart: sp.shardStart,
      shardEnd: sp.shardEnd,
      loss: stats.meanLoss,
      tokensPerSec: stats.tokensPerSec,
    });

    sp = await client.awaitNextRound(r, {
      pollMs: 45,
      timeoutMs: 120000,
      signal: activeAbort.signal,
    });
  }

  let finalDenoise = null;
  if (!stopRequested && data.samplePromptIds) {
    finalDenoise = engine.sampleDenoise({
      promptIds: data.samplePromptIds,
      genLen: data.sampleGenLen ?? 20,
      denoiseSteps: data.sampleSteps ?? 10,
      temp: 0.35,
      seed: 99,
    });
  }

  reply({
    type: 'connected_finished',
    reqId: data.reqId,
    workerId,
    rank,
    completedRounds,
    reachedCoordDone: Boolean(sp?.done),
    finalDenoise,
  });
}

self.onmessage = async (ev) => {
  const data = ev.data || {};
  try {
    switch (data.type) {
      case 'init':
        await handleInit(data);
        break;
      case 'train_local_round':
        handleTrainLocalRound(data);
        break;
      case 'coord_outer_step':
        handleCoordOuterStep(data);
        break;
      case 'sample_denoise':
        handleSampleDenoise(data);
        break;
      case 'run_connected_loop':
        await handleRunConnectedLoop(data);
        break;
      case 'coord_reset_epoch':
        if (data.resetEpoch !== undefined && data.resetEpoch !== lastResetEpoch) {
          if (lastResetEpoch !== null) {
            forceReanchorReset = true;
          }
          lastResetEpoch = data.resetEpoch;
        }
        break;
      case 'stop':
        stopRequested = true;
        if (activeAbort) activeAbort.abort();
        reply({ type: 'stopped', reqId: data.reqId, workerId });
        break;
      default:
        break;
    }
  } catch (err) {
    if (stopRequested && String(err?.message || '').includes('Abort')) return;
    reply({
      type: 'error',
      reqId: data.reqId,
      workerId,
      rank,
      error: err?.message || String(err),
    });
  }
};
