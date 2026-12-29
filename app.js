// web/app.js -- Interactive Multi-Browser & Hybrid Edge WebWorker Swarm Controller & Live Visualizers
//
// Powers `web/index.html` in BOTH execution modes:
//   - Mode 1 (`connected`): Multi-browser / multi-device Global & LAN Swarm (`https://*.workers.dev`
//     Cloudflare Edge Durable Object OR local `./build/alien-dllm coord --web-dir web`). Assigns each
//     browser tab a collision-free session identity (`chrome-a7f2`, `safari-9c1e`, `ios-3d04`, ...),
//     starts an instant `1000ms` `/v1/status` live peer observer on page boot, supports `?room=<name>`
//     isolation & 1-click `POST /v1/reset`, and spawns K = 4..64 `alien_dllm.wasm` (v128 SIMD)
//     WebWorkers training side-by-side with Peer Browsers & Native Mac AMX / CUDA GPU nodes!
//   - Mode 2 (`serverless`): Spawns 1 In-Browser WASM Coordinator Worker (`O(P)` streaming Outer
//     Nesterov + Q8_0 broadcast) + K = 4..64 parallel WASM Training WebWorkers with zero backend!

import {
  DllmWasmEngine,
  DllmVocab,
  DllmMeshHttpClient,
  PRESET_WASM_SWARM,
  TAB_UI_STATE_STORAGE_KEY,
  SERVERLESS_IDB_NAME,
  createBrowserSessionIdentity,
  resolveTabSessionIdentity,
  sanitizeRoomName,
} from './dllm_wasm_sdk.mjs';

const $ = (id) => document.getElementById(id);

const DEFAULT_EDGE_COORD_URL = 'https://alien-dllm-swarm.tony-6ab.workers.dev';
const isGitHubPagesHost = () =>
  typeof location !== 'undefined' && location.hostname.toLowerCase().endsWith('.github.io');

const sessionIdentity = createBrowserSessionIdentity();
const explicitQueryRoom = (() => {
  try {
    const params = new URLSearchParams(location.search);
    return params.has('room') ? sanitizeRoomName(params.get('room'), 'global') : null;
  } catch {
    return null;
  }
})();

const state = {
  browserFamily: sessionIdentity.browserFamily,
  sessionTag: sessionIdentity.sessionTag,
  workerKind: sessionIdentity.workerKind,
  wasRestoredSession: false,
  wasDuplicateTab: false,
  releaseClaimChannel: null,
  pageUnloading: false,
  wasRunning: false,
  room: explicitQueryRoom || 'global',
  wasmBytes: null,
  wasmModule: null,
  corpusBytes: null,
  corpusTokens: 81920,
  vocab: null,
  previewEngine: null,
  lastPreviewWeightsRound: -1,
  lastPreviewResetEpoch: null,
  previewWeightsInFlight: false,
  serverlessSaved: null,
  mode: 'serverless', // 'connected' | 'serverless'
  booted: false,
  running: false,
  coordLive: false,
  resetUnsupportedOnCoord: false,
  reqSeq: 1,
  coordWorker: null,
  trainers: [], // [{ id, rank, worker, alive, category, kindLabel, state, shardStart, shardEnd, tokPerSec, loss }]
  peerBrowserNodes: [], // remote browser WASM nodes from GET /v1/status
  nativeNodes: [], // remote native CLI AMX/CUDA nodes from GET /v1/status
  activeBrowserSessions: 0,
  remoteEvictedCount: 0,
  remoteQuorumHave: null,
  remoteQuorumNeed: null,
  lastResetEpoch: null,
  prevObservedCoordRound: null,
  observerTimer: null,
  observerInFlight: false,
  totalTokensTrained: 0,
  wireBytesActual: 0,
  wireBytesF32Equiv: 0,
  initialValLoss: null,
  currentRound: 0,
  maxRounds: 12,
  lossHistory: [], // [{ round, valLoss, innerLoss }]
  chaosMarkers: [], // [{ round, killedCount }]
  denoiseSnapshots: [],
  denoisePromptLen: 0,
  denoiseAnimTimer: null,
  cliTab: 'macos-amx',
  cliCopyTimer: null,
};

// ---- Per-Tab UI State (`sessionStorage`) & Serverless Checkpoint (`IndexedDB`) Persistence ----

function restoreSelectOption(selectEl, rawVal) {
  if (!selectEl || rawVal === undefined || rawVal === null) return false;
  const target = String(rawVal);
  const exists = Array.from(selectEl.options || []).some((opt) => opt.value === target);
  if (exists) {
    selectEl.value = target;
    return true;
  }
  return false;
}

function loadSavedUiState() {
  try {
    if (typeof sessionStorage === 'undefined') return null;
    const raw = sessionStorage.getItem(TAB_UI_STATE_STORAGE_KEY || 'dllm_tab_ui_state_v1');
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

function saveUiState() {
  if (state.pageUnloading) return;
  try {
    if (typeof sessionStorage === 'undefined') return;
    const snap = {
      version: 1,
      mode: state.mode,
      room: state.room,
      coordUrl: currentCoordUrl(),
      coordToken: currentCoordToken(),
      workers: $('selWorkers').value,
      objective: $('selObjective').value,
      optim: $('selOptim').value,
      rounds: $('selRounds').value,
      innerSteps: $('selInnerSteps').value,
      qkNorm: Boolean($('chkQkNorm').checked),
      softcap: Boolean($('chkSoftcap').checked),
      window: Boolean($('chkWindow').checked),
      denoisePrompt: $('inpDenoisePrompt').value,
      cliTab: state.cliTab,
      wasRunning: Boolean(state.wasRunning),
    };
    sessionStorage.setItem(TAB_UI_STATE_STORAGE_KEY || 'dllm_tab_ui_state_v1', JSON.stringify(snap));
  } catch {}
}

function applySavedUiControls(saved) {
  if (!saved || typeof saved !== 'object') return;
  restoreSelectOption($('selWorkers'), saved.workers);
  restoreSelectOption($('selObjective'), saved.objective);
  restoreSelectOption($('selOptim'), saved.optim);
  restoreSelectOption($('selRounds'), saved.rounds);
  restoreSelectOption($('selInnerSteps'), saved.innerSteps);
  if (typeof saved.qkNorm === 'boolean') $('chkQkNorm').checked = saved.qkNorm;
  if (typeof saved.softcap === 'boolean') $('chkSoftcap').checked = saved.softcap;
  if (typeof saved.window === 'boolean') $('chkWindow').checked = saved.window;
  if (typeof saved.denoisePrompt === 'string' && saved.denoisePrompt.trim().length > 0) {
    $('inpDenoisePrompt').value = saved.denoisePrompt;
    restoreSelectOption($('selPresetPrompt'), saved.denoisePrompt);
  }
  if (typeof saved.coordUrl === 'string' && saved.coordUrl.trim().length > 0) {
    $('inpCoordUrl').value = saved.coordUrl.trim();
  }
  if (typeof saved.coordToken === 'string' && saved.coordToken.trim().length > 0) {
    $('inpCoordToken').value = saved.coordToken.trim();
  }
  if (!explicitQueryRoom && typeof saved.room === 'string' && saved.room.trim().length > 0) {
    state.room = sanitizeRoomName(saved.room, 'global');
  }
  if (saved.cliTab === 'macos-amx' || saved.cliTab === 'colab-cuda' || saved.cliTab === 'node-status') {
    state.cliTab = saved.cliTab;
  }
  $('inpSwarmRoom').value = state.room;
  state.maxRounds = Number($('selRounds').value) || 12;
  state.wasRunning = !state.wasDuplicateTab && Boolean(saved.wasRunning);
}

const SERVERLESS_IDB_STORE = 'runs';

function openServerlessIdb() {
  return new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') {
        resolve(null);
        return;
      }
      const req = indexedDB.open(SERVERLESS_IDB_NAME || 'dllm_serverless_state_v1', 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(SERVERLESS_IDB_STORE)) {
          db.createObjectStore(SERVERLESS_IDB_STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function saveServerlessCheckpointToIdb(record) {
  const db = await openServerlessIdb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(SERVERLESS_IDB_STORE, 'readwrite');
      const store = tx.objectStore(SERVERLESS_IDB_STORE);
      const weightsCopy = record.weightsQ8 instanceof Uint8Array
        ? record.weightsQ8.slice()
        : new Uint8Array(record.weightsQ8 || 0);
      const payload = {
        ...record,
        weightsQ8: weightsCopy,
        updatedAt: Date.now(),
      };
      store.put({ ...payload, id: state.sessionTag });
      store.put({ ...payload, id: 'latest' });
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      try { db.close(); } catch {}
      resolve(false);
    }
  });
}

async function loadServerlessCheckpointFromIdb(sessionTag) {
  const db = await openServerlessIdb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(SERVERLESS_IDB_STORE, 'readonly');
      const store = tx.objectStore(SERVERLESS_IDB_STORE);
      const req = store.get(sessionTag);
      req.onsuccess = () => {
        const hit = req.result;
        if (hit && hit.weightsQ8) {
          hit.weightsQ8 = hit.weightsQ8 instanceof Uint8Array
            ? hit.weightsQ8
            : new Uint8Array(hit.weightsQ8);
          db.close();
          resolve(hit);
          return;
        }
        const fb = store.get('latest');
        fb.onsuccess = () => {
          const rec = fb.result;
          if (rec && rec.weightsQ8) {
            rec.weightsQ8 = rec.weightsQ8 instanceof Uint8Array
              ? rec.weightsQ8
              : new Uint8Array(rec.weightsQ8);
            db.close();
            resolve(rec);
            return;
          }
          db.close();
          resolve(null);
        };
        fb.onerror = () => {
          db.close();
          resolve(null);
        };
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      try { db.close(); } catch {}
      resolve(null);
    }
  });
}

async function clearServerlessCheckpointFromIdb(sessionTag) {
  const db = await openServerlessIdb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(SERVERLESS_IDB_STORE, 'readwrite');
      const store = tx.objectStore(SERVERLESS_IDB_STORE);
      if (sessionTag) store.delete(sessionTag);
      store.delete('latest');
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      try { db.close(); } catch {}
      resolve(false);
    }
  });
}

function isCompatibleModelArch(a, b) {
  if (!a || !b) return false;
  return (
    a.objective === b.objective &&
    a.vocab === b.vocab &&
    a.dim === b.dim &&
    a.layers === b.layers &&
    a.heads === b.heads &&
    a.kvHeads === b.kvHeads &&
    a.ffn === b.ffn &&
    a.seqLen === b.seqLen &&
    Boolean(a.qkNorm) === Boolean(b.qkNorm) &&
    Number(a.logitSoftcap) === Number(b.logitSoftcap) &&
    Number(a.windowSize) === Number(b.windowSize)
  );
}

function logEvent(line) {
  const el = $('eventLog');
  const ts = new Date().toLocaleTimeString('en-US', { hour12: false });
  el.textContent = `[${ts}] ${line}\n` + el.textContent.slice(0, 6500);
}

function setStatus(kind, text) {
  const dot = $('statusDot');
  dot.className = `status-dot ${kind}`;
  $('statusText').textContent = text;
}

function fmtBytes(bytes) {
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function escapeHtml(raw) {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function updateSessionBadge() {
  const roomSuffix = state.mode === 'connected' ? ` · Room: ${state.room}` : '';
  $('badgeBrowserSession').textContent = `This Browser: ${state.sessionTag}${roomSuffix}`;
}

function currentCoordUrl() {
  return $('inpCoordUrl').value.trim().replace(/\/+$/, '');
}

function currentCoordToken() {
  return $('inpCoordToken').value.trim();
}

function currentRoom() {
  const cleaned = sanitizeRoomName($('inpSwarmRoom').value, 'global');
  state.room = cleaned;
  return cleaned;
}

function syncRoomToUrlQuery(room) {
  try {
    if (!location.protocol.startsWith('http')) return;
    const u = new URL(location.href);
    if (room && room !== 'global') {
      u.searchParams.set('room', room);
    } else {
      u.searchParams.delete('room');
    }
    history.replaceState(null, '', u.toString());
  } catch {}
}

function makeUiCoordClient(workerId = `${state.sessionTag}-ui`) {
  return new DllmMeshHttpClient({
    baseUrl: currentCoordUrl(),
    token: currentCoordToken(),
    workerId,
    preferredRank: -1,
    pullQ8: true,
    workerKind: 'wasm-ui',
    browserSession: state.sessionTag,
    room: currentRoom(),
  });
}

function currentModelConfig() {
  const objective = $('selObjective').value;
  const optim = $('selOptim').value;
  const sched = optim === 'adamw' ? 'cosine' : 'wsd-1sqrt';
  const qkNorm = $('chkQkNorm').checked;
  const logitSoftcap = $('chkSoftcap').checked ? 30.0 : 0.0;
  const useWin = $('chkWindow').checked;
  const maxRounds = Number($('selRounds').value) || 12;
  const innerSteps = Number($('selInnerSteps').value) || 4;
  return {
    ...PRESET_WASM_SWARM,
    objective,
    optim,
    sched,
    qkNorm,
    logitSoftcap,
    windowSize: useWin ? 16 : 0,
    globalEvery: useWin ? 2 : 0,
    maxSteps: Math.max(24, maxRounds * innerSteps),
    warmupSteps: Math.max(2, innerSteps),
    peakLr: optim === 'normuon' ? 3.0e-3 : 2.2e-3,
    minLr: 2.5e-4,
  };
}

function updateArchSummary(paramCount = 106880) {
  const cfg = currentModelConfig();
  const deltaKib = ((paramCount * 4) / 1024).toFixed(1);
  $('kpiCoordMem').textContent = `${deltaKib} KiB`;
  $('archSummaryText').textContent =
    `session=${state.sessionTag} · room=${state.room} · obj=${cfg.objective.toUpperCase()} · ` +
    `P=${paramCount.toLocaleString()} · optim=${cfg.optim} · QK-Norm=${cfg.qkNorm ? 'ON' : 'OFF'} · ` +
    `Softcap=${cfg.logitSoftcap}`;
  renderCliGuideCard();
}

// ---- Interactive "Join from Native CLI / Google Colab GPU" Dynamic Command Builder ----

function shellQuote(raw) {
  const s = String(raw ?? '');
  if (s.length > 0 && /^[a-zA-Z0-9._:/=-]+$/.test(s)) return s;
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

function shellQuoteHeader(headerLine) {
  const s = String(headerLine ?? '');
  if (/^[a-zA-Z0-9._:/= -]+$/.test(s)) return `"${s}"`;
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

function resolveCliEndpoints() {
  const room = sanitizeRoomName($('inpSwarmRoom')?.value, state.room || 'global');
  const rawInputUrl = ($('inpCoordUrl')?.value || '').trim().replace(/\/+$/, '');
  const fallbackOrigin = (location.protocol.startsWith('http') && !isGitHubPagesHost())
    ? location.origin
    : DEFAULT_EDGE_COORD_URL;
  const candidateUrl = rawInputUrl || fallbackOrigin;
  let parsed;
  try {
    parsed = new URL(candidateUrl);
  } catch {
    try {
      parsed = new URL(`http://${candidateUrl}`);
    } catch {
      parsed = new URL(fallbackOrigin);
    }
  }

  const isWorkersDev =
    (typeof location !== 'undefined' &&
      location.hostname.endsWith('.workers.dev') &&
      parsed.host === location.host) ||
    parsed.hostname.endsWith('.workers.dev');
  const isLocalhost = parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost';
  const roomPathSuffix = room !== 'global' ? `/room/${room}` : '';
  const roomQuerySuffix = room !== 'global' ? `?room=${encodeURIComponent(room)}` : '';

  let nativeCoord;
  if (isWorkersDev) {
    // Native Alien CLI (`acr_tls` P-256) connects over HTTP port 80 on `*.workers.dev` (whose leaf TLS cert uses P-384),
    // routing directly to the exact Cloudflare Edge SQLite Durable Object room on the first try.
    nativeCoord = `http://${parsed.host}${roomPathSuffix}`;
  } else if (isLocalhost && parsed.protocol === 'http:') {
    nativeCoord = parsed.host;
  } else if (parsed.protocol === 'http:') {
    nativeCoord = room !== 'global' ? `http://${parsed.host}${roomPathSuffix}` : parsed.host;
  } else {
    nativeCoord = `${parsed.protocol}//${parsed.host}${roomPathSuffix}`;
  }

  const webOrigin = isWorkersDev ? `https://${parsed.host}` : `${parsed.protocol}//${parsed.host}`;
  return {
    room,
    webOrigin,
    nativeCoord,
    isWorkersDev,
    isLocalhost,
    roomPathSuffix,
    roomQuerySuffix,
  };
}

function buildNativeWorkerCommand({ backend, workerId, dataPath, nativeCoord, token, cfg, innerSteps }) {
  const archParts = [
    ...(cfg.qkNorm ? ['--qk-norm'] : []),
    '--logit-softcap',
    cfg.logitSoftcap > 0 ? '30.0' : '0.0',
    '--window-size',
    String(cfg.windowSize),
    '--global-every',
    String(cfg.globalEvery),
  ];
  return [
    `./build/alien-dllm worker \\`,
    `  --coord ${shellQuote(nativeCoord)} \\`,
    `  --token ${shellQuote(token)} \\`,
    `  --worker-id ${shellQuote(workerId)} \\`,
    `  --preset wasm-swarm --objective ${shellQuote(cfg.objective)} \\`,
    `  ${archParts.join(' ')} \\`,
    `  --optim ${shellQuote(cfg.optim)} --sched ${shellQuote(cfg.sched)} \\`,
    `  --backend ${backend} --pull-q8 --compress q8-ef21 \\`,
    `  --inner-steps ${innerSteps} --batch 2 --max-rounds 20 \\`,
    `  --data ${dataPath}`,
  ].join('\n');
}

function buildCliCommandForTab(tab = state.cliTab) {
  const cfg = currentModelConfig();
  const innerSteps = Number($('selInnerSteps')?.value) || 4;
  const rawToken = ($('inpCoordToken')?.value || '').trim() || 'alien-dllm-dev-token';
  const ep = resolveCliEndpoints();
  const syncSummary =
    `Synced: ${cfg.objective.toUpperCase()} · ${cfg.optim} (${cfg.sched}) · H=${innerSteps} · ` +
    `QK=${cfg.qkNorm ? 'ON' : 'OFF'} · Cap=${cfg.logitSoftcap > 0 ? '30.0' : '0.0'} · ` +
    `W=${cfg.windowSize}`;

  if (tab === 'colab-cuda') {
    const cudaCmd = buildNativeWorkerCommand({
      backend: 'cuda',
      workerId: 'colab-cuda-0',
      dataPath: 'demo_corpus.bin',
      nativeCoord: ep.nativeCoord,
      token: rawToken,
      cfg,
      innerSteps,
    });
    const command = [
      `curl -fsSLO ${shellQuote(`${ep.webOrigin}/demo_corpus.bin`)}`,
      cudaCmd,
    ].join('\n\n');
    const hintHtml =
      `Downloads the matching 81.9K-token <code>demo_corpus.bin</code> shard from <code>${escapeHtml(ep.webOrigin)}/demo_corpus.bin</code> ` +
      `and joins room <code>${escapeHtml(ep.room)}</code> on NVIDIA GPU (<code>cuBLAS + Wave 2 fused CUDA</code>) as an amber <code>NATIVE · CUDA GPU</code> node.`;
    return { command, hintHtml, room: ep.room, syncSummary };
  }

  if (tab === 'node-status') {
    const statusUrl = `${ep.webOrigin}/v1/status${ep.roomQuerySuffix}`;
    const jsCfg = JSON.stringify({
      objective: cfg.objective,
      optim: cfg.optim,
      sched: cfg.sched,
      qkNorm: cfg.qkNorm,
      logitSoftcap: cfg.logitSoftcap,
      windowSize: cfg.windowSize,
      globalEvery: cfg.globalEvery,
    });
    const jsClient = JSON.stringify({
      baseUrl: ep.webOrigin,
      room: ep.room,
      token: rawToken,
      workerId: 'node-wasm-0',
      workerKind: 'wasm-node',
    }).replace(/'/g, '\\u0027');
    const nodeOneLiner = [
      `node --input-type=module -e '`,
      `import fs from "node:fs";`,
      `import { DllmWasmEngine, DllmMeshHttpClient, PRESET_WASM_SWARM } from "./web/dllm_wasm_sdk.mjs";`,
      `const eng = await DllmWasmEngine.create(fs.readFileSync("web/alien_dllm.wasm"));`,
      `eng.init({ ...PRESET_WASM_SWARM, ...${jsCfg} });`,
      `eng.loadTokens(fs.readFileSync("web/demo_corpus.bin"), 0);`,
      `const cli = new DllmMeshHttpClient(${jsClient});`,
      `let sp = await cli.syncPull(-1);`,
      `for (let r = 0; r < 5 && !sp.done; r++) {`,
      `  if (sp.hasWeights) eng.setWeightsQ8(sp.payload, false);`,
      `  const st = eng.trainRound({ round: sp.globalRound, rank: sp.assignedRank, world: sp.worldSize, shardStart: sp.shardStart, shardEnd: sp.shardEnd, innerSteps: ${innerSteps}, batchSize: 2 });`,
      `  await cli.pushPseudoGradFrame(eng.packPseudoGradQ8({ round: sp.globalRound, tokensProcessed: Math.round(st.tokensProcessed), meanLoss: st.meanLoss, workerId: "node-wasm-0" }));`,
      `  console.log("[node-wasm-0] round=" + sp.globalRound + " nelbo=" + st.meanLoss.toFixed(4) + " tok/s=" + Math.round(st.tokensPerSec));`,
      `  if (r + 1 < 5) sp = await cli.awaitNextRound(sp.globalRound);`,
      `}'`,
    ].join('\n');

    const command = [
      `# 1. Live room JSON telemetry via curl (any machine, zero compile)`,
      `curl -sH ${shellQuoteHeader(`Authorization: Bearer ${rawToken}`)} "${statusUrl}"`,
      ``,
      `# 2. Native Alien CLI live room status probe`,
      `./build/alien-dllm status --coord ${shellQuote(ep.nativeCoord)} --token ${shellQuote(rawToken)}`,
      ``,
      `# 3. Node.js 20+ zero-compile headless WASM v128 worker (5 outer rounds)`,
      nodeOneLiner,
    ].join('\n');
    const hintHtml =
      `Probe live room <code>${escapeHtml(ep.room)}</code> telemetry from any terminal via <code>curl</code> or <code>./build/alien-dllm status</code>, ` +
      `or contribute headless <code>alien_dllm.wasm</code> (v128 SIMD) compute with Node.js 20+ and zero native compilation.`;
    return { command, hintHtml, room: ep.room, syncSummary };
  }

  const command = buildNativeWorkerCommand({
    backend: 'blas',
    workerId: 'mac-amx-0',
    dataPath: 'web/demo_corpus.bin',
    nativeCoord: ep.nativeCoord,
    token: rawToken,
    cfg,
    innerSteps,
  });
  const tlsNote = ep.isWorkersDev
    ? ` Uses <code>http://${escapeHtml(ep.nativeCoord.replace(/^http:\/\//, ''))}</code> so Native Alien CLI (<code>acr_tls</code> P-256) connects directly to Cloudflare Edge (<code>*.workers.dev</code> P-384 cert) with zero TLS curve error.`
    : '';
  const hintHtml =
    `Runs Apple Accelerate AMX <code>cblas_sgemm</code> (<code>--backend blas</code>) with <code>3.5556×</code> bidirectional <code>Q8_0+EF21</code> compression and registers live in room <code>${escapeHtml(ep.room)}</code> as <code>NATIVE · AMX BLAS</code>.${tlsNote}` +
    (state.mode === 'connected' ? ' Tip: if you change <code>Objective</code> or <code>QK-Norm</code>, click <strong>Reset Global Run</strong> first so the room parameter layout matches.' : '');
  return { command, hintHtml, room: ep.room, syncSummary };
}

function renderCliGuideCard() {
  const codeEl = $('cliCommandText');
  if (!codeEl) return;
  const built = buildCliCommandForTab(state.cliTab);
  codeEl.textContent = built.command;
  const roomPill = $('cliRoomPill');
  if (roomPill) roomPill.textContent = `Room: ${built.room}`;
  const syncBadge = $('cliArchSyncBadge');
  if (syncBadge) syncBadge.textContent = built.syncSummary;
  const hintEl = $('cliGuideHint');
  if (hintEl) hintEl.innerHTML = built.hintHtml;
  document.querySelectorAll('#cliTabPills .seg-pill').forEach((btn) => {
    const isActive = btn.dataset.cliTab === state.cliTab;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
  });
}

async function copyActiveCliCommand() {
  const built = buildCliCommandForTab(state.cliTab);
  let copiedOk = false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(built.command);
      copiedOk = true;
    }
  } catch {}

  if (!copiedOk) {
    const ta = document.createElement('textarea');
    ta.value = built.command;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      copiedOk = document.execCommand('copy');
    } catch {}
    document.body.removeChild(ta);
  }

  const btn = $('btnCopyCliCmd');
  const toast = $('cliCopyToast');
  if (state.cliCopyTimer) clearTimeout(state.cliCopyTimer);
  if (btn) {
    btn.textContent = copiedOk ? '✓ Copied!' : 'Copy Failed';
    btn.classList.toggle('copied', copiedOk);
  }
  if (toast) {
    toast.textContent = copiedOk ? `✓ Copied (${built.room})!` : 'Clipboard unavailable';
    toast.classList.add('visible');
  }
  if (copiedOk) {
    logEvent(`[cli-guide] Copied ${state.cliTab} command for room "${built.room}" to clipboard.`);
  }
  state.cliCopyTimer = setTimeout(() => {
    if (btn) {
      btn.textContent = 'Copy Command';
      btn.classList.remove('copied');
    }
    if (toast) toast.classList.remove('visible');
    state.cliCopyTimer = null;
  }, 1800);
}

function updateButtonsForMode() {
  if (state.mode === 'connected') {
    $('btnStartSwarm').textContent = `Join Global Swarm (${state.sessionTag})`;
    $('btnResetGlobal').textContent = 'Reset Global Run';
    $('btnResetGlobal').disabled = !state.booted || state.resetUnsupportedOnCoord;
  } else {
    const targetRounds = Number($('selRounds').value) || 12;
    const resumable =
      !state.running &&
      state.serverlessSaved &&
      state.serverlessSaved.round > 0 &&
      state.serverlessSaved.round < targetRounds &&
      isCompatibleModelArch(state.serverlessSaved.modelConfig, currentModelConfig());
    $('btnStartSwarm').textContent = resumable
      ? `Resume In-Browser Swarm (R${state.serverlessSaved.round}/${targetRounds})`
      : 'Start In-Browser Swarm';
    $('btnResetGlobal').textContent = 'Reset Serverless Run';
    $('btnResetGlobal').disabled = !state.booted;
  }
}

// ---- Fallback Synthetic Shard (if opened directly via restricted file:// without local HTTP) ----

function buildFallbackShard(numTokens = 32768, vocabSize = 512) {
  const buf = new ArrayBuffer(16 + numTokens * 4);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  u8[0] = 0x44; u8[1] = 0x4c; u8[2] = 0x4c; u8[3] = 0x4d; // "DLLM"
  dv.setUint32(4, 1, true);
  dv.setBigUint64(8, BigInt(numTokens), true);
  const pattern = [437, 446, 262, 403, 15, 404, 285, 262, 406, 454, 500, 364, 17, 317, 503, 269, 365, 344, 314, 484, 17, 2];
  for (let i = 0; i < numTokens; i++) {
    const tid = pattern[i % pattern.length] % vocabSize;
    dv.setUint32(16 + i * 4, tid === 3 ? 4 : tid, true);
  }
  return new Uint8Array(buf);
}

async function spawnSwarmWorker() {
  const workerUrl = new URL('./worker.js', import.meta.url);
  try {
    return new Worker(workerUrl, { type: 'module' });
  } catch {
    const [sdkSrc, workerSrc] = await Promise.all([
      fetch(new URL('./dllm_wasm_sdk.mjs', import.meta.url)).then((r) => r.text()),
      fetch(workerUrl).then((r) => r.text()),
    ]);
    const sdkBlobUrl = URL.createObjectURL(new Blob([sdkSrc], { type: 'text/javascript' }));
    const patched = workerSrc.replace('./dllm_wasm_sdk.mjs', sdkBlobUrl);
    return new Worker(URL.createObjectURL(new Blob([patched], { type: 'text/javascript' })), { type: 'module' });
  }
}

function rpcCall(worker, payload, transfer = []) {
  return new Promise((resolve, reject) => {
    const reqId = state.reqSeq++;
    const onMsg = (ev) => {
      const d = ev.data || {};
      if (d.type === 'worker_state') {
        handleWorkerStateMsg(d);
        return;
      }
      if (d.reqId !== reqId) return;
      worker.removeEventListener('message', onMsg);
      if (d.type === 'error') reject(new Error(d.error || 'Worker RPC failed'));
      else resolve(d);
    };
    worker.addEventListener('message', onMsg);
    worker.postMessage({ ...payload, reqId }, transfer);
  });
}

// ---- Multi-Browser Peer Classification & Heterogeneous Node Grid ----

function classifyRemoteWorker(w, sortedIdx, worldFallback) {
  const id = String(w.id || `node-${sortedIdx}`);
  const idLow = id.toLowerCase();
  const kindLow = String(w.kind || '').toLowerCase();
  const sessPrefixMatch = id.match(/^([a-z]+-[0-9a-f]{4})-w\d+$/i);
  const isBrowserWasm =
    kindLow.startsWith('wasm') ||
    Boolean(sessPrefixMatch) ||
    idLow.startsWith('wasm-') ||
    idLow.startsWith('web-wasm-');

  const world = Math.max(1, Number(w.world) || worldFallback || 1);
  const rank = typeof w.rank === 'number' && w.rank >= 0 ? w.rank : sortedIdx;
  const shardStart = typeof w.shard_start === 'number'
    ? w.shard_start
    : Math.floor((rank * state.corpusTokens) / world);
  const shardEnd = typeof w.shard_end === 'number' && w.shard_end > 0
    ? w.shard_end
    : Math.floor(((rank + 1) * state.corpusTokens) / world);
  const hbMs = Math.max(0, Math.round(Number(w.hb_age_ms) || 0));

  if (isBrowserWasm) {
    const session = w.session
      ? String(w.session)
      : (sessPrefixMatch ? sessPrefixMatch[1].toLowerCase() : `peer-${id}`);
    let familyLabel = 'BROWSER WASM';
    if (kindLow.includes('safari') || idLow.startsWith('safari-')) familyLabel = 'SAFARI WASM';
    else if (kindLow.includes('chrome') || idLow.startsWith('chrome-')) familyLabel = 'CHROME WASM';
    else if (kindLow.includes('firefox') || idLow.startsWith('firefox-')) familyLabel = 'FIREFOX WASM';
    else if (kindLow.includes('edge') || idLow.startsWith('edge-')) familyLabel = 'EDGE WASM';
    else if (kindLow.includes('ios') || idLow.startsWith('ios-')) familyLabel = 'iOS MOBILE WASM';
    else if (kindLow.includes('android') || idLow.startsWith('android-')) familyLabel = 'ANDROID WASM';
    return {
      id,
      session,
      rank,
      world,
      alive: true,
      category: 'peer',
      kindLabel: `PEER · ${familyLabel}`,
      state: `PEER LIVE · HB ${hbMs}ms`,
      shardStart,
      shardEnd,
      tokPerSec: 0,
      tokens: Number(w.tokens) || 0,
      loss: Number(w.last_loss) || 0,
    };
  }

  let nativeLabel = 'AMX / GPU';
  if (kindLow.includes('cuda') || idLow.includes('cuda') || idLow.includes('gpu')) {
    nativeLabel = 'CUDA GPU';
  } else if (kindLow.includes('blas') || idLow.includes('amx')) {
    nativeLabel = 'AMX BLAS';
  }
  return {
    id,
    session: 'native-cli',
    rank,
    world,
    alive: true,
    category: 'native',
    kindLabel: `NATIVE · ${nativeLabel}`,
    state: `NATIVE · HB ${hbMs}ms`,
    shardStart,
    shardEnd,
    tokPerSec: 0,
    tokens: Number(w.tokens) || 0,
    loss: Number(w.last_loss) || 0,
  };
}

function computeSwarmCounts() {
  const localAlive = state.trainers.filter((t) => t.alive).length;
  const localDead = state.trainers.filter((t) => !t.alive).length;
  if (state.mode === 'serverless') {
    const browsers = localAlive > 0 ? 1 : 0;
    return {
      browsers,
      localAlive,
      peerAlive: 0,
      nativeAlive: 0,
      totalActive: localAlive,
      evicted: localDead,
    };
  }
  const peerAlive = state.peerBrowserNodes.length;
  const nativeAlive = state.nativeNodes.length;
  const totalActive = localAlive + peerAlive + nativeAlive;
  const peerSessions = new Set(state.peerBrowserNodes.map((p) => p.session));
  if (localAlive > 0) peerSessions.add(state.sessionTag);
  const browsers = Math.max(peerSessions.size, state.activeBrowserSessions || 0);
  const evicted = Math.max(localDead, state.remoteEvictedCount || 0);
  return {
    browsers,
    localAlive,
    peerAlive,
    nativeAlive,
    totalActive,
    evicted,
  };
}

function renderNodeGrid() {
  const grid = $('nodeGrid');
  const counts = computeSwarmCounts();
  const allNodes = state.mode === 'connected'
    ? [...state.trainers, ...state.peerBrowserNodes, ...state.nativeNodes]
    : [...state.trainers];

  if (state.mode === 'connected') {
    const parts = [
      `${counts.browsers} Browser${counts.browsers === 1 ? '' : 's'}`,
      `${counts.totalActive} Active`,
    ];
    if (counts.peerAlive > 0) parts.push(`${counts.peerAlive} Peer`);
    if (counts.nativeAlive > 0) parts.push(`${counts.nativeAlive} Native`);
    if (counts.evicted > 0) parts.push(`${counts.evicted} Evicted`);
    $('nodeCountBadge').textContent = parts.join(' · ');
  } else {
    $('nodeCountBadge').textContent = `${counts.localAlive} Local WASM · ${counts.evicted} Evicted`;
  }

  if (allNodes.length === 0) {
    const hint = state.mode === 'connected'
      ? `Observing room "${escapeHtml(state.room)}" — open this URL in Chrome, Safari, Firefox, or mobile and click "Join Global Swarm"!`
      : 'Click "Start In-Browser Swarm" to launch K parallel WASM v128 WebWorkers…';
    grid.innerHTML = `<div style="grid-column:1/-1;color:var(--soft);font-family:var(--mono);font-size:0.76rem;padding:14px 4px">${hint}</div>`;
    return;
  }

  grid.innerHTML = allNodes.map((n) => {
    const cls = !n.alive
      ? 'killed'
      : n.category === 'native'
        ? 'native'
        : n.category === 'peer'
          ? 'peer'
          : n.state === 'TRAIN H'
            ? 'train'
            : n.state === 'PUSH EF21'
              ? 'push'
              : 'ok';
    const shardTxt = (n.shardEnd > n.shardStart)
      ? `[${(n.shardStart / 1000).toFixed(1)}k..${(n.shardEnd / 1000).toFixed(1)}k)`
      : 'elastic shard';
    const perfTxt = n.tokPerSec > 0
      ? `${Math.round(n.tokPerSec).toLocaleString()} tok/s`
      : (n.tokens > 0 ? `${(n.tokens / 1000).toFixed(1)}k tok` : '— tok/s');
    const lossTxt = Number.isFinite(n.loss) && n.loss > 0 ? `NELBO ${n.loss.toFixed(3)}` : 'NELBO —';
    const safeId = escapeHtml(n.id);
    const safeKind = escapeHtml(n.kindLabel);
    const safeState = escapeHtml(n.alive ? (n.state || 'READY') : 'SIGKILL / EVICTED');
    return `<div class="node-tile ${cls}">
      <div class="nt-top">
        <span class="nt-id" title="${safeId}">${safeId}</span>
        <span class="nt-kind">${safeKind}</span>
      </div>
      <div class="nt-meta">${shardTxt}<br/>${perfTxt} · ${lossTxt}</div>
      <div class="nt-state">${safeState}</div>
    </div>`;
  }).join('');
}

function drawLossChart() {
  const canvas = $('lossCanvas');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(220, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 48, r: 18, t: 20, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  // Gridlines
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (ph * g) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
  }

  const pts = state.lossHistory;
  if (pts.length === 0) {
    ctx.fillStyle = '#667894';
    ctx.font = '12px ui-monospace, Menlo, monospace';
    const msg = state.mode === 'connected'
      ? `Room "${state.room}" at Round 0 — click "Join Global Swarm" in 1 or more browsers to stream live NELBO…`
      : 'Click "Start In-Browser Swarm" to plot live outer-round NELBO convergence…';
    ctx.fillText(msg, pad.l + 10, pad.t + ph / 2);
    ctx.restore();
    return;
  }

  const allVals = [];
  for (const p of pts) {
    if (Number.isFinite(p.valLoss)) allVals.push(p.valLoss);
    if (Number.isFinite(p.innerLoss)) allVals.push(p.innerLoss);
  }
  let yMin = Math.min(...allVals);
  let yMax = Math.max(...allVals);
  if (yMax - yMin < 0.25) {
    yMin -= 0.15;
    yMax += 0.15;
  } else {
    const m = (yMax - yMin) * 0.08;
    yMin -= m;
    yMax += m;
  }
  const xMin = Math.min(0, pts[0].round);
  const xMax = Math.max(state.maxRounds, pts[pts.length - 1].round, 1);
  const xSpan = Math.max(1, xMax - xMin);
  const xOf = (r) => pad.l + (Math.min(Math.max(r - xMin, 0), xSpan) / xSpan) * pw;
  const yOf = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

  // Y-axis labels
  ctx.fillStyle = '#93a5c2';
  ctx.font = '11px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'right';
  for (let g = 0; g <= 4; g++) {
    const val = yMax - ((yMax - yMin) * g) / 4;
    ctx.fillText(val.toFixed(2), pad.l - 6, pad.t + (ph * g) / 4 + 4);
  }
  ctx.textAlign = 'center';
  const stepR = Math.max(1, Math.ceil(xMax / 6));
  for (let r = 0; r <= xMax; r += stepR) {
    ctx.fillText(`R${r}`, xOf(r), h - 9);
  }

  // Chaos kill vertical markers
  for (const cm of state.chaosMarkers) {
    const cx = xOf(cm.round);
    ctx.save();
    ctx.strokeStyle = 'rgba(251, 113, 133, 0.78)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ph);
    ctx.stroke();
    ctx.fillStyle = '#fb7185';
    ctx.textAlign = 'left';
    ctx.fillText(`⚡ -${cm.killedCount} killed (quorum ok)`, Math.min(cx + 4, w - 155), pad.t + 13);
    ctx.restore();
  }

  const plotSeries = (key, color, glow) => {
    const valid = pts.filter((p) => Number.isFinite(p[key]));
    if (valid.length === 0) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.shadowColor = glow;
    ctx.shadowBlur = 8;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    valid.forEach((p, idx) => {
      const x = xOf(p.round);
      const y = yOf(p[key]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = color;
    for (const p of valid) {
      ctx.beginPath();
      ctx.arc(xOf(p.round), yOf(p[key]), 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  };

  plotSeries('innerLoss', '#34d399', 'rgba(52, 211, 153, 0.45)');
  plotSeries('valLoss', '#38bdf8', 'rgba(56, 189, 248, 0.55)');
  ctx.restore();
}

function updateKpiDisplay(valLoss, valPpl, aggTokPerSec) {
  const counts = computeSwarmCounts();
  $('kpiRound').textContent = `${state.currentRound} / ${state.maxRounds}`;

  if (state.mode === 'connected') {
    const nativeExtra = counts.nativeAlive > 0 ? ` + ${counts.nativeAlive} Native` : '';
    const quorumExtra = (state.remoteQuorumHave !== null && state.remoteQuorumNeed !== null)
      ? ` · Q ${state.remoteQuorumHave}/${state.remoteQuorumNeed}`
      : '';
    $('kpiQuorumSub').textContent =
      `${counts.browsers} Browser${counts.browsers === 1 ? '' : 's'}${nativeExtra} · ${counts.totalActive} Active Workers${quorumExtra}`;
  } else {
    $('kpiQuorumSub').textContent =
      `In-Tab Serverless: ${counts.localAlive} WASM WebWorkers`;
  }

  if (Number.isFinite(valLoss) && valLoss > 0) {
    $('kpiLoss').textContent = valLoss.toFixed(4);
    const initL = state.initialValLoss ?? valLoss;
    const initPpl = Math.exp(Math.min(20, initL));
    const curPpl = valPpl ?? Math.exp(Math.min(20, valLoss));
    const drop = curPpl > 0 ? (initPpl / curPpl).toFixed(2) : '1.00';
    $('kpiLossSub').textContent = `PPL ${initPpl.toFixed(1)} → ${curPpl.toFixed(1)} (${drop}× drop)`;
  } else if (state.lossHistory.length === 0) {
    $('kpiLoss').textContent = '—';
    $('kpiLossSub').textContent = 'Initial → Current PPL drop';
  }

  if (aggTokPerSec !== undefined) {
    $('kpiThroughput').textContent = `${Math.round(aggTokPerSec).toLocaleString()} tok/s`;
  }
  $('kpiTokensSub').textContent = `${state.totalTokensTrained.toLocaleString()} total tokens trained`;

  if (state.wireBytesActual > 0) {
    const ratio = state.wireBytesF32Equiv / state.wireBytesActual;
    $('kpiCompression').textContent = `${ratio.toFixed(4)}×`;
    $('kpiWireSub').textContent =
      `${fmtBytes(state.wireBytesActual)} Q8 vs ${fmtBytes(state.wireBytesF32Equiv)} FP32`;
  } else {
    $('kpiCompression').textContent = '3.5556×';
    $('kpiWireSub').textContent = '0 B sent vs 0 B FP32';
  }
}

// ---- Live 1000ms /v1/status Multi-Browser Peer Discovery & Telemetry Observer ----

function resetLocalTelemetryForFreshRun() {
  state.lossHistory = [];
  state.chaosMarkers = [];
  state.initialValLoss = null;
  state.currentRound = 0;
  state.totalTokensTrained = 0;
  state.wireBytesActual = 0;
  state.wireBytesF32Equiv = 0;
}

function applyRemoteCoordStatus(st) {
  if (!st || typeof st.round !== 'number' || state.mode !== 'connected') return;
  state.coordLive = true;

  const epochChanged =
    st.reset_epoch !== undefined &&
    state.lastResetEpoch !== null &&
    st.reset_epoch !== state.lastResetEpoch;
  const roundDropped =
    state.prevObservedCoordRound !== null &&
    st.round < state.prevObservedCoordRound;

  if (epochChanged || roundDropped) {
    resetLocalTelemetryForFreshRun();
    if (state.previewEngine && st.round === 0) {
      try {
        state.previewEngine.init(currentModelConfig());
        state.lastPreviewWeightsRound = 0;
        state.lastPreviewResetEpoch = st.reset_epoch ?? null;
      } catch {}
    }
    logEvent(`[reset] Global swarm room "${state.room}" reset to Round ${st.round} — re-anchoring chart & local workers!`);
    for (const t of state.trainers) {
      if (t.alive && t.worker) {
        t.worker.postMessage({
          type: 'coord_reset_epoch',
          resetEpoch: st.reset_epoch ?? `r0-${Date.now()}`,
        });
      }
    }
  }

  if (st.reset_epoch !== undefined) {
    state.lastResetEpoch = st.reset_epoch;
  }
  state.prevObservedCoordRound = st.round;

  state.currentRound = st.round;
  state.maxRounds = st.max_rounds || state.maxRounds;
  state.totalTokensTrained = st.total_tokens ?? state.totalTokensTrained;
  state.remoteEvictedCount = st.evicted_workers || 0;
  state.remoteQuorumHave = typeof st.quorum_have === 'number' ? st.quorum_have : null;
  state.remoteQuorumNeed = typeof st.quorum_need === 'number' ? st.quorum_need : null;

  const remoteWire = (st.wire_bytes_received || 0) + (st.wire_bytes_sent || 0);
  if (remoteWire > 0 || !state.running) {
    state.wireBytesActual = remoteWire;
    state.wireBytesF32Equiv = (st.uncompressed_bytes_equiv && st.wire_bytes_received)
      ? remoteWire * (32 / 9)
      : remoteWire * (32 / 9);
  }

  if (st.coord_ram_mode) {
    $('badgeCoordRam').textContent = `Coord RAM: ${st.coord_ram_mode}`;
  }

  const rawWorkers = Array.isArray(st.workers) ? [...st.workers] : [];
  rawWorkers.sort((a, b) => {
    if (typeof a.rank === 'number' && typeof b.rank === 'number') return a.rank - b.rank;
    return String(a.id || '').localeCompare(String(b.id || ''));
  });

  const localMap = new Map(state.trainers.map((t) => [t.id, t]));
  const peerNodes = [];
  const nativeNodes = [];
  const browserSessions = new Set();
  if (state.running && state.trainers.some((t) => t.alive)) {
    browserSessions.add(state.sessionTag);
  }

  rawWorkers.forEach((w, idx) => {
    const wid = String(w.id || '');
    const isThisBrowser =
      localMap.has(wid) ||
      (w.session && String(w.session) === state.sessionTag) ||
      wid.startsWith(`${state.sessionTag}-`);
    if (isThisBrowser) {
      browserSessions.add(state.sessionTag);
      const loc = localMap.get(wid);
      if (loc && loc.alive) {
        if (typeof w.shard_start === 'number' && typeof w.shard_end === 'number' && w.shard_end > w.shard_start) {
          loc.shardStart = w.shard_start;
          loc.shardEnd = w.shard_end;
        }
        if (typeof w.rank === 'number') loc.rank = w.rank;
      }
      return;
    }
    const remote = classifyRemoteWorker(w, idx, rawWorkers.length);
    if (remote.category === 'peer') {
      browserSessions.add(remote.session);
      peerNodes.push(remote);
    } else {
      nativeNodes.push(remote);
    }
  });

  state.peerBrowserNodes = peerNodes;
  state.nativeNodes = nativeNodes;
  state.activeBrowserSessions = typeof st.active_sessions === 'number'
    ? Math.max(browserSessions.size, st.active_sessions)
    : browserSessions.size;

  const localAggTps = state.running
    ? state.trainers.filter((t) => t.alive).reduce((s, t) => s + (t.tokPerSec || 0), 0)
    : undefined;

  if (Array.isArray(st.loss_history) && st.loss_history.length > 0) {
    if (state.initialValLoss === null) state.initialValLoss = st.loss_history[0];
    const startRound = Math.max(1, st.round - st.loss_history.length + 1);
    state.lossHistory = st.loss_history.map((l, idx) => ({
      round: startRound + idx,
      valLoss: l,
      innerLoss: l,
    }));
    const latest = st.loss_history[st.loss_history.length - 1];
    updateKpiDisplay(latest, Math.exp(Math.min(20, latest)), localAggTps);
  } else if (st.last_mean_loss > 0) {
    if (state.initialValLoss === null) state.initialValLoss = st.last_mean_loss;
    updateKpiDisplay(st.last_mean_loss, Math.exp(Math.min(20, st.last_mean_loss)), localAggTps);
  } else {
    updateKpiDisplay(undefined, undefined, localAggTps);
  }

  drawLossChart();
  renderNodeGrid();
}

async function syncPreviewWeightsFromCoord({ logSuccess = false } = {}) {
  if (state.mode !== 'connected' || state.previewWeightsInFlight || !state.wasmModule) return null;
  const url = currentCoordUrl();
  if (!url) return null;
  state.previewWeightsInFlight = true;
  try {
    const dl = await makeUiCoordClient(`${state.sessionTag}-weights`).fetchWeightsQ8();
    if (!dl || !dl.hasWeights || !dl.isQ8 || dl.payloadBytes <= 0) return null;
    if (!state.previewEngine) {
      state.previewEngine = await DllmWasmEngine.create(state.wasmModule);
      state.previewEngine.init(currentModelConfig());
      if (state.corpusBytes) state.previewEngine.loadTokens(state.corpusBytes, 0);
    }
    if (dl.payloadBytes === state.previewEngine.q8WireBytes()) {
      state.previewEngine.setWeightsQ8(dl.payload, false);
      state.lastPreviewWeightsRound = dl.globalRound;
      state.lastPreviewResetEpoch = state.lastResetEpoch;
      if (logSuccess) {
        logEvent(
          `[weights-sync] Loaded trained Round ${dl.globalRound} Q8_0 global snapshot ` +
          `(${fmtBytes(dl.payloadBytes)}, 0 worker leases) into live [MASK] Denoise preview.`,
        );
      }
      return dl;
    }
    return null;
  } catch (err) {
    // Graceful fallback when connected to a local CLI coordinator that does not expose GET /v1/weights-q8
    if (err?.status !== 404 && logSuccess) {
      logEvent(`[weights-sync info] Observer Q8 snapshot unavailable (${err?.message || err}); using local preview weights.`);
    }
    return null;
  } finally {
    state.previewWeightsInFlight = false;
  }
}

async function pollCoordObserverOnce() {
  if (state.mode !== 'connected' || state.observerInFlight) return null;
  const url = currentCoordUrl();
  if (!url) return null;
  state.observerInFlight = true;
  try {
    const st = await makeUiCoordClient().fetchStatus();
    applyRemoteCoordStatus(st);
    return st;
  } catch {
    return null;
  } finally {
    state.observerInFlight = false;
  }
}

function stopCoordObserver() {
  if (state.observerTimer) {
    clearTimeout(state.observerTimer);
    state.observerTimer = null;
  }
}

function ensureCoordObserver() {
  stopCoordObserver();
  if (state.mode !== 'connected') return;
  const tick = async () => {
    if (state.mode !== 'connected') return;
    await pollCoordObserverOnce();
    if (state.mode !== 'connected') return;
    const intervalMs = state.running ? 350 : 1000;
    state.observerTimer = setTimeout(tick, intervalMs);
  };
  state.observerTimer = setTimeout(tick, state.running ? 350 : 1000);
}

// ---- Parallel [MASK] Unmasking Visualizer ----

function renderDenoiseStep(stepIdx) {
  const snaps = state.denoiseSnapshots;
  const stage = $('tokenStage');
  if (!snaps || snaps.length === 0 || !state.vocab) {
    stage.innerHTML = '<span style="color:var(--soft)">Ready to visualize parallel iterative [MASK] crystallization…</span>';
    return;
  }
  const idx = Math.max(0, Math.min(stepIdx, snaps.length - 1));
  const cur = snaps[idx];
  const prev = idx > 0 ? snaps[idx - 1] : null;
  const maskId = state.vocab.maskId;
  let masksLeft = 0;

  stage.innerHTML = cur.map((tid, pos) => {
    const isPrompt = pos < state.denoisePromptLen;
    const isMask = tid === maskId;
    if (isMask) masksLeft += 1;
    const newlyUnmasked = !isPrompt && !isMask && prev && prev[pos] === maskId;
    const cls = isPrompt ? 'prompt' : isMask ? 'mask' : newlyUnmasked ? 'fresh' : 'settled';
    const rawText = isMask ? '[MASK]' : state.vocab.decodeTokens([tid]).replace(/\n/g, '↵');
    const safe = escapeHtml(rawText);
    return `<span class="tok-chip ${cls}" title="pos=${pos} id=${tid}">${safe || '·'}</span>`;
  }).join('');

  $('denoiseStepLabel').textContent = `Step ${idx} / ${snaps.length - 1}`;
  $('denoiseMasksLeft').textContent = `${masksLeft} [MASK] remaining`;
  $('rngDenoiseStep').max = String(snaps.length - 1);
  $('rngDenoiseStep').value = String(idx);
  $('rngDenoiseStep').disabled = snaps.length <= 1;
}

function playDenoiseTrajectory(denoiseResult, promptLen) {
  if (!denoiseResult || !Array.isArray(denoiseResult.snapshots)) return;
  if (state.denoiseAnimTimer) clearInterval(state.denoiseAnimTimer);
  state.denoiseSnapshots = denoiseResult.snapshots;
  state.denoisePromptLen = promptLen;
  let s = 0;
  renderDenoiseStep(0);
  state.denoiseAnimTimer = setInterval(() => {
    s += 1;
    if (s >= state.denoiseSnapshots.length) {
      clearInterval(state.denoiseAnimTimer);
      state.denoiseAnimTimer = null;
      return;
    }
    renderDenoiseStep(s);
  }, 150);
}

async function runManualDenoise() {
  const promptText = $('inpDenoisePrompt').value.trim();
  const promptIds = state.vocab.encode(promptText).slice(0, 12);
  const genLen = Math.max(8, 32 - promptIds.length);
  const steps = Math.min(12, genLen);

  if (state.coordWorker && state.running) {
    const res = await rpcCall(state.coordWorker, {
      type: 'sample_denoise',
      promptIds,
      genLen,
      denoiseSteps: steps,
      temp: 0.35,
      seed: Math.floor(Math.random() * 10000),
    });
    playDenoiseTrajectory(res.denoise, promptIds.length);
    return;
  }
  if (!state.previewEngine) {
    state.previewEngine = await DllmWasmEngine.create(state.wasmModule);
    state.previewEngine.init(currentModelConfig());
  }
  const res = state.previewEngine.sampleDenoise({
    promptIds,
    genLen,
    denoiseSteps: steps,
    temp: 0.35,
    seed: Math.floor(Math.random() * 10000),
  });
  playDenoiseTrajectory(res, promptIds.length);
}

// ---- Swarm Execution Engine (Mode 1 Multi-Browser Connected & Mode 2 Serverless) ----

function handleWorkerStateMsg(msg) {
  const t = state.trainers.find((x) => x.id === msg.workerId);
  if (!t || !t.alive) return;
  t.state = msg.state;
  if (typeof msg.rank === 'number') t.rank = msg.rank;
  if (msg.shardStart !== undefined) t.shardStart = msg.shardStart;
  if (msg.shardEnd !== undefined) t.shardEnd = msg.shardEnd;
  if (msg.loss !== undefined) t.loss = msg.loss;
  if (msg.tokensPerSec !== undefined) t.tokPerSec = msg.tokensPerSec;
  renderNodeGrid();
}

function terminateTrainingWorkers({ clearTrainers = false } = {}) {
  if (state.coordWorker) {
    try { state.coordWorker.terminate(); } catch {}
    state.coordWorker = null;
  }
  for (const t of state.trainers) {
    if (t.worker) {
      try { t.worker.postMessage({ type: 'stop' }); } catch {}
      try { t.worker.terminate(); } catch {}
      t.worker = null;
    }
  }
  if (clearTrainers) {
    state.trainers = [];
  }
}

async function startServerlessSwarm() {
  stopCoordObserver();
  const K = Number($('selWorkers').value) || 8;
  const maxRounds = Number($('selRounds').value) || 12;
  const innerSteps = Number($('selInnerSteps').value) || 4;
  const batchSize = 2;
  const modelConfig = currentModelConfig();

  state.maxRounds = maxRounds;
  let resumeCkpt = state.serverlessSaved;
  if (!resumeCkpt && !state.wasDuplicateTab) {
    resumeCkpt = await loadServerlessCheckpointFromIdb(state.sessionTag);
  }
  const canResume = Boolean(
    resumeCkpt &&
    Number.isInteger(resumeCkpt.round) &&
    resumeCkpt.round > 0 &&
    resumeCkpt.round < maxRounds &&
    resumeCkpt.weightsQ8 &&
    resumeCkpt.weightsQ8.byteLength > 0 &&
    isCompatibleModelArch(resumeCkpt.modelConfig, modelConfig),
  );

  const startRound = canResume ? resumeCkpt.round : 0;
  if (canResume) {
    state.currentRound = startRound;
    state.initialValLoss = resumeCkpt.initialValLoss ?? state.initialValLoss;
    state.lossHistory = Array.isArray(resumeCkpt.lossHistory) ? [...resumeCkpt.lossHistory] : [];
    state.totalTokensTrained = Number(resumeCkpt.totalTokensTrained) || 0;
    state.wireBytesActual = Number(resumeCkpt.wireBytesActual) || 0;
    state.wireBytesF32Equiv = Number(resumeCkpt.wireBytesF32Equiv) || 0;
    state.chaosMarkers = Array.isArray(resumeCkpt.chaosMarkers) ? [...resumeCkpt.chaosMarkers] : [];
  } else {
    resetLocalTelemetryForFreshRun();
    state.serverlessSaved = null;
    await clearServerlessCheckpointFromIdb(state.sessionTag);
  }

  state.peerBrowserNodes = [];
  state.nativeNodes = [];
  $('badgeCoordRam').textContent = 'Coord RAM: O(P) In-Tab WASM';

  setStatus(
    'busy',
    startRound > 0
      ? `Resuming Mode 2 Serverless Swarm from Round ${startRound}/${maxRounds} across ${K} WASM v128 WebWorkers (${state.sessionTag})…`
      : `Spawning 1 WASM O(P) Coordinator + ${K} parallel WASM v128 WebWorkers (${state.sessionTag})…`,
  );
  logEvent(
    startRound > 0
      ? `Resuming Mode 2 In-Browser Serverless Swarm (${state.sessionTag}) from Round ${startRound}/${maxRounds}: K=${K} WebWorkers, obj=${modelConfig.objective}, optim=${modelConfig.optim}`
      : `Spawning Mode 2 In-Browser Serverless Swarm (${state.sessionTag}): K=${K} WebWorkers, obj=${modelConfig.objective}, optim=${modelConfig.optim}`,
  );

  state.coordWorker = await spawnSwarmWorker();
  const corpusCopy0 = state.corpusBytes.slice().buffer;
  const resumeWeightsBuf = canResume ? resumeCkpt.weightsQ8.slice().buffer : null;
  const coordTransfers = resumeWeightsBuf ? [corpusCopy0, resumeWeightsBuf] : [corpusCopy0];
  const coordInit = await rpcCall(state.coordWorker, {
    type: 'init',
    role: 'coordinator',
    workerId: `${state.sessionTag}-coord`,
    rank: 0,
    startRound,
    initWeightsQ8: resumeWeightsBuf,
    wasmModuleOrBytes: state.wasmModule,
    modelConfig,
    corpusBytes: corpusCopy0,
  }, coordTransfers);

  updateArchSummary(coordInit.paramCount);
  let currentWeightsQ8 = new Uint8Array(coordInit.initQ8Buffer);
  if (state.previewEngine && currentWeightsQ8.byteLength === state.previewEngine.q8WireBytes()) {
    state.previewEngine.setWeightsQ8(currentWeightsQ8, false);
  }
  if (coordInit.initEval) {
    if (startRound === 0) {
      state.initialValLoss = coordInit.initEval.loss;
      state.lossHistory.push({ round: 0, valLoss: coordInit.initEval.loss, innerLoss: coordInit.initEval.loss });
    } else if (state.initialValLoss === null) {
      state.initialValLoss = state.lossHistory.length > 0 ? state.lossHistory[0].valLoss : coordInit.initEval.loss;
    }
    updateKpiDisplay(coordInit.initEval.loss, coordInit.initEval.perplexity, 0);
    drawLossChart();
  }

  state.trainers = [];
  const initPromises = [];
  for (let i = 0; i < K; i++) {
    const w = await spawnSwarmWorker();
    const wid = `${state.sessionTag}-w${String(i).padStart(2, '0')}`;
    const node = {
      id: wid,
      rank: i,
      worker: w,
      alive: true,
      category: 'local',
      kindLabel: 'THIS · WASM v128',
      state: 'INIT',
      shardStart: 0,
      shardEnd: 0,
      tokPerSec: 0,
      loss: 0,
    };
    state.trainers.push(node);
    const shardCopy = state.corpusBytes.slice().buffer;
    initPromises.push(
      rpcCall(w, {
        type: 'init',
        role: 'trainer',
        workerId: wid,
        rank: i,
        startRound,
        wasmModuleOrBytes: state.wasmModule,
        modelConfig,
        corpusBytes: shardCopy,
      }, [shardCopy]).then(() => { node.state = 'READY'; }),
    );
  }
  renderNodeGrid();
  await Promise.all(initPromises);
  renderNodeGrid();
  $('btnChaosKill').disabled = false;

  const promptIds = state.vocab.encode($('inpDenoisePrompt').value.trim()).slice(0, 12);

  for (let r = startRound; r < maxRounds && state.running; r++) {
    const liveNodes = state.trainers.filter((t) => t.alive);
    if (liveNodes.length === 0) {
      logEvent('[halt] All workers terminated; stopping swarm.');
      break;
    }
    const world = liveNodes.length;
    const minQuorum = Math.max(1, Math.ceil(world * 0.75));
    setStatus('busy', `Outer Round ${r + 1}/${maxRounds}: Training H=${innerSteps} inner steps across ${world} concurrent WASM WebWorkers (quorum=${minQuorum})…`);

    const tRound0 = performance.now();
    const roundPromises = liveNodes.map((node, denseRank) => {
      const s0 = Math.floor((denseRank * state.corpusTokens) / world);
      const s1 = Math.floor(((denseRank + 1) * state.corpusTokens) / world);
      node.shardStart = s0;
      node.shardEnd = s1;
      node.state = 'PULL Q8';
      const wCopy = currentWeightsQ8.slice().buffer;
      return rpcCall(node.worker, {
        type: 'train_local_round',
        round: r,
        assignedRank: denseRank,
        worldSize: world,
        shardStart: s0,
        shardEnd: s1,
        innerSteps,
        batchSize,
        weightsQ8Buffer: wCopy,
        resetInnerOpt: false,
      }, [wCopy]).then((res) => {
        node.loss = res.stats.meanLoss;
        node.tokPerSec = res.stats.tokensPerSec;
        node.state = 'QUORUM OK';
        renderNodeGrid();
        return res;
      }).catch((err) => ({ dropped: true, workerId: node.id, error: err?.message }));
    });

    renderNodeGrid();
    const settled = await Promise.all(roundPromises);
    if (!state.running) break;

    const validContribs = settled.filter((x) => x && !x.dropped && x.pgQ8Buffer);
    if (validContribs.length === 0) break;

    let roundActualBytes = 0;
    let roundF32Bytes = 0;
    const coordInputs = [];
    const transfers = [];
    for (const c of validContribs) {
      roundActualBytes += c.pullWireBytes + c.pushWireBytes;
      roundF32Bytes += c.f32EquivBytes;
      coordInputs.push({
        workerId: c.workerId,
        tokensProcessed: Math.round(c.stats.tokensProcessed),
        meanLoss: c.stats.meanLoss,
        staleness: 0,
        pgQ8Buffer: c.pgQ8Buffer,
      });
      transfers.push(c.pgQ8Buffer);
    }

    const doSample = (r === startRound || (r + 1) % 3 === 0 || r + 1 === maxRounds);
    const outerRes = await rpcCall(state.coordWorker, {
      type: 'coord_outer_step',
      round: r,
      contributions: coordInputs,
      outerLr: 0.75,
      outerMu: 0.85,
      evalBatches: 4,
      samplePromptIds: doSample ? promptIds : null,
      sampleGenLen: Math.max(8, 32 - promptIds.length),
      sampleSteps: 10,
    }, transfers);

    const wallSec = Math.max(1e-3, (performance.now() - tRound0) / 1000.0);
    const aggTokPerSec = outerRes.roundTokens / wallSec;
    currentWeightsQ8 = new Uint8Array(outerRes.nextWeightsQ8Buffer);
    if (state.previewEngine && currentWeightsQ8.byteLength === state.previewEngine.q8WireBytes()) {
      state.previewEngine.setWeightsQ8(currentWeightsQ8, false);
    }

    state.currentRound = outerRes.round;
    state.totalTokensTrained += outerRes.roundTokens;
    state.wireBytesActual += roundActualBytes;
    state.wireBytesF32Equiv += roundF32Bytes;
    state.lossHistory.push({
      round: outerRes.round,
      valLoss: outerRes.valLoss,
      innerLoss: outerRes.meanInnerLoss,
    });

    const stillIncomplete = state.currentRound < maxRounds;
    const ckpt = {
      round: state.currentRound,
      maxRounds,
      modelConfig,
      weightsQ8: currentWeightsQ8.slice(),
      initialValLoss: state.initialValLoss,
      lossHistory: [...state.lossHistory],
      totalTokensTrained: state.totalTokensTrained,
      wireBytesActual: state.wireBytesActual,
      wireBytesF32Equiv: state.wireBytesF32Equiv,
      chaosMarkers: [...state.chaosMarkers],
      wasRunning: Boolean(state.running && stillIncomplete),
    };
    state.serverlessSaved = ckpt;
    await saveServerlessCheckpointToIdb(ckpt);

    updateKpiDisplay(outerRes.valLoss, outerRes.valPerplexity, aggTokPerSec);
    drawLossChart();
    logEvent(
      `[round ${outerRes.round}/${maxRounds}] quorum=${validContribs.length}/${world} · ` +
      `inner_loss=${outerRes.meanInnerLoss.toFixed(4)} · val_nelbo=${outerRes.valLoss.toFixed(4)} ` +
      `(PPL ${outerRes.valPerplexity.toFixed(1)}) · ${Math.round(aggTokPerSec).toLocaleString()} tok/s`,
    );

    if (outerRes.denoise) {
      playDenoiseTrajectory(outerRes.denoise, promptIds.length);
    }
  }

  if (state.running && !state.pageUnloading) {
    if (state.currentRound >= maxRounds) {
      state.wasRunning = false;
      saveUiState();
      if (state.serverlessSaved) {
        state.serverlessSaved.wasRunning = false;
        await saveServerlessCheckpointToIdb(state.serverlessSaved);
      }
    }
    setStatus('ready', `Completed ${state.currentRound} decentralized outer DiLoCo rounds (${state.totalTokensTrained.toLocaleString()} tokens, 3.5556× Q8_0+EF21).`);
  }
}

async function startConnectedHybridSwarm() {
  const K = Number($('selWorkers').value) || 8;
  const innerSteps = Number($('selInnerSteps').value) || 4;
  const coordUrl = currentCoordUrl();
  const token = currentCoordToken();
  const room = currentRoom();
  const modelConfig = currentModelConfig();

  const probeClient = makeUiCoordClient();
  const initStatus = await probeClient.fetchStatus();
  applyRemoteCoordStatus(initStatus);
  ensureCoordObserver();

  logEvent(
    `[join] Browser ${state.sessionTag} (${state.workerKind}) joining room "${room}" at ${coordUrl} ` +
    `with K=${K} WebWorkers (round=${state.currentRound}/${state.maxRounds}, ram=${initStatus.coord_ram_mode || 'O(P)-streaming'})`,
  );
  setStatus('busy', `Browser ${state.sessionTag} training in room "${room}" with ${K} WASM v128 WebWorkers alongside peer browsers & native nodes…`);

  state.trainers = [];
  const promptIds = state.vocab.encode($('inpDenoisePrompt').value.trim()).slice(0, 12);

  // Spawn & initialize all K local WebWorkers in parallel so they register together inside the grace window!
  const spawned = [];
  for (let i = 0; i < K; i++) {
    const w = await spawnSwarmWorker();
    const wid = `${state.sessionTag}-w${String(i).padStart(2, '0')}`;
    const node = {
      id: wid,
      rank: -1,
      worker: w,
      alive: true,
      category: 'local',
      kindLabel: 'THIS · WASM v128',
      state: 'INIT',
      shardStart: 0,
      shardEnd: 0,
      tokPerSec: 0,
      loss: 0,
    };
    state.trainers.push(node);

    w.addEventListener('message', (ev) => {
      const d = ev.data || {};
      if (d.type === 'connected_round_telemetry') {
        node.rank = d.rank;
        node.shardStart = d.shardStart;
        node.shardEnd = d.shardEnd;
        node.loss = d.stats.meanLoss;
        node.tokPerSec = d.stats.tokensPerSec;
        const aggTps = state.trainers.filter((t) => t.alive).reduce((s, t) => s + (t.tokPerSec || 0), 0);
        updateKpiDisplay(undefined, undefined, aggTps);
        renderNodeGrid();
      } else if (d.type === 'worker_reset_detected') {
        logEvent(`[re-anchor] ${d.workerId} detected global round reset -> pulled fresh Round ${d.round} weights`);
      }
    });

    const shardCopy = state.corpusBytes.slice().buffer;
    spawned.push(
      rpcCall(w, {
        type: 'init',
        role: 'trainer',
        workerId: wid,
        rank: -1,
        wasmModuleOrBytes: state.wasmModule,
        modelConfig,
        corpusBytes: shardCopy,
      }, [shardCopy]).then(() => ({ w, node, idx: i })),
    );
  }

  renderNodeGrid();
  const readyWorkers = await Promise.all(spawned);
  $('btnChaosKill').disabled = false;

  const runPromises = readyWorkers.map(({ w, node, idx }) =>
    rpcCall(w, {
      type: 'run_connected_loop',
      coordUrl,
      token,
      room,
      workerKind: state.workerKind,
      browserSession: state.sessionTag,
      expectedSessionWorkers: K,
      preferredRank: -1,
      initialResetEpoch: state.lastResetEpoch,
      innerSteps,
      batchSize: 2,
      maxRounds: 0,
      pullQ8: true,
      samplePromptIds: idx === 0 ? promptIds : null,
      sampleGenLen: Math.max(8, 32 - promptIds.length),
      sampleSteps: 10,
    }).then((fin) => {
      node.state = 'FINISHED';
      node.tokPerSec = 0;
      if (fin?.finalDenoise) playDenoiseTrajectory(fin.finalDenoise, promptIds.length);
      return fin;
    }).catch(() => ({ dropped: true })),
  );

  const settledRuns = await Promise.all(runPromises);
  const finalStatus = await pollCoordObserverOnce();

  if (state.running && !state.pageUnloading) {
    const coordDone = Boolean(finalStatus?.done) || settledRuns.some((r) => Boolean(r?.reachedCoordDone));
    if (coordDone) {
      state.wasRunning = false;
      saveUiState();
      await syncPreviewWeightsFromCoord({ logSuccess: false });
    }
    setStatus('ready', `Global Swarm room "${room}" completed ${state.currentRound} outer DiLoCo rounds! Click "Reset Global Run" to start a new run.`);
  }
}

function triggerChaosKill25Pct() {
  const alive = state.trainers.filter((t) => t.alive);
  if (alive.length <= 1) return;
  const killCount = Math.max(1, Math.floor(alive.length * 0.25));
  const victims = alive.slice(-killCount);
  for (const v of victims) {
    v.alive = false;
    v.state = 'SIGKILL / EVICTED';
    v.tokPerSec = 0;
    if (v.worker) {
      try { v.worker.terminate(); } catch {}
      v.worker = null;
    }
  }
  const counts = computeSwarmCounts();
  state.chaosMarkers.push({ round: state.currentRound + 0.5, killedCount: killCount });
  logEvent(
    `⚡ CHAOS KILL (${state.sessionTag}): Terminated ${killCount} local WebWorkers (${victims.map((v) => v.id).join(', ')}). ` +
    `Surviving swarm (${counts.totalActive} active workers across ${counts.browsers} browser(s)) continuing without stall!`,
  );
  renderNodeGrid();
  drawLossChart();
  if (state.trainers.filter((t) => t.alive).length <= 1) {
    $('btnChaosKill').disabled = true;
  }
}

async function handleResetServerlessSwarm() {
  if (state.running) {
    state.running = false;
    terminateTrainingWorkers({ clearTrainers: true });
    $('btnStartSwarm').disabled = false;
    $('btnStopSwarm').disabled = true;
    $('btnChaosKill').disabled = true;
    $('inpSwarmRoom').disabled = false;
  }
  state.wasRunning = false;
  state.serverlessSaved = null;
  await clearServerlessCheckpointFromIdb(state.sessionTag);
  resetLocalTelemetryForFreshRun();
  state.trainers = [];
  state.maxRounds = Number($('selRounds').value) || 12;
  if (state.previewEngine) {
    const paramCount = state.previewEngine.init(currentModelConfig());
    updateArchSummary(paramCount);
  }
  saveUiState();
  updateButtonsForMode();
  updateKpiDisplay(undefined, undefined, 0);
  $('kpiLoss').textContent = '—';
  $('kpiLossSub').textContent = 'Initial → Current PPL drop';
  drawLossChart();
  renderNodeGrid();
  await runManualDenoise();
  logEvent('[reset ok] Cleared Mode 2 serverless IndexedDB checkpoint & reset to Round 0.');
  setStatus('ready', `Serverless swarm reset to Round 0 (${state.sessionTag}) — click "Start In-Browser Swarm" to train.`);
}

async function handleResetGlobalSwarm() {
  if (state.mode !== 'connected') {
    await handleResetServerlessSwarm();
    return;
  }
  const room = currentRoom();
  const cfg = currentModelConfig();
  const maxRounds = Number($('selRounds').value) || 200;
  $('btnResetGlobal').disabled = true;
  try {
    const res = await makeUiCoordClient().resetSwarm({
      objective: cfg.objective,
      max_rounds: Math.max(maxRounds, 64),
      qk_norm: cfg.qkNorm,
      logit_softcap: cfg.logitSoftcap,
      window_size: cfg.windowSize,
      global_every: cfg.globalEvery,
      seed: Math.floor(Math.random() * 9000) + 42,
    });
    resetLocalTelemetryForFreshRun();
    if (!state.running) {
      state.wasRunning = false;
      saveUiState();
    }
    if (res?.reset_epoch !== undefined) {
      state.lastResetEpoch = res.reset_epoch;
      for (const t of state.trainers) {
        if (t.alive && t.worker) {
          t.worker.postMessage({ type: 'coord_reset_epoch', resetEpoch: res.reset_epoch });
        }
      }
    }
    if (state.previewEngine) {
      state.previewEngine.init(currentModelConfig());
      state.lastPreviewWeightsRound = 0;
      state.lastPreviewResetEpoch = state.lastResetEpoch;
    }
    state.prevObservedCoordRound = 0;
    updateKpiDisplay(undefined, undefined, state.running ? 0 : undefined);
    drawLossChart();
    await pollCoordObserverOnce();
    if (!state.running) {
      await runManualDenoise();
    }
    logEvent(`[reset ok] Global swarm room "${room}" reset to Round 0 (all connected browsers auto-reanchored)!`);
    if (!state.running) {
      setStatus('ready', `Room "${room}" reset to Round 0 — click "Join Global Swarm (${state.sessionTag})" to train!`);
    }
  } catch (err) {
    if (err?.status === 404) {
      state.resetUnsupportedOnCoord = true;
      logEvent('[reset info] Connected CLI coordinator does not expose POST /v1/reset (restart CLI process to reset; Cloudflare Edge DO supports live 1-click reset).');
      setStatus('ready', 'Local CLI coordinator uses fixed CLI rounds (live POST /v1/reset is an Edge DO feature).');
    } else {
      logEvent(`[reset error] ${err?.message || err}`);
      setStatus('err', `Reset failed: ${err?.message || err}`);
    }
  } finally {
    updateButtonsForMode();
  }
}

// ---- Mode Switching, Swarm Launcher, Boot & Event Wiring ----

function applyModeDom(mode) {
  state.mode = mode;
  document.querySelectorAll('#modePills .seg-pill').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  $('coordConnBar').classList.toggle('visible', mode === 'connected');
  updateSessionBadge();
  updateButtonsForMode();
  renderCliGuideCard();
}

async function setMode(mode) {
  applyModeDom(mode);
  saveUiState();
  renderNodeGrid();
  drawLossChart();
  if (mode === 'connected') {
    const st = await pollCoordObserverOnce();
    ensureCoordObserver();
    if (st && st.round > 0) {
      const dl = await syncPreviewWeightsFromCoord({ logSuccess: true });
      if (dl) await runManualDenoise();
    }
  } else {
    stopCoordObserver();
    if (!state.serverlessSaved && !state.wasDuplicateTab) {
      const savedS = await loadServerlessCheckpointFromIdb(state.sessionTag);
      if (savedS && savedS.round > 0 && state.previewEngine && savedS.weightsQ8?.byteLength === state.previewEngine.q8WireBytes()) {
        state.serverlessSaved = savedS;
        state.currentRound = savedS.round;
        state.maxRounds = savedS.maxRounds || (Number($('selRounds').value) || 12);
        state.initialValLoss = savedS.initialValLoss ?? null;
        state.lossHistory = Array.isArray(savedS.lossHistory) ? [...savedS.lossHistory] : [];
        state.totalTokensTrained = Number(savedS.totalTokensTrained) || 0;
        state.wireBytesActual = Number(savedS.wireBytesActual) || 0;
        state.wireBytesF32Equiv = Number(savedS.wireBytesF32Equiv) || 0;
        state.chaosMarkers = Array.isArray(savedS.chaosMarkers) ? [...savedS.chaosMarkers] : [];
        state.previewEngine.setWeightsQ8(savedS.weightsQ8, false);
        const latestLoss = state.lossHistory.length > 0
          ? state.lossHistory[state.lossHistory.length - 1].valLoss
          : undefined;
        updateKpiDisplay(latestLoss, latestLoss ? Math.exp(Math.min(20, latestLoss)) : undefined, 0);
        updateButtonsForMode();
        drawLossChart();
        await runManualDenoise();
      }
    }
  }
}

async function startSwarm() {
  if (state.running) return;
  terminateTrainingWorkers({ clearTrainers: true });
  state.running = true;
  state.wasRunning = true;
  saveUiState();
  $('btnStartSwarm').disabled = true;
  $('btnStopSwarm').disabled = false;
  $('inpSwarmRoom').disabled = true;
  try {
    if (state.mode === 'connected') {
      await startConnectedHybridSwarm();
    } else {
      await startServerlessSwarm();
    }
  } catch (err) {
    if (!state.pageUnloading) {
      setStatus('err', `Swarm error: ${err?.message || err}`);
      logEvent(`[error] ${err?.message || err}`);
      state.wasRunning = false;
      saveUiState();
    }
  } finally {
    if (state.pageUnloading) return;
    const wasConnected = state.mode === 'connected';
    state.running = false;
    terminateTrainingWorkers({ clearTrainers: wasConnected });
    $('btnStartSwarm').disabled = false;
    $('btnStopSwarm').disabled = true;
    $('btnChaosKill').disabled = true;
    $('inpSwarmRoom').disabled = false;
    updateButtonsForMode();
    if (wasConnected) {
      renderNodeGrid();
      ensureCoordObserver();
    }
  }
}

async function boot() {
  try {
    const t0 = performance.now();

    // Run 60ms BroadcastChannel duplicate-tab collision guard in parallel with WASM & shard fetches!
    const tabIdentityPromise = resolveTabSessionIdentity({
      storageKey: 'dllm_tab_session_v1',
      channelName: 'dllm_tab_claim_v1',
      timeoutMs: 60,
    });
    const wasmRespPromise = fetch(new URL('./alien_dllm.wasm', import.meta.url));
    const tShard = performance.now();
    const corpusPairPromise = Promise.all([
      fetch(new URL('./demo_corpus.bin', import.meta.url)),
      fetch(new URL('./vocab.json', import.meta.url)),
    ]).catch(() => [null, null]);

    const [tabIdent, wasmResp, [shardResp, vocabResp]] = await Promise.all([
      tabIdentityPromise,
      wasmRespPromise,
      corpusPairPromise,
    ]);

    state.browserFamily = tabIdent.browserFamily;
    state.sessionTag = tabIdent.sessionTag;
    state.workerKind = tabIdent.workerKind;
    state.wasRestoredSession = Boolean(tabIdent.wasRestoredSession);
    state.wasDuplicateTab = Boolean(tabIdent.wasDuplicateTab);
    state.releaseClaimChannel = tabIdent.releaseClaimChannel;

    const savedUi = loadSavedUiState();
    if (location.protocol.startsWith('http')) {
      $('inpCoordUrl').value = isGitHubPagesHost() ? DEFAULT_EDGE_COORD_URL : location.origin;
    }
    applySavedUiControls(savedUi);
    $('inpSwarmRoom').value = state.room;
    syncRoomToUrlQuery(state.room);
    updateSessionBadge();

    if (state.wasDuplicateTab) {
      saveUiState();
      logEvent(`[tab-guard] Duplicate tab detected via BroadcastChannel — assigned fresh session ${state.sessionTag} (zero session collision).`);
    } else if (state.wasRestoredSession) {
      logEvent(`[session] Restored persistent tab identity ${state.sessionTag} across refresh.`);
    }

    if (!wasmResp.ok) throw new Error(`Failed loading alien_dllm.wasm (HTTP ${wasmResp.status})`);
    state.wasmBytes = new Uint8Array(await wasmResp.arrayBuffer());
    state.wasmModule = DllmWasmEngine.compileModule(state.wasmBytes);

    const imports = WebAssembly.Module.imports(state.wasmModule);
    $('badgeImports').textContent = `0 Host Imports (Verified: ${imports.length})`;
    $('badgeWasmBytes').textContent = `WASM: ${fmtBytes(state.wasmBytes.byteLength)} (v128 SIMD)`;

    let corpusLoadedMs = 0;
    try {
      if (shardResp && shardResp.ok && vocabResp && vocabResp.ok) {
        state.corpusBytes = new Uint8Array(await shardResp.arrayBuffer());
        const vocabJson = await vocabResp.json();
        state.vocab = new DllmVocab(vocabJson);
        corpusLoadedMs = performance.now() - tShard;
      }
    } catch {}

    if (!state.corpusBytes) {
      state.corpusBytes = buildFallbackShard(32768, 512);
      state.vocab = new DllmVocab({ vocab_size: 512, mask_id: 3, id_to_piece: {} });
    }

    const dv = new DataView(state.corpusBytes.buffer, state.corpusBytes.byteOffset, state.corpusBytes.byteLength);
    state.corpusTokens = Number(dv.getBigUint64(8, true));
    $('badgeCorpus').textContent =
      `Shard: ${(state.corpusTokens / 1000).toFixed(1)}K tok (${corpusLoadedMs.toFixed(1)} ms)`;

    state.previewEngine = await DllmWasmEngine.create(state.wasmModule);
    const paramCount = state.previewEngine.init(currentModelConfig());
    state.previewEngine.loadTokens(state.corpusBytes, 0);
    updateArchSummary(paramCount);

    state.booted = true;
    let detectedLiveCoord = null;
    const savedMode = (savedUi?.mode === 'connected' || savedUi?.mode === 'serverless')
      ? savedUi.mode
      : null;

    // Auto-detect live Edge Durable Object (`*.workers.dev`) or Local CLI (`127.0.0.1:8080`) unless user explicitly saved Mode 2 (`serverless`) or hosted on static GitHub Pages (`*.github.io`)!
    if (savedMode === 'serverless') {
      applyModeDom('serverless');
    } else if (savedMode === 'connected' || (location.protocol.startsWith('http') && !isGitHubPagesHost())) {
      if (!savedUi?.coordUrl && location.protocol.startsWith('http')) {
        $('inpCoordUrl').value = isGitHubPagesHost() ? DEFAULT_EDGE_COORD_URL : location.origin;
      }
      try {
        const st = await makeUiCoordClient(`${state.sessionTag}-boot`).fetchStatus();
        if (st && typeof st.round === 'number') {
          detectedLiveCoord = st;
          applyModeDom('connected');
          applyRemoteCoordStatus(st);
          ensureCoordObserver();
          const counts = computeSwarmCounts();
          logEvent(
            `[auto-live] Connected to live Coordinator on ${currentCoordUrl()} · room="${state.room}" · ` +
            `session=${state.sessionTag} · round=${st.round}/${st.max_rounds} · ` +
            `${counts.browsers} browser(s) / ${counts.totalActive} active workers (${st.coord_ram_mode || 'O(P)'})`,
          );
          if (st.round > 0) {
            await syncPreviewWeightsFromCoord({ logSuccess: true });
          }
        } else if (savedMode === 'connected') {
          applyModeDom('connected');
        }
      } catch {
        if (savedMode === 'connected') {
          applyModeDom('connected');
        }
      }
    }

    // Mode 2 (`serverless`) IndexedDB checkpoint & Q8_0 preview weight restoration across F5!
    if (state.mode === 'serverless' && !state.wasDuplicateTab) {
      const savedS = await loadServerlessCheckpointFromIdb(state.sessionTag);
      if (
        savedS &&
        savedS.round > 0 &&
        savedS.weightsQ8 &&
        savedS.weightsQ8.byteLength === state.previewEngine.q8WireBytes() &&
        isCompatibleModelArch(savedS.modelConfig, currentModelConfig())
      ) {
        state.serverlessSaved = savedS;
        state.currentRound = savedS.round;
        state.maxRounds = savedS.maxRounds || (Number($('selRounds').value) || 12);
        state.initialValLoss = savedS.initialValLoss ?? null;
        state.lossHistory = Array.isArray(savedS.lossHistory) ? [...savedS.lossHistory] : [];
        state.totalTokensTrained = Number(savedS.totalTokensTrained) || 0;
        state.wireBytesActual = Number(savedS.wireBytesActual) || 0;
        state.wireBytesF32Equiv = Number(savedS.wireBytesF32Equiv) || 0;
        state.chaosMarkers = Array.isArray(savedS.chaosMarkers) ? [...savedS.chaosMarkers] : [];
        state.previewEngine.setWeightsQ8(savedS.weightsQ8, false);
        const latestLoss = state.lossHistory.length > 0
          ? state.lossHistory[state.lossHistory.length - 1].valLoss
          : undefined;
        updateKpiDisplay(latestLoss, latestLoss ? Math.exp(Math.min(20, latestLoss)) : undefined, 0);
        logEvent(
          `[restore] Restored Mode 2 serverless checkpoint for ${state.sessionTag} at Round ` +
          `${state.currentRound}/${state.maxRounds} (${state.totalTokensTrained.toLocaleString()} tokens).`,
        );
      }
    }

    $('btnStartSwarm').disabled = false;
    $('btnRunDenoise').disabled = false;
    updateButtonsForMode();
    saveUiState();
    await runManualDenoise();
    drawLossChart();
    renderNodeGrid();

    const bootMs = (performance.now() - t0).toFixed(1);
    if (detectedLiveCoord) {
      const counts = computeSwarmCounts();
      const peerNotice = counts.totalActive > 0
        ? `Observing live swarm (${counts.browsers} Browser${counts.browsers === 1 ? '' : 's'} · ${counts.totalActive} Active Workers at Round ${state.currentRound}/${state.maxRounds}) — click "Join Global Swarm (${state.sessionTag})" to contribute compute!`
        : `Live Swarm Room "${state.room}" ready in ${bootMs} ms — open across Chrome, Safari, Firefox, or mobile and click "Join Global Swarm (${state.sessionTag})"!`;
      setStatus('ready', peerNotice);
    } else if (state.mode === 'serverless' && state.currentRound > 0) {
      setStatus(
        'ready',
        `Restored Serverless Swarm (${state.sessionTag}) at Round ${state.currentRound}/${state.maxRounds} in ${bootMs} ms (${state.totalTokensTrained.toLocaleString()} tokens).`,
      );
    } else {
      setStatus('ready', `Ready in ${bootMs} ms (${state.sessionTag}) — Zero-import alien_dllm.wasm (${fmtBytes(state.wasmBytes.byteLength)}) + ${state.corpusTokens.toLocaleString()} BPE tokens loaded.`);
    }
    logEvent(`[ready] Browser=${state.sessionTag} (${state.workerKind}) · compiled alien_dllm.wasm (0 imports, P=${paramCount.toLocaleString()} params, Q8=${fmtBytes(state.previewEngine.q8WireBytes())}) in ${bootMs} ms.`);

    // Seamless Zero-Click Auto-Resume if training was actively running when F5 Refresh occurred!
    if (!state.wasDuplicateTab && state.mode === 'connected' && state.wasRunning && detectedLiveCoord) {
      const maxR = detectedLiveCoord.max_rounds || Infinity;
      if (!detectedLiveCoord.done && detectedLiveCoord.round < maxR) {
        logEvent(`[auto-resume] Restored session ${state.sessionTag} & rejoined training at Round ${detectedLiveCoord.round}...`);
        startSwarm();
      } else {
        state.wasRunning = false;
        saveUiState();
      }
    } else if (!state.wasDuplicateTab && state.mode === 'serverless') {
      const targetRounds = Number($('selRounds').value) || state.serverlessSaved?.maxRounds || 12;
      const shouldResumeServerless =
        Boolean(state.wasRunning || state.serverlessSaved?.wasRunning) &&
        state.currentRound < targetRounds;
      if (shouldResumeServerless) {
        logEvent(`[auto-resume] Restored session ${state.sessionTag} & rejoined serverless training at Round ${state.currentRound}/${targetRounds}...`);
        startSwarm();
      } else if (state.wasRunning && state.currentRound >= targetRounds) {
        state.wasRunning = false;
        saveUiState();
      }
    }
  } catch (err) {
    setStatus('err', `Boot error: ${err?.message || err}`);
    logEvent(`[error] ${err?.stack || err}`);
  }
}

document.querySelectorAll('#modePills .seg-pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (state.running) return;
    setMode(btn.dataset.mode);
  });
});

document.querySelectorAll('#cliTabPills .seg-pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    const nextTab = btn.dataset.cliTab;
    if (!nextTab || nextTab === state.cliTab) return;
    state.cliTab = nextTab;
    renderCliGuideCard();
    saveUiState();
  });
});

$('btnCopyCliCmd').addEventListener('click', () => copyActiveCliCommand());

$('cliRoomPill').style.cursor = 'pointer';
$('cliRoomPill').title = 'Click to edit Swarm Room & Bearer Token';
$('cliRoomPill').addEventListener('click', async () => {
  if (!state.running && state.mode !== 'connected') {
    await setMode('connected');
  }
  if (!$('inpSwarmRoom').disabled) {
    $('inpSwarmRoom').focus();
    $('inpSwarmRoom').select();
  }
});

for (const id of ['selWorkers', 'selObjective', 'selOptim', 'chkQkNorm', 'chkSoftcap', 'chkWindow', 'selRounds', 'selInnerSteps']) {
  $(id).addEventListener('change', () => {
    updateArchSummary();
    updateButtonsForMode();
    renderCliGuideCard();
    saveUiState();
  });
}

$('inpCoordUrl').addEventListener('input', () => renderCliGuideCard());
$('inpCoordUrl').addEventListener('change', () => {
  state.resetUnsupportedOnCoord = false;
  updateButtonsForMode();
  renderCliGuideCard();
  saveUiState();
  if (!state.running && state.mode === 'connected') {
    pollCoordObserverOnce();
  }
});

$('inpCoordToken').addEventListener('input', () => renderCliGuideCard());
$('inpCoordToken').addEventListener('change', () => {
  renderCliGuideCard();
  saveUiState();
});

$('inpSwarmRoom').addEventListener('input', () => renderCliGuideCard());
$('inpSwarmRoom').addEventListener('change', async () => {
  const nextRoom = sanitizeRoomName($('inpSwarmRoom').value, 'global');
  $('inpSwarmRoom').value = nextRoom;
  if (nextRoom === state.room) return;
  state.room = nextRoom;
  state.lastResetEpoch = null;
  state.prevObservedCoordRound = null;
  state.lastPreviewWeightsRound = -1;
  syncRoomToUrlQuery(nextRoom);
  updateSessionBadge();
  updateArchSummary();
  saveUiState();
  if (!state.running && state.mode === 'connected') {
    resetLocalTelemetryForFreshRun();
    state.peerBrowserNodes = [];
    state.nativeNodes = [];
    renderNodeGrid();
    drawLossChart();
    const st = await pollCoordObserverOnce();
    if (st) {
      logEvent(`[room] Switched live observer to room "${nextRoom}" (round=${st.round}/${st.max_rounds}, active=${st.active_workers})`);
      if (st.round > 0) {
        const dl = await syncPreviewWeightsFromCoord({ logSuccess: true });
        if (dl) await runManualDenoise();
      } else if (state.previewEngine) {
        state.previewEngine.init(currentModelConfig());
        await runManualDenoise();
      }
    }
  }
});

$('inpDenoisePrompt').addEventListener('input', () => {
  saveUiState();
});

$('selPresetPrompt').addEventListener('change', (ev) => {
  $('inpDenoisePrompt').value = ev.target.value;
  saveUiState();
});

$('rngDenoiseStep').addEventListener('input', (ev) => {
  if (state.denoiseAnimTimer) {
    clearInterval(state.denoiseAnimTimer);
    state.denoiseAnimTimer = null;
  }
  renderDenoiseStep(Number(ev.target.value));
});

$('btnRunDenoise').addEventListener('click', () => runManualDenoise());

$('btnProbeCoord').addEventListener('click', async () => {
  const url = currentCoordUrl();
  const room = currentRoom();
  $('inpSwarmRoom').value = room;
  syncRoomToUrlQuery(room);
  state.resetUnsupportedOnCoord = false;
  updateSessionBadge();
  updateButtonsForMode();
  saveUiState();
  try {
    const st = await makeUiCoordClient(`${state.sessionTag}-probe`).fetchStatus();
    applyRemoteCoordStatus(st);
    ensureCoordObserver();
    if (st.round > 0 && !state.running) {
      const dl = await syncPreviewWeightsFromCoord({ logSuccess: true });
      if (dl) await runManualDenoise();
    }
    const counts = computeSwarmCounts();
    logEvent(`[probe ok] ${url}/v1/status (room="${room}") -> round=${st.round}/${st.max_rounds}, ${counts.browsers} browser(s), ${st.active_workers} active workers, ram=${st.coord_ram_mode || 'O(P)'}`);
    setStatus('ready', `Connected to Coordinator at ${url} · Room "${room}" (Round ${st.round}/${st.max_rounds})`);
  } catch (err) {
    logEvent(`[probe fail] ${url} (room="${room}"): ${err?.message || err}`);
    setStatus('err', `Coordinator probe failed: ${err?.message || err}`);
  }
});

$('btnResetGlobal').addEventListener('click', () => handleResetGlobalSwarm());

$('btnStartSwarm').addEventListener('click', () => startSwarm());

$('btnChaosKill').addEventListener('click', () => triggerChaosKill25Pct());

$('btnStopSwarm').addEventListener('click', async () => {
  const wasConnected = state.mode === 'connected';
  const activeWorkerIds = state.trainers.map((t) => t.id);
  state.wasRunning = false;
  state.running = false;
  saveUiState();
  terminateTrainingWorkers({ clearTrainers: wasConnected });
  $('btnStartSwarm').disabled = false;
  $('btnStopSwarm').disabled = true;
  $('btnChaosKill').disabled = true;
  $('inpSwarmRoom').disabled = false;
  updateButtonsForMode();
  renderNodeGrid();
  if (wasConnected) {
    try {
      const leaveRes = await makeUiCoordClient(`${state.sessionTag}-leave`).leaveSwarm(
        { session: state.sessionTag, workerIds: activeWorkerIds },
        { keepalive: true },
      );
      await pollCoordObserverOnce();
      if (state.currentRound > 0) {
        await syncPreviewWeightsFromCoord({ logSuccess: false });
      }
      logEvent(
        `[leave] Released ${leaveRes?.removed_count ?? activeWorkerIds.length} lease(s) for ${state.sessionTag} via POST /v1/leave ` +
        `(active_workers=${leaveRes?.active_workers ?? 0}); peer browsers continue without stall.`,
      );
    } catch {
      await pollCoordObserverOnce();
      logEvent(`[leave] Terminated ${state.sessionTag} WebWorkers cleanly; peer browsers continue training without interruption.`);
    }
    ensureCoordObserver();
    setStatus('ready', `Browser ${state.sessionTag} left training cleanly — still observing live global swarm in room "${state.room}".`);
  } else {
    if (state.serverlessSaved) {
      state.serverlessSaved.wasRunning = false;
      await saveServerlessCheckpointToIdb(state.serverlessSaved);
    }
    updateButtonsForMode();
    setStatus('ready', `In-browser serverless swarm paused at Round ${state.currentRound}/${state.maxRounds}.`);
    logEvent(`[stop] Paused Mode 2 serverless WebWorkers at Round ${state.currentRound}/${state.maxRounds} (checkpoint saved in IndexedDB).`);
  }
});

const handlePageUnload = () => {
  if (state.pageUnloading) return;
  state.pageUnloading = true;
  if (typeof state.releaseClaimChannel === 'function') {
    state.releaseClaimChannel();
    state.releaseClaimChannel = null;
  }
  if (!state.wasRunning && state.mode === 'connected' && state.trainers.length > 0) {
    try {
      makeUiCoordClient(`${state.sessionTag}-leave`).leaveSwarm(
        { session: state.sessionTag, workerIds: state.trainers.map((t) => t.id) },
        { keepalive: true },
      ).catch(() => {});
    } catch {}
  }
  stopCoordObserver();
  terminateTrainingWorkers({ clearTrainers: true });
};

window.addEventListener('pagehide', handlePageUnload);
window.addEventListener('beforeunload', handlePageUnload);

window.addEventListener('resize', () => drawLossChart());
renderCliGuideCard();
boot();
