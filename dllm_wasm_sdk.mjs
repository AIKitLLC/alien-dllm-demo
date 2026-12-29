// web/dllm_wasm_sdk.mjs -- Zero-Dependency Browser & Node.js ES Module SDK for web/alien_dllm.wasm
//
// Wraps the 100% Pure-Alien zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD) C-ABI,
// RAII linear-memory buffers, Castagnoli CRC32C binary wire framing (`DLSY`, `DLSR`, `DLPG`),
// HTTP/HTTPS DiLoCo Coordinator `fetch()` sync (`Q8_0` 3.5556x bidirectional compression), and
// lossless Byte-Level BPE prompt encoding/decoding against `web/vocab.json`.

const enc = new TextEncoder();
const dec = new TextDecoder();

export const DLLM_WASM_ABI_VERSION = 2;
export const OBJECTIVE_CODES = Object.freeze({ mdlm: 0, bd3: 1, 'bd3-lm': 1, causal: 2 });
export const OPTIM_CODES = Object.freeze({ adamw: 0, 'adamw-cwd': 1, normuon: 2 });
export const SCHED_CODES = Object.freeze({ cosine: 0, 'wsd-1sqrt': 1 });

// ---- Multi-Browser / Multi-Device Session Identity & Room Sanitization ----

export const TAB_SESSION_STORAGE_KEY = 'dllm_tab_session_v1';
export const TAB_CLAIM_CHANNEL_NAME = 'dllm_tab_claim_v1';
export const TAB_UI_STATE_STORAGE_KEY = 'dllm_tab_ui_state_v1';
export const SERVERLESS_IDB_NAME = 'dllm_serverless_state_v1';

export function sanitizeRoomName(raw, fallback = 'global') {
  const cleaned = String(raw ?? '').trim().replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 32);
  return cleaned.length > 0 ? cleaned : fallback;
}

export function detectBrowserFamily(
  uaString = (typeof navigator !== 'undefined' ? navigator.userAgent : ''),
  maxTouchPoints = (typeof navigator !== 'undefined' ? (navigator.maxTouchPoints || 0) : 0),
) {
  const ua = String(uaString || '');
  if (!ua) return 'web';
  if (/iPhone|iPad|iPod/i.test(ua) || (/Macintosh/i.test(ua) && maxTouchPoints > 1)) {
    return 'ios';
  }
  if (/Android/i.test(ua)) return 'android';
  if (/Edg\/|Edge\//i.test(ua)) return 'edge';
  if (/Firefox\/|FxiOS\//i.test(ua)) return 'firefox';
  if (/Chrome\/|Chromium\/|CriOS\//i.test(ua)) return 'chrome';
  if (/Safari\//i.test(ua)) return 'safari';
  return 'web';
}

export function createBrowserSessionIdentity() {
  const browserFamily = detectBrowserFamily();
  let hexSuffix = '';
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const bytes = new Uint8Array(2);
    crypto.getRandomValues(bytes);
    hexSuffix = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  } else {
    hexSuffix = Math.floor(Math.random() * 0x10000).toString(16).padStart(4, '0');
  }
  const sessionTag = `${browserFamily}-${hexSuffix}`;
  return {
    browserFamily,
    hexSuffix,
    sessionTag,
    workerKind: `wasm-${browserFamily}`,
  };
}

export function parseBrowserSessionTag(rawTag) {
  const cleaned = String(rawTag ?? '').trim().toLowerCase();
  const m = /^([a-z0-9_]+)-([0-9a-f]{4,8})$/.exec(cleaned);
  if (!m) return null;
  const browserFamily = m[1];
  const hexSuffix = m[2];
  return {
    browserFamily,
    hexSuffix,
    sessionTag: `${browserFamily}-${hexSuffix}`,
    workerKind: `wasm-${browserFamily}`,
  };
}

function makeEphemeralTabInstanceId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const bytes = new Uint8Array(8);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

// Restores per-tab `sessionTag` across F5 reloads from `sessionStorage` while running a fast
// `60ms` `BroadcastChannel('dllm_tab_claim_v1')` collision check so "Duplicate Tab" gets a
// fresh `sessionTag` instead of colliding with the still-open original tab.
export async function resolveTabSessionIdentity({
  storageKey = TAB_SESSION_STORAGE_KEY,
  channelName = TAB_CLAIM_CHANNEL_NAME,
  timeoutMs = 60,
} = {}) {
  const tabInstanceId = makeEphemeralTabInstanceId();
  let savedIdentity = null;
  try {
    if (typeof sessionStorage !== 'undefined') {
      savedIdentity = parseBrowserSessionTag(sessionStorage.getItem(storageKey));
    }
  } catch {}

  let channel = null;
  try {
    if (typeof BroadcastChannel === 'function') {
      channel = new BroadcastChannel(channelName);
    }
  } catch {
    channel = null;
  }

  let activeIdentity = savedIdentity || createBrowserSessionIdentity();
  let wasRestoredSession = false;
  let wasDuplicateTab = false;
  let finalized = false;

  if (savedIdentity && channel) {
    const conflict = await new Promise((resolve) => {
      let settled = false;
      const finish = (hasConflict) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        channel.removeEventListener('message', onProbeMsg);
        resolve(hasConflict);
      };
      const onProbeMsg = (ev) => {
        const msg = ev?.data;
        if (!msg || typeof msg !== 'object') return;
        if (msg.type === 'claim_conflict' && msg.sessionTag === savedIdentity.sessionTag) {
          if (!msg.claimantId || msg.claimantId === tabInstanceId) {
            finish(true);
          }
        } else if (
          msg.type === 'claim_probe' &&
          msg.sessionTag === savedIdentity.sessionTag &&
          msg.claimantId &&
          msg.claimantId !== tabInstanceId &&
          String(msg.claimantId) < String(tabInstanceId)
        ) {
          // Simultaneous boot tie-breaker: lexicographically larger tabInstanceId yields.
          finish(true);
        }
      };
      channel.addEventListener('message', onProbeMsg);
      const timer = setTimeout(() => finish(false), Math.max(10, timeoutMs));
      try {
        channel.postMessage({
          type: 'claim_probe',
          sessionTag: savedIdentity.sessionTag,
          claimantId: tabInstanceId,
        });
      } catch {
        finish(false);
      }
    });

    if (conflict) {
      let fresh = createBrowserSessionIdentity();
      for (let tries = 0; tries < 5 && fresh.sessionTag === savedIdentity.sessionTag; tries++) {
        fresh = createBrowserSessionIdentity();
      }
      activeIdentity = fresh;
      wasDuplicateTab = true;
    } else {
      activeIdentity = savedIdentity;
      wasRestoredSession = true;
    }
  } else if (savedIdentity) {
    activeIdentity = savedIdentity;
    wasRestoredSession = true;
  }

  finalized = true;
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(storageKey, activeIdentity.sessionTag);
    }
  } catch {}

  const onClaimQuery = (ev) => {
    if (!finalized || !channel) return;
    const msg = ev?.data;
    if (!msg || typeof msg !== 'object') return;
    if (
      msg.type === 'claim_probe' &&
      msg.sessionTag === activeIdentity.sessionTag &&
      msg.claimantId !== tabInstanceId
    ) {
      try {
        channel.postMessage({
          type: 'claim_conflict',
          sessionTag: activeIdentity.sessionTag,
          claimantId: msg.claimantId,
        });
      } catch {}
    }
  };

  if (channel) {
    channel.addEventListener('message', onClaimQuery);
  }

  const releaseClaimChannel = () => {
    finalized = false;
    if (channel) {
      try {
        channel.removeEventListener('message', onClaimQuery);
        channel.close();
      } catch {}
      channel = null;
    }
  };

  return {
    ...activeIdentity,
    wasRestoredSession,
    wasDuplicateTab,
    releaseClaimChannel,
  };
}

export const PRESET_WASM_SWARM = Object.freeze({
  objective: 'mdlm',
  vocab: 512,
  dim: 64,
  layers: 2,
  heads: 4,
  kvHeads: 2,
  ffn: 128,
  seqLen: 32,
  maskId: 3,
  blockSize: 8,
  tiedHead: true,
  epsT: 1e-3,
  ropeTheta: 10000.0,
  normEps: 1e-5,
  qkNorm: true,
  logitSoftcap: 30.0,
  windowSize: 16,
  globalEvery: 2,
  ropeLocalTheta: 10000.0,
  optim: 'normuon',
  sched: 'wsd-1sqrt',
  peakLr: 2.5e-3,
  minLr: 2.5e-4,
  warmupSteps: 4,
  maxSteps: 200,
  phase1Frac: 0.70,
  weightDecay: 0.01,
  gradClip: 1.0,
  seed: 42,
});

// ---- Castagnoli CRC32C (Polynomial 0x1EDC6F41 / Reversed 0x82F63B78) ----

const CRC32C_TABLE = (() => {
  const tab = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0x82f63b78 ^ (c >>> 1)) : (c >>> 1);
    }
    tab[i] = c >>> 0;
  }
  return tab;
})();

export function crc32c(bytes, offset = 0, length = bytes.length - offset) {
  let crc = 0xffffffff;
  const end = offset + length;
  for (let i = offset; i < end; i++) {
    crc = CRC32C_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// ---- Binary DiLoCo Wire Protocol Codec (`DLSY` Request / `DLSR` Reply / `DLPG` Push) ----

export function encodeDlsyRequest({ workerId, workerRound = -1, preferredRank = 0, pullQ8 = true }) {
  const idBytes = enc.encode(String(workerId));
  if (idBytes.length === 0 || idBytes.length > 128) {
    throw new Error(`Invalid workerId byte length: ${idBytes.length}`);
  }
  const total = 32 + idBytes.length;
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  out[0] = 0x44; out[1] = 0x4c; out[2] = 0x53; out[3] = 0x59; // "DLSY"
  dv.setUint32(4, pullQ8 ? 2 : 1, true);
  dv.setBigInt64(8, BigInt(workerRound), true);
  dv.setBigInt64(16, BigInt(preferredRank), true);
  dv.setUint32(24, idBytes.length, true);
  out.set(idBytes, 28);
  const crc = crc32c(out, 0, total - 4);
  dv.setUint32(total - 4, crc, true);
  return out;
}

export function decodeDlsrReply(rawBytes) {
  const u8 = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (u8.byteLength < 60) {
    throw new Error(`Truncated DLSR reply (${u8.byteLength} < 60 bytes)`);
  }
  if (u8[0] !== 0x44 || u8[1] !== 0x4c || u8[2] !== 0x53 || u8[3] !== 0x52) {
    throw new Error('Invalid DLSR magic');
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const bodyLen = u8.byteLength - 4;
  const expCrc = dv.getUint32(bodyLen, true);
  const gotCrc = crc32c(u8, 0, bodyLen);
  if (expCrc !== gotCrc) {
    throw new Error(`DLSR CRC32C mismatch (expected 0x${expCrc.toString(16)}, got 0x${gotCrc.toString(16)})`);
  }
  const flags = dv.getUint32(4, true);
  const hasWeights = (flags & 1) !== 0;
  const done = (flags & 2) !== 0;
  const isQ8 = (flags & 4) !== 0;
  const globalRound = Number(dv.getBigInt64(8, true));
  const assignedRank = Number(dv.getBigInt64(16, true));
  const worldSize = Number(dv.getBigInt64(24, true));
  const shardStart = Number(dv.getBigInt64(32, true));
  const shardEnd = Number(dv.getBigInt64(40, true));
  const numParams = Number(dv.getBigInt64(48, true));
  const payload = hasWeights ? u8.subarray(56, bodyLen) : new Uint8Array(0);
  if (hasWeights) {
    const expectedPayload = isQ8 ? Math.ceil(numParams / 32) * 36 : numParams * 4;
    if (payload.byteLength !== expectedPayload) {
      throw new Error(`DLSR weight payload mismatch: got ${payload.byteLength} B, expected ${expectedPayload} B (isQ8=${isQ8})`);
    }
  } else if (bodyLen !== 56) {
    throw new Error(`Unexpected trailing bytes on header-only DLSR (${bodyLen - 56})`);
  }
  return {
    hasWeights,
    done,
    isQ8,
    globalRound,
    assignedRank,
    worldSize,
    shardStart,
    shardEnd,
    numParams,
    payloadBytes: payload.byteLength,
    payload,
  };
}

// ---- Byte-Level BPE Prompt Encoder / Decoder for `web/vocab.json` ----

const BYTE_TO_UNI = (() => {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Array(256);
  const u2b = new Map();
  for (let i = 0; i < 256; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u[bs[i]] = ch;
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
})();

export class DllmVocab {
  constructor(vocabJson) {
    this.vocabSize = vocabJson.vocab_size || 512;
    this.padId = vocabJson.pad_id ?? 0;
    this.bosId = vocabJson.bos_id ?? 1;
    this.eosId = vocabJson.eos_id ?? 2;
    this.maskId = vocabJson.mask_id ?? 3;
    this.idToPiece = vocabJson.id_to_piece || {};
    this.bpeSymbols = Array.isArray(vocabJson.bpe_symbols) ? vocabJson.bpe_symbols : null;
    this.symToId = new Map();
    if (this.bpeSymbols) {
      for (let i = 0; i < this.bpeSymbols.length; i++) {
        if (this.bpeSymbols[i]) this.symToId.set(this.bpeSymbols[i], i);
      }
    }
    this.mergeRanks = new Map();
    if (Array.isArray(vocabJson.bpe_merges)) {
      vocabJson.bpe_merges.forEach((pair, idx) => {
        if (Array.isArray(pair) && pair.length === 2) {
          this.mergeRanks.set(`${pair[0]} ${pair[1]}`, idx);
        }
      });
    }
    this._wordCache = new Map();
  }

  _bpeWord(syms) {
    const key = syms.join('\u0001');
    const hit = this._wordCache.get(key);
    if (hit) return hit;
    let word = [...syms];
    while (word.length >= 2) {
      let bestPair = null;
      let bestRank = 1e9;
      for (let i = 0; i < word.length - 1; i++) {
        const k = `${word[i]} ${word[i + 1]}`;
        const r = this.mergeRanks.get(k);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;
      const [a, b] = bestPair;
      const ab = a + b;
      const nxt = [];
      for (let i = 0; i < word.length;) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          nxt.push(ab);
          i += 2;
        } else {
          nxt.push(word[i]);
          i += 1;
        }
      }
      word = nxt;
    }
    const ids = [];
    for (const s of word) {
      const id = this.symToId.get(s);
      if (id !== undefined && id < this.vocabSize && id !== this.maskId) {
        ids.push(id);
      }
    }
    this._wordCache.set(key, ids);
    return ids;
  }

  encode(text) {
    if (!text) return [];
    if (!this.bpeSymbols || this.symToId.size === 0) {
      const bytes = enc.encode(text);
      return Array.from(bytes, (b) => 4 + (b % Math.max(1, this.vocabSize - 4)));
    }
    const pat = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
    const pieces = text.match(pat) || [text];
    const ids = [];
    for (const piece of pieces) {
      const raw = enc.encode(piece);
      const syms = Array.from(raw, (b) => BYTE_TO_UNI.b2u[b]);
      ids.push(...this._bpeWord(syms));
    }
    return ids;
  }

  pieceFor(id) {
    if (id === this.maskId) return '[MASK]';
    const p = this.idToPiece[String(id)];
    return p !== undefined ? p : `<${id}>`;
  }

  decodeTokens(ids) {
    const out = [];
    const byteBuf = [];
    const flushBytes = () => {
      if (byteBuf.length > 0) {
        out.push(dec.decode(new Uint8Array(byteBuf)));
        byteBuf.length = 0;
      }
    };
    for (const id of ids) {
      if (id === this.maskId) {
        flushBytes();
        out.push('[MASK]');
      } else if (id === this.padId || id === this.bosId || id === this.eosId) {
        flushBytes();
        out.push(id === this.eosId ? '\n' : '');
      } else if (this.bpeSymbols && id >= 0 && id < this.bpeSymbols.length && this.bpeSymbols[id]) {
        const sym = this.bpeSymbols[id];
        for (let i = 0; i < sym.length; i++) {
          const b = BYTE_TO_UNI.u2b.get(sym[i]);
          if (b !== undefined) byteBuf.push(b);
        }
      } else {
        flushBytes();
        out.push(this.pieceFor(id));
      }
    }
    flushBytes();
    return out.join('');
  }
}

// ---- Zero-Import WASM Engine Wrapper (`DllmWasmEngine`) ----

export class DllmWasmEngine {
  static compileModule(wasmBytes) {
    const u8 = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
    if (!WebAssembly.validate(u8)) {
      throw new Error('WebAssembly.validate failed on alien_dllm.wasm');
    }
    const mod = new WebAssembly.Module(u8);
    const imports = WebAssembly.Module.imports(mod);
    if (imports.length !== 0) {
      throw new Error(`Expected strictly 0 WebAssembly host imports, found ${imports.length}`);
    }
    return mod;
  }

  static async create(wasmBytesOrModule) {
    const mod = wasmBytesOrModule instanceof WebAssembly.Module
      ? wasmBytesOrModule
      : DllmWasmEngine.compileModule(wasmBytesOrModule);
    const inst = new WebAssembly.Instance(mod, {});
    return new DllmWasmEngine(mod, inst);
  }

  constructor(module, instance) {
    this.module = module;
    this.instance = instance;
    this.exports = instance.exports;
    this.liveAllocs = 0;
    const ver = this.exports.dllm_wasm_abi_version();
    if (ver !== DLLM_WASM_ABI_VERSION) {
      throw new Error(`ABI version mismatch: expected ${DLLM_WASM_ABI_VERSION}, got ${ver}`);
    }
  }

  alloc(nbytes) {
    const sz = Math.max(1, nbytes | 0);
    const ptr = this.exports.dllm_wasm_alloc(sz);
    if (!ptr || ptr <= 0) {
      throw new Error(`dllm_wasm_alloc(${sz}) returned null/0`);
    }
    this.liveAllocs += 1;
    return { ptr, sz };
  }

  free(handle) {
    if (!handle || !handle.ptr) return;
    this.exports.dllm_wasm_free(handle.ptr, handle.sz);
    handle.ptr = 0;
    this.liveAllocs -= 1;
  }

  withBytes(u8, fn) {
    const bytes = u8 instanceof Uint8Array ? u8 : new Uint8Array(u8);
    const h = this.alloc(Math.max(1, bytes.byteLength));
    try {
      if (bytes.byteLength > 0) {
        new Uint8Array(this.exports.memory.buffer, h.ptr, bytes.byteLength).set(bytes);
      }
      return fn(h.ptr, bytes.byteLength);
    } finally {
      this.free(h);
    }
  }

  withF64s(vals, fn) {
    const f64 = vals instanceof Float64Array ? vals : Float64Array.from(vals);
    const u8 = new Uint8Array(f64.buffer, f64.byteOffset, f64.byteLength);
    return this.withBytes(u8, fn);
  }

  withI32s(vals, fn) {
    const arr = vals instanceof Int32Array ? vals : Int32Array.from(vals);
    const u8 = new Uint8Array(Math.max(4, arr.byteLength));
    if (arr.byteLength > 0) {
      const dv = new DataView(u8.buffer);
      for (let i = 0; i < arr.length; i++) dv.setInt32(i * 4, arr[i], true);
    }
    return this.withBytes(u8, (ptr) => fn(ptr, arr.length));
  }

  readVariableBytes(callFn, initialCap = 1024) {
    let cap = Math.max(16, initialCap | 0);
    for (let attempt = 0; attempt < 4; attempt++) {
      const h = this.alloc(cap);
      try {
        const rc = callFn(h.ptr, cap);
        if (rc === -6) {
          const need = this.exports.dllm_wasm_last_needed();
          if (need <= cap) {
            throw new Error(`Invalid -6 resize contract: needed=${need} <= cap=${cap}`);
          }
          cap = need;
          continue;
        }
        if (rc < 0) {
          throw new Error(`WASM call failed with rc=${rc} (${this.lastError()})`);
        }
        return new Uint8Array(this.exports.memory.buffer, h.ptr, rc).slice();
      } finally {
        this.free(h);
      }
    }
    throw new Error('Exceeded -6 buffer resize retries');
  }

  lastError() {
    try {
      if (typeof this.exports.alien_last_error !== 'function') return '';
      const p = this.exports.alien_last_error();
      if (!p) return '';
      const mem = new Uint8Array(this.exports.memory.buffer);
      const maxLen = Math.min(256, mem.byteLength - p);
      if (maxLen <= 0) return '';
      const sub = mem.subarray(p, p + maxLen);
      const z = sub.indexOf(0);
      return dec.decode(z >= 0 ? sub.subarray(0, z) : sub);
    } catch {
      return '';
    }
  }

  resetState() {
    const rc = this.exports.dllm_wasm_reset_state();
    if (rc < 0) throw new Error(`dllm_wasm_reset_state failed: ${rc}`);
    if (typeof this.exports.alien_lib_thread_trim === 'function') {
      this.exports.alien_lib_thread_trim();
    }
    return rc;
  }

  paramCount() {
    return this.exports.dllm_wasm_param_count();
  }

  q8WireBytes() {
    return this.exports.dllm_wasm_q8_wire_bytes();
  }

  init(opts = {}) {
    const c = { ...PRESET_WASM_SWARM, ...opts };
    const objCode = typeof c.objective === 'number'
      ? c.objective
      : (OBJECTIVE_CODES[String(c.objective).toLowerCase()] ?? -1);
    const optimCode = typeof c.optim === 'number'
      ? c.optim
      : (OPTIM_CODES[String(c.optim).toLowerCase()] ?? -1);
    const schedCode = typeof c.sched === 'number'
      ? c.sched
      : (SCHED_CODES[String(c.sched).toLowerCase()] ?? -1);

    const slots = new Float64Array([
      objCode,
      c.vocab,
      c.dim,
      c.layers,
      c.heads,
      c.kvHeads,
      c.ffn,
      c.seqLen,
      c.maskId,
      c.blockSize,
      c.tiedHead ? 1 : 0,
      c.epsT,
      c.ropeTheta,
      c.normEps,
      c.qkNorm ? 1 : 0,
      c.logitSoftcap,
      c.windowSize,
      c.globalEvery,
      c.ropeLocalTheta,
      optimCode,
      schedCode,
      c.peakLr,
      c.minLr,
      c.warmupSteps,
      c.maxSteps,
      c.phase1Frac,
      c.weightDecay,
      c.gradClip,
      c.seed,
    ]);
    const rc = this.withF64s(slots, (ptr, nb) => this.exports.dllm_wasm_init(ptr, nb));
    if (rc < 0) {
      throw new Error(`dllm_wasm_init failed (rc=${rc}): ${this.lastError()}`);
    }
    return rc;
  }

  loadTokens(shardBytes, formatMode = 0) {
    const rc = this.withBytes(shardBytes, (ptr, nb) =>
      this.exports.dllm_wasm_load_tokens(ptr, nb, formatMode));
    if (rc < 0) {
      throw new Error(`dllm_wasm_load_tokens failed (rc=${rc}): ${this.lastError()}`);
    }
    return rc;
  }

  setWeightsF32(f32BytesOrArray, resetOpt = false) {
    const u8 = f32BytesOrArray instanceof Float32Array
      ? new Uint8Array(f32BytesOrArray.buffer, f32BytesOrArray.byteOffset, f32BytesOrArray.byteLength)
      : f32BytesOrArray;
    const rc = this.withBytes(u8, (ptr, nb) =>
      this.exports.dllm_wasm_set_weights_f32(ptr, nb, resetOpt ? 1 : 0));
    if (rc < 0) {
      throw new Error(`dllm_wasm_set_weights_f32 failed (rc=${rc})`);
    }
    return rc;
  }

  setWeightsQ8(q8Bytes, resetOpt = false) {
    const rc = this.withBytes(q8Bytes, (ptr, nb) =>
      this.exports.dllm_wasm_set_weights_q8(ptr, nb, resetOpt ? 1 : 0));
    if (rc < 0) {
      throw new Error(`dllm_wasm_set_weights_q8 failed (rc=${rc})`);
    }
    return rc;
  }

  getWeightsF32() {
    const n = this.paramCount();
    const bytes = this.readVariableBytes(
      (ptr, cap) => this.exports.dllm_wasm_get_weights_f32(ptr, cap),
      Math.max(64, n * 4),
    );
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  getWeightsQ8() {
    return this.readVariableBytes(
      (ptr, cap) => this.exports.dllm_wasm_get_weights_q8(ptr, cap),
      Math.max(64, this.q8WireBytes()),
    );
  }

  trainRound({
    round = 0,
    rank = 0,
    world = 1,
    shardStart = 0,
    shardEnd = 0,
    innerSteps = 4,
    batchSize = 2,
  } = {}) {
    const statsBuf = this.alloc(48);
    try {
      const t0 = performance.now();
      const rc = this.exports.dllm_wasm_train_round(
        round, rank, world, shardStart, shardEnd, innerSteps, batchSize, statsBuf.ptr, 48,
      );
      const elapsedMs = performance.now() - t0;
      if (rc < 0) {
        throw new Error(`dllm_wasm_train_round failed (rc=${rc}): ${this.lastError()}`);
      }
      const dv = new DataView(this.exports.memory.buffer, statsBuf.ptr, 48);
      const meanLoss = dv.getFloat64(0, true);
      const gradNorm = dv.getFloat64(8, true);
      const tokensProcessed = dv.getFloat64(16, true);
      const lr = dv.getFloat64(24, true);
      const finalStepLoss = dv.getFloat64(32, true);
      const firstStepLoss = dv.getFloat64(40, true);
      const tokensPerSec = elapsedMs > 0 ? (tokensProcessed * 1000.0) / elapsedMs : 0;
      return {
        meanLoss,
        gradNorm,
        tokensProcessed,
        lr,
        firstStepLoss,
        finalStepLoss,
        elapsedMs,
        tokensPerSec,
      };
    } finally {
      this.free(statsBuf);
    }
  }

  packPseudoGradQ8({ round = 0, tokensProcessed = 1, meanLoss = 0.0, workerId = 'wasm-0', frameDlpg = true } = {}) {
    const widBytes = enc.encode(String(workerId));
    const initCap = this.q8WireBytes() + (frameDlpg ? 64 + widBytes.length : 0);
    return this.withBytes(widBytes, (wPtr, wLen) =>
      this.readVariableBytes(
        (outPtr, outCap) => this.exports.dllm_wasm_pack_pseudo_grad_q8(
          round, tokensProcessed, meanLoss, wPtr, wLen, frameDlpg ? 1 : 0, outPtr, outCap,
        ),
        initCap,
      ));
  }

  packPseudoGradF32({ round = 0, tokensProcessed = 1, meanLoss = 0.0, workerId = 'wasm-0', frameDlpg = true } = {}) {
    const widBytes = enc.encode(String(workerId));
    const initCap = this.paramCount() * 4 + (frameDlpg ? 64 + widBytes.length : 0);
    return this.withBytes(widBytes, (wPtr, wLen) =>
      this.readVariableBytes(
        (outPtr, outCap) => this.exports.dllm_wasm_pack_pseudo_grad_f32(
          round, tokensProcessed, meanLoss, wPtr, wLen, frameDlpg ? 1 : 0, outPtr, outCap,
        ),
        initCap,
      ));
  }

  evalLoss({ batchSize = 4, numBatches = 4, seed = 123 } = {}) {
    const out = this.alloc(16);
    try {
      const rc = this.exports.dllm_wasm_eval_loss(batchSize, numBatches, seed, out.ptr, 16);
      if (rc < 0) {
        throw new Error(`dllm_wasm_eval_loss failed (rc=${rc}): ${this.lastError()}`);
      }
      const dv = new DataView(this.exports.memory.buffer, out.ptr, 16);
      return {
        loss: dv.getFloat64(0, true),
        perplexity: dv.getFloat64(8, true),
      };
    } finally {
      this.free(out);
    }
  }

  sampleDenoise({ promptIds = [], genLen = 24, denoiseSteps = 12, temp = 0.4, seed = 77 } = {}) {
    const totLen = promptIds.length + genLen;
    const estCap = 8 + (denoiseSteps + 4) * totLen * 4;
    const raw = this.withI32s(promptIds, (pPtr, pLen) =>
      this.readVariableBytes(
        (outPtr, outCap) => this.exports.dllm_wasm_sample_denoise(
          pPtr, pLen, genLen, denoiseSteps, temp, seed, outPtr, outCap,
        ),
        estCap,
      ));
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const numSnaps = dv.getInt32(0, true);
    const seqLen = dv.getInt32(4, true);
    const snapshots = [];
    for (let s = 0; s < numSnaps; s++) {
      const row = new Array(seqLen);
      const base = 8 + s * seqLen * 4;
      for (let i = 0; i < seqLen; i++) {
        row[i] = dv.getInt32(base + i * 4, true);
      }
      snapshots.push(row);
    }
    return {
      numSnaps,
      seqLen,
      finalTokens: snapshots.length > 0 ? snapshots[snapshots.length - 1] : [],
      snapshots,
    };
  }

  coordAccumReset() {
    const rc = this.exports.dllm_wasm_coord_accum_reset();
    if (rc < 0) throw new Error(`coordAccumReset failed (${rc})`);
  }

  coordAccumQ8(q8Bytes, weight) {
    const rc = this.withBytes(q8Bytes, (ptr, nb) =>
      this.exports.dllm_wasm_coord_accum_q8(ptr, nb, weight));
    if (rc < 0) throw new Error(`coordAccumQ8 failed (${rc})`);
  }

  coordOuterStep(outerLr = 0.75, outerMu = 0.85) {
    return this.readVariableBytes(
      (ptr, cap) => this.exports.dllm_wasm_coord_outer_step(outerLr, outerMu, ptr, cap),
      Math.max(64, this.q8WireBytes()),
    );
  }

  modelInfo() {
    const raw = this.readVariableBytes(
      (ptr, cap) => this.exports.dllm_wasm_model_info(ptr, cap),
      512,
    );
    return JSON.parse(dec.decode(raw));
  }
}

// ---- HTTP/HTTPS DiLoCo Coordinator Client (`fetch()` with `Q8_0` Pull & `Q8_0+EF21` Push) ----

export class DllmMeshHttpClient {
  constructor({
    baseUrl,
    token = 'alien-dllm-dev-token',
    workerId = 'wasm-0',
    preferredRank = 0,
    pullQ8 = true,
    closeConnection = false,
    workerKind = 'wasm',
    browserSession = '',
    room = '',
    expectedSessionWorkers = 0,
  }) {
    this.baseUrl = String(baseUrl).replace(/\/+$/, '');
    this.token = token;
    this.workerId = workerId;
    this.preferredRank = preferredRank;
    this.pullQ8 = pullQ8;
    this.closeConnection = closeConnection;
    this.workerKind = String(workerKind || 'wasm').slice(0, 24);
    this.browserSession = String(browserSession || '').trim().slice(0, 48);
    this.room = room ? sanitizeRoomName(room, '') : '';
    this.expectedSessionWorkers = Math.max(0, Number.parseInt(String(expectedSessionWorkers || 0), 10) || 0);
  }

  _allowExtendedCorsHeaders() {
    if (typeof location === 'undefined') return true;
    try {
      const target = new URL(this.baseUrl, location.href);
      if (target.origin === location.origin) return true;
      const h = target.hostname;
      if (h === '127.0.0.1' || h === 'localhost' || h === '[::1]') return false;
      return true;
    } catch {
      return true;
    }
  }

  _url(subpath) {
    if (this.room && this.room !== 'global') {
      const sep = subpath.includes('?') ? '&' : '?';
      return `${this.baseUrl}${subpath}${sep}room=${encodeURIComponent(this.room)}`;
    }
    return `${this.baseUrl}${subpath}`;
  }

  _headers(contentType = 'application/octet-stream', kindOverride = '') {
    const h = {
      Authorization: `Bearer ${this.token}`,
      'X-Worker-Kind': String(kindOverride || this.workerKind || 'wasm').slice(0, 24),
    };
    if (contentType) h['Content-Type'] = contentType;
    if (this._allowExtendedCorsHeaders()) {
      if (this.browserSession) h['X-Browser-Session'] = this.browserSession;
      if (this.room) h['X-Swarm-Room'] = this.room;
      if (this.expectedSessionWorkers > 0) {
        h['X-Expected-Session-Workers'] = String(this.expectedSessionWorkers);
      }
    }
    if (this.closeConnection) h.Connection = 'close';
    return h;
  }

  async syncPull(workerRound = -1, signal = undefined) {
    const reqWire = encodeDlsyRequest({
      workerId: this.workerId,
      workerRound,
      preferredRank: this.preferredRank,
      pullQ8: this.pullQ8,
    });
    const path = this.pullQ8 ? '/v1/sync-q8' : '/v1/sync';
    const res = await fetch(this._url(path), {
      method: 'POST',
      headers: this._headers('application/octet-stream'),
      body: reqWire,
      signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      throw new Error(`syncPull HTTP ${res.status}: ${txt}`);
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    return decodeDlsrReply(buf);
  }

  async awaitNextRound(afterRound, { pollMs = 30, timeoutMs = 60000, signal = undefined } = {}) {
    const deadline = Date.now() + timeoutMs;
    while (true) {
      if (signal?.aborted) throw new Error('Aborted');
      const sp = await this.syncPull(afterRound, signal);
      if (afterRound >= 0 && sp.globalRound < afterRound) {
        // Coordinator global_round reset back to 0: re-anchor workerRound = -1 to pull fresh weights!
        const fresh = await this.syncPull(-1, signal);
        fresh.wasReset = true;
        return fresh;
      }
      if (sp.done || sp.globalRound > afterRound) {
        return sp;
      }
      if (Date.now() >= deadline) {
        throw new Error(`awaitNextRound timed out waiting past round ${afterRound}`);
      }
      await new Promise((resolve) => setTimeout(resolve, pollMs));
    }
  }

  async pushPseudoGradFrame(dlpgFrameBytes, signal = undefined) {
    const res = await fetch(this._url('/v1/push'), {
      method: 'POST',
      headers: this._headers('application/octet-stream'),
      body: dlpgFrameBytes,
      signal,
    });
    const txt = await res.text();
    if (!res.ok) {
      const err = new Error(`push HTTP ${res.status}: ${txt}`);
      err.status = res.status;
      err.body = txt;
      throw err;
    }
    return JSON.parse(txt);
  }

  async fetchStatus(signal = undefined) {
    const uiKind = this.workerKind === 'wasm' ? 'wasm-ui' : this.workerKind;
    const res = await fetch(this._url('/v1/status'), {
      method: 'GET',
      headers: this._headers(null, uiKind),
      signal,
    });
    if (!res.ok) {
      const err = new Error(`status HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }

  async fetchWeightsQ8(signal = undefined) {
    const uiKind = this.workerKind === 'wasm' ? 'wasm-ui' : this.workerKind;
    const res = await fetch(this._url('/v1/weights-q8'), {
      method: 'GET',
      headers: this._headers(null, uiKind),
      signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      const err = new Error(`weights-q8 HTTP ${res.status}: ${txt}`);
      err.status = res.status;
      err.body = txt;
      throw err;
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    return decodeDlsrReply(buf);
  }

  async leaveSwarm(
    { session = this.browserSession, workerIds = [] } = {},
    { keepalive = false, signal = undefined } = {},
  ) {
    const payload = {
      session: String(session || '').trim(),
      worker_ids: Array.isArray(workerIds) ? workerIds : [],
    };
    const res = await fetch(this._url('/v1/leave'), {
      method: 'POST',
      headers: this._headers('application/json', 'wasm-ui'),
      body: JSON.stringify(payload),
      keepalive: Boolean(keepalive),
      signal,
    });
    const txt = await res.text().catch(() => '');
    if (!res.ok) {
      const err = new Error(`leave HTTP ${res.status}: ${txt}`);
      err.status = res.status;
      err.body = txt;
      throw err;
    }
    return txt ? JSON.parse(txt) : { ok: true };
  }

  async resetSwarm(resetConfig = {}, signal = undefined) {
    const res = await fetch(this._url('/v1/reset'), {
      method: 'POST',
      headers: this._headers('application/json', 'wasm-ui'),
      body: JSON.stringify(resetConfig || {}),
      signal,
    });
    const txt = await res.text().catch(() => '');
    if (!res.ok) {
      const err = new Error(`reset HTTP ${res.status}: ${txt}`);
      err.status = res.status;
      err.body = txt;
      throw err;
    }
    return txt ? JSON.parse(txt) : { ok: true, round: 0 };
  }
}
