# alien-dllm-demo

> **Live GitHub Pages Demo (Static, Zero Backend Required):** **[https://aikitllc.github.io/alien-dllm-demo/](https://aikitllc.github.io/alien-dllm-demo/)**
> **Live Cloudflare Edge Swarm Demo (Multi-Browser Durable Object):** **[https://alien-dllm-swarm.tony-6ab.workers.dev](https://alien-dllm-swarm.tony-6ab.workers.dev)**

Public static WebAssembly demo for **`alien-dllm`** — a zero-import WebAssembly (`v128` SIMD) decentralized Diffusion LLM (`MDLM`, `BD3-LM`, `Causal`) training and parallel `[MASK]` denoising dashboard.

> **Repository scope:** This repository hosts **compiled browser demo assets only** (zero source code). The upstream `AIKitLLC/alien-dllm` source repository is **private**, matching the `AIKitLLC/alien-candle` (private) / `AIKitLLC/alien-candle-demo` (public static demo) convention.

## Included Static Assets

| File | Size | Purpose |
| :--- | ---: | :--- |
| `index.html` | — | Self-contained dark-mode decentralized training & denoising dashboard |
| `app.js` | — | Mode 2 (serverless in-browser) & Mode 1 (Cloudflare Edge swarm) controller |
| `worker.js` | — | Parallel WebWorker runtime for trainer and coordinator roles |
| `dllm_wasm_sdk.mjs` | — | Zero-dependency ES module SDK (`DllmWasmEngine`, `DllmVocab`, `DllmMeshHttpClient`) |
| `alien_dllm.wasm` | `419,456 B` | Pure-Alien zero-import WebAssembly engine (`v128` SIMD, `0` host imports) |
| `demo_corpus.bin` | `327,696 B` | 81,920-token `DLLM` v1 shard (`V=512`) |
| `vocab.json` | `23,754 B` | Byte-level BPE vocabulary for prompt encoding and denoising display |
| `.nojekyll` | `0 B` | Serves static assets directly on GitHub Pages without Jekyll processing |

## Execution Modes

- **Mode 2 — In-Browser Serverless Swarm (default on GitHub Pages):** Spawns 1 in-tab `O(P)` WASM Coordinator WebWorker and `4–64` parallel WASM `v128` SIMD Training WebWorkers with IndexedDB checkpoint resume and zero backend required.
- **Mode 1 — Connected Global / LAN Swarm:** Connects directly over HTTPS + CORS to the live Cloudflare Workers SQLite Durable Object Coordinator (`https://alien-dllm-swarm.tony-6ab.workers.dev`) using the public demo bearer token `alien-dllm-dev-token` (or any compatible self-hosted coordinator endpoint).

## Local Preview

```bash
python3 -m http.server 8080
# Open http://127.0.0.1:8080/
```

## License

Apache-2.0 — see `AIKitLLC/alien-dllm` (private) for full upstream licensing and attribution.
