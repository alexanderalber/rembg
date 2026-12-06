// Module worker: downloads the model once (kept in the Cache API), rebuilds the
// float32 weights from the packed 4-bit file, and runs BEN3 with onnxruntime-web
// (WebGPU, falling back to single-threaded WASM: GitHub Pages cannot send the
// COOP/COEP headers that threads need).
//
// In:  { type: "init" }
//      { type: "run", id, image: Float32Array [3*S*S], planar RGB in 0..1 }
// Out: { type: "progress", stage: "download" | "unpack" | "session", done, total }
//      { type: "ready", backend }
//      { type: "alpha", id, alpha: Float32Array [S*S], ms }   (transferred)
//      { type: "error", id?, message }

import * as ort from "./vendor/ort/ort.webgpu.min.mjs";
import { rebuildExternal } from "./unpack.js";

export const SIZE = 1024;
const VERSION = "1"; // bump when the model files change, so old caches are dropped
const CACHE = "rembg-model-v" + VERSION;
const FILES = {
  graph: new URL("./model/ben3.onnx", import.meta.url).href,
  weights: new URL("./model/ben3-w4.bin", import.meta.url).href,
};

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

let session = null;
let backend = null;

const post = (m, transfer) => self.postMessage(m, transfer || []);

async function fetchCached(url, onBytes) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength, buf.byteLength);
      return buf;
    }
  } catch (_) {
    cache = null; // Cache API unavailable (private mode etc.): just download
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onBytes(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) {
    try { await cache.put(url, new Response(buf.slice().buffer)); } catch (_) { /* quota: fine */ }
  }
  return buf.buffer;
}

async function dropOldCaches() {
  try {
    for (const k of await caches.keys()) if (k.startsWith("rembg-model-") && k !== CACHE) await caches.delete(k);
  } catch (_) { /* ignore */ }
}

async function init() {
  dropOldCaches();
  const got = { graph: 0, weights: 0 };
  const tot = { graph: 0, weights: 0 };
  const report = (key) => (g, t) => {
    got[key] = g; tot[key] = t;
    post({ type: "progress", stage: "download", done: got.graph + got.weights, total: tot.graph + tot.weights });
  };
  const [graph, packed] = await Promise.all([
    fetchCached(FILES.graph, report("graph")),
    fetchCached(FILES.weights, report("weights")),
  ]);
  post({ type: "progress", stage: "unpack", done: 0, total: 1 });
  const external = rebuildExternal(packed, (f) => post({ type: "progress", stage: "unpack", done: f, total: 1 }));
  post({ type: "progress", stage: "session", done: 0, total: 1 });

  const attempts = [];
  if (self.navigator && navigator.gpu) attempts.push("webgpu");
  attempts.push("wasm");
  let lastErr = null;
  for (const ep of attempts) {
    try {
      session = await ort.InferenceSession.create(new Uint8Array(graph), {
        executionProviders: [ep],
        externalData: [{ path: external.name, data: external.data }],
        graphOptimizationLevel: "all",
      });
      backend = ep;
      break;
    } catch (e) {
      lastErr = e;
    }
  }
  if (!session) throw lastErr || new Error("no execution provider worked");
  post({ type: "ready", backend });
}

async function run(id, image) {
  const t0 = performance.now();
  const input = new ort.Tensor("float32", image, [1, 3, SIZE, SIZE]);
  const out = await session.run({ image: input });
  const alpha = out.alpha.data instanceof Float32Array ? out.alpha.data : Float32Array.from(out.alpha.data);
  const copy = new Float32Array(alpha); // own buffer, transferable
  input.dispose?.();
  out.alpha.dispose?.();
  post({ type: "alpha", id, alpha: copy, ms: performance.now() - t0 }, [copy.buffer]);
}

let initPromise = null;
self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === "init") {
      initPromise = initPromise || init();
      await initPromise;
    } else if (m.type === "run") {
      await (initPromise || (initPromise = init()));
      await run(m.id, m.image);
    }
  } catch (e) {
    post({ type: "error", id: m.id, message: String(e && e.message ? e.message : e) });
  }
};
