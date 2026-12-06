// Browser self-test: runs the shipped worker (docs/worker.js, real model files, real
// onnxruntime-web) in headless Chrome and compares its alpha with onnxruntime CPU.
//
// Needs: tools/serve.py running (port 8010) and work/browsertest from
// tools/make_browsertest.py.
//
//   node tools/browser_test.mjs [chrome.exe path] [--wasm]
//
// --wasm disables WebGPU, to measure the fallback.

import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const args = process.argv.slice(2);
const wasm = args.includes("--wasm");
const chrome = args.find((a) => !a.startsWith("--")) || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333;
const profile = mkdtempSync(join(tmpdir(), "rembg-chrome-"));
const flags = [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check",
  wasm ? "--disable-gpu" : "--enable-unsafe-webgpu",
  "http://localhost:8010/rembg-test/",
];
const proc = spawn(chrome, flags, { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let target = null;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(300);
  try {
    const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    target = list.find((t) => t.type === "page" && t.url.includes("rembg-test"));
  } catch (_) { /* not up yet */ }
}
if (!target) { console.error("no page target"); proc.kill(); process.exit(1); }

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let seq = 0;
const calls = new Map();
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && calls.has(m.id)) { calls.get(m.id)(m); calls.delete(m.id); }
  if (m.method === "Runtime.consoleAPICalled") console.log("[console]", m.params.args.map((a) => a.value).join(" "));
  if (m.method === "Runtime.exceptionThrown") console.log("[exception]", JSON.stringify(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
});
const call = (method, params = {}) => new Promise((r) => { const id = ++seq; calls.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
await call("Runtime.enable");

const t0 = Date.now();
let result = null;
while (!result && Date.now() - t0 < 20 * 60 * 1000) {
  await sleep(2000);
  const r = await call("Runtime.evaluate", { expression: "JSON.stringify(window.__result || null)", returnByValue: true });
  const v = r.result?.result?.value;
  if (v && v !== "null") result = JSON.parse(v);
}
const gpu = await call("Runtime.evaluate", {
  expression: "(async()=>{try{const a=await navigator.gpu?.requestAdapter();const i=a&&(a.info||await a.requestAdapterInfo?.());return JSON.stringify(i?{vendor:i.vendor,arch:i.architecture,desc:i.description}:null)}catch(e){return String(e)}})()",
  awaitPromise: true, returnByValue: true });
console.log("adapter:", gpu.result?.result?.value);
console.log(JSON.stringify(result, null, 1));
ws.close();
proc.kill();
await sleep(500);
try { rmSync(profile, { recursive: true, force: true }); } catch (_) { /* locked, fine */ }
