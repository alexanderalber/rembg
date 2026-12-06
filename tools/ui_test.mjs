// End-to-end check of the real page in headless Chrome: open /rembg/, hand a photo
// to the file input, wait for the cutout, read what the page shows, take screenshots.
//
// Needs tools/serve.py running (port 8010).
//
//   node tools/ui_test.mjs [photo] [--width=1280] [--theme=light]
//
// Screenshots go to work/ui/.

import { spawn } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (k, d) => (args.find((a) => a.startsWith(`--${k}=`)) || "").split("=")[1] || d;
const userDir = join(root, "work/images/user");
const photo = resolve(args.find((a) => !a.startsWith("--")) || join(userDir, readdirSync(userDir).sort()[0]));
const width = Number(opt("width", "1280"));
const theme = opt("theme", "");
const outDir = join(root, "work/ui");
mkdirSync(outDir, { recursive: true });

const chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9334;
const profile = mkdtempSync(join(tmpdir(), "rembg-ui-"));
const url = opt("base", "http://localhost:8010/rembg/") + (theme ? `?theme=${theme}` : "");
const proc = spawn(chrome, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--enable-unsafe-webgpu", `--window-size=${width},1000`, url], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let target = null;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(300);
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page" && t.url.includes("/rembg/")); } catch (_) {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let seq = 0;
const calls = new Map();
const errors = [];
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && calls.has(m.id)) { calls.get(m.id)(m); calls.delete(m.id); }
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
  if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(m.params.entry.text + " " + (m.params.entry.url || ""));
});
const call = (method, params = {}) => new Promise((r) => { const id = ++seq; calls.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async (expression) => (await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true })).result?.result?.value;
const shot = async (name) => {
  const r = await call("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  writeFileSync(join(outDir, name), Buffer.from(r.result.data, "base64"));
};

await call("Runtime.enable");
await call("Log.enable");
await call("Page.enable");
await sleep(1500);
await shot(`empty-${width}.png`);

const doc = await call("DOM.getDocument", { depth: -1 });
const q = await call("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
await call("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [photo] });

const t0 = Date.now();
let state = null;
while (Date.now() - t0 < 10 * 60 * 1000) {
  await sleep(1000);
  state = await evaluate(`JSON.stringify({
    status: [...document.querySelectorAll('.rb-status')].map(e => e.textContent),
    warn: [...document.querySelectorAll('.rb-warn')].map(e => e.textContent),
    download: !document.querySelector('.tool-btn-primary')?.disabled,
    img: document.querySelector('img.rb-view')?.naturalWidth || 0
  })`);
  const s = JSON.parse(state);
  if (s.download || s.warn.length) break;
}
console.log("state:", state, "after", Math.round((Date.now() - t0) / 1000), "s");
await sleep(500);
await shot(`result-${width}${theme ? "-" + theme : ""}.png`);
// edge switch: turn it on, wait for the recomposed PNG
const before = await evaluate(`document.querySelector('img.rb-view').src`);
const tg = Date.now();
await evaluate(`document.querySelector('.rb-switch input').click()`);
let after = before;
while (after === before && Date.now() - tg < 60000) { await sleep(250); after = await evaluate(`document.querySelector('img.rb-view').src`); }
console.log("guided switch:", after !== before ? `new cutout after ${Date.now() - tg} ms` : "NO CHANGE",
  await evaluate(`localStorage.getItem('rembg.guided')`));
await shot(`result-guided-${width}.png`);
// cycle the backdrop to black and the view to original for two more screenshots
await evaluate(`[...document.querySelectorAll('button.lang-seg')].find(b => b.textContent === 'Black')?.click()`);
await sleep(300);
await shot(`result-black-${width}.png`);
console.log("errors:", errors.length ? errors : "none");
ws.close();
proc.kill();
await sleep(500);
try { rmSync(profile, { recursive: true, force: true }); } catch (_) {}
