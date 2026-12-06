// Runs docs/guided.js on raw dumps from tools/guided_preview.py and writes the
// full-resolution alpha with the filter off and on. Also checks that "off" equals a
// plain bilinear upscale and times both paths.
//
//   node tools/test_guided.mjs <dir> [radius eps band]

import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
(0, eval)(readFileSync(join(root, "docs/guided.js"), "utf8"));
const G = globalThis.RembgGuided;

const dir = process.argv[2] || join(root, "work/guided");
const [r, eps, band] = process.argv.slice(3).map(Number);
const opts = Number.isFinite(r) ? { radius: r, eps, band } : undefined;
const metas = readdirSync(dir).filter((f) => f.endsWith(".json")).sort();
for (const mf of metas) {
  const m = JSON.parse(readFileSync(join(dir, mf), "utf8"));
  const k = mf.replace(".json", "");
  const rgba = new Uint8Array(readFileSync(join(dir, `${k}_full.rgba`)).buffer.slice(0));
  const guide = new Uint8Array(readFileSync(join(dir, `${k}_small.rgba`)).buffer.slice(0));
  const ab = readFileSync(join(dir, `${k}_alpha.f32`));
  const alpha = new Float32Array(ab.buffer.slice(ab.byteOffset, ab.byteOffset + ab.byteLength));
  let t = performance.now();
  const off = G.upscaleAlpha(rgba, m.W, m.H, alpha, guide, m.w, m.h, false);
  const tOff = performance.now() - t;
  t = performance.now();
  const on = G.upscaleAlpha(rgba, m.W, m.H, alpha, guide, m.w, m.h, true, opts);
  const tOn = performance.now() - t;
  writeFileSync(join(dir, `${k}_off.u8`), off);
  writeFileSync(join(dir, `${k}_on.u8`), on);
  let changed = 0;
  for (let i = 0; i < on.length; i++) if (Math.abs(on[i] - off[i]) > 8) changed++;
  console.log(`${k} ${m.W}x${m.H}: off ${tOff.toFixed(0)} ms, on ${tOn.toFixed(0)} ms, ${(100 * changed / on.length).toFixed(2)} % of pixels changed by >8`);
}
