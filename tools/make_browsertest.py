"""Inputs and reference outputs for the browser self-test (browser_test.mjs).

For a few test photos: the model input exactly as the reference preprocessing makes
it (Lanczos to 1024, planar RGB 0..1, float32) and the alpha onnxruntime (CPU)
computes from it with the shipped graph and weights. The browser runs the same input
through docs/worker.js, so any difference is the browser runtime, not resizing.

Zero arguments. Writes work/browsertest/ (input_*.bin, ref_*.bin, index.html, test.js).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, SIZE  # noqa: E402

OUT = WORK / "browsertest"
# The first 3 test photos by name (the photos themselves stay out of git).
PICK = sorted(p.name for p in (WORK / "images" / "user").iterdir())[:3] if (WORK / "images" / "user").exists() else []

PAGE = """<!doctype html><meta charset="utf-8"><title>rembg self-test</title>
<pre id="log">running</pre><script type="module" src="test.js"></script>"""

TEST_JS = r"""
const N = %d, S = %d;
const log = (s) => { document.getElementById('log').textContent += '\n' + s; };
const w = new Worker('/rembg/worker.js', { type: 'module' });
let backend = null;
const waiters = [];
w.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'ready') { backend = m.backend; log('ready: ' + backend); }
  else if (m.type === 'progress') { /* quiet */ }
  else if (m.type === 'error') { window.__result = { error: m.message }; log('error ' + m.message); }
  else if (m.type === 'alpha') waiters.shift()(m);
};
const run = (image) => new Promise((r) => { waiters.push(r); w.postMessage({ type: 'run', id: Math.random(), image }, [image.buffer]); });
const t0 = performance.now();
w.postMessage({ type: 'init' });
const res = [];
for (let k = 0; k < N; k++) {
  const inp = new Float32Array(await (await fetch(`input_${k}.bin`)).arrayBuffer());
  const ref = new Float32Array(await (await fetch(`ref_${k}.bin`)).arrayBuffer());
  const out = await run(inp);
  let max = 0, sum = 0, gt8 = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs(out.alpha[i] - ref[i]) * 255;
    sum += d; if (d > max) max = d; if (d > 8) gt8++;
  }
  res.push({ k, ms: Math.round(out.ms), mae255: sum / ref.length, max255: max, pct_gt8: 100 * gt8 / ref.length });
  log(JSON.stringify(res[res.length - 1]));
}
window.__result = { backend, total_ms: Math.round(performance.now() - t0), images: res };
log('done');
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(WORK / "build" / "ben3.onnx"), providers=["CPUExecutionProvider"])
    for k, name in enumerate(PICK):
        img = np.asarray(ImageOps.exif_transpose(Image.open(WORK / "images" / "user" / name)).convert("RGB"))
        small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        x = (small.astype(np.float32) / 255).transpose(2, 0, 1)[None].copy()
        alpha = sess.run(["alpha"], {"image": x})[0]
        x.tofile(OUT / f"input_{k}.bin")
        alpha.astype(np.float32).tofile(OUT / f"ref_{k}.bin")
        print(name, "ok")
    (OUT / "index.html").write_text(PAGE, encoding="utf-8")
    (OUT / "test.js").write_text(TEST_JS % (len(PICK), SIZE), encoding="utf-8")
    (OUT / "picks.json").write_text(json.dumps(PICK))


if __name__ == "__main__":
    main()
