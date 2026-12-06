// Checks docs/unpack.js: rebuilding the external weights from docs/model/ben3-w4.bin
// must give byte for byte the weights.bin that tools/export_onnx.py wrote from the
// dequantized PyTorch weights.
//
//   node tools/test_unpack.mjs

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { rebuildExternal } from "../docs/unpack.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const packed = readFileSync(join(root, "docs/model/ben3-w4.bin"));
const expected = readFileSync(join(root, "work/build/weights.bin"));

const t0 = performance.now();
const ab = packed.buffer.slice(packed.byteOffset, packed.byteOffset + packed.byteLength);
const { name, data } = rebuildExternal(ab);
const ms = performance.now() - t0;

if (data.length !== expected.length) {
  console.error(`FAIL size ${data.length} != ${expected.length}`);
  process.exit(1);
}
let bad = 0, first = -1;
for (let i = 0; i < data.length; i++) {
  if (data[i] !== expected[i]) { bad++; if (first < 0) first = i; }
}
if (bad) {
  console.error(`FAIL ${bad} bytes differ, first at ${first}`);
  process.exit(1);
}
console.log(`OK ${name}: ${(data.length / 1e6).toFixed(1)} MB identical, rebuilt in ${ms.toFixed(0)} ms`);
