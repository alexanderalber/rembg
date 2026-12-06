// Rebuilds the ONNX graph's external weights file from the packed 4-bit model.
//
// Packed file (written by tools/build_model.py, trimmed by tools/package_web.py),
// little endian: 8 bytes magic "BEN3Q4\0\0", uint32 header length, header JSON,
// zero padding to a multiple of 16, then the data blob (header offsets are relative
// to the blob).
//
// q4 tensor: codes [rows, cols], 4 bit, two per byte, low nibble first;
//            scale [rows, groups] fp16; zp [rows, groups] uint8;
//            value = (code - zp) * scale, group = floor(col / header.group).
//            "transposed": rows are dim 1 of the tensor (ConvTranspose2d weight
//            [in, out, kh, kw] stored as [out, in*kh*kw]).
// f16 tensor: plain fp16.
// Every tensor goes to byte offset "dst" of the external file as float32;
// "dstT" means the 2-D tensor is written transposed (the exporter turned Linear
// weights into MatMul operands).
//
// Pure: no DOM, no fetch. Used by worker.js and by tools/test_unpack.mjs.

const MAGIC = "BEN3Q4";

export function parseHeader(buffer) {
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.subarray(0, 6));
  if (magic !== MAGIC) throw new Error("not a BEN3Q4 file");
  const len = new DataView(buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + len)));
  let start = 12 + len;
  start += (16 - (start % 16)) % 16;
  return { header, blobOffset: start };
}

const F16_TABLE = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    if (e === 0) t[h] = s * m * 2 ** -24;
    else if (e === 31) t[h] = m ? NaN : s * Infinity;
    else t[h] = s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

function readF16(buffer, byteOffset, count) {
  // byteOffset is a multiple of 16 (writer pads), so the view is aligned
  const u16 = new Uint16Array(buffer, byteOffset, count);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = F16_TABLE[u16[i]];
  return out;
}

function product(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

// Values of one tensor in its PyTorch layout.
function tensorValues(buffer, blobOffset, t, group) {
  const n = product(t.shape);
  if (t.type === "f16") return readF16(buffer, blobOffset + t.data, n);
  const { rows, cols, groups } = t;
  const codes = new Uint8Array(buffer, blobOffset + t.codes, (rows * cols + 1) >> 1);
  const scale = readF16(buffer, blobOffset + t.scale, rows * groups);
  const zp = new Uint8Array(buffer, blobOffset + t.zp, rows * groups);
  const out = new Float32Array(n);
  // transposed (ConvTranspose2d): stored row r = output channel o, column c = i*k + kk;
  // PyTorch layout [in, out, k] puts it at (i*rows + o)*k + kk.
  const k = t.transposed ? product(t.shape.slice(2)) : 0;
  for (let r = 0; r < rows; r++) {
    const rowBase = r * cols;
    for (let c = 0; c < cols; c++) {
      const idx = rowBase + c;
      const byte = codes[idx >> 1];
      const code = idx & 1 ? byte >> 4 : byte & 15;
      const g = r * groups + ((c / group) | 0);
      const v = (code - zp[g]) * scale[g];
      if (t.transposed) {
        const i = (c / k) | 0;
        out[(i * rows + r) * k + (c - i * k)] = v;
      } else {
        out[idx] = v;
      }
    }
  }
  return out;
}

// buffer: ArrayBuffer of the packed file. Returns { name, data: Uint8Array } for
// onnxruntime's externalData option.
export function rebuildExternal(buffer, onProgress) {
  const { header, blobOffset } = parseHeader(buffer);
  const ext = new ArrayBuffer(header.external.size);
  const dst = new Float32Array(ext);
  const tensors = header.tensors;
  for (let ti = 0; ti < tensors.length; ti++) {
    const t = tensors[ti];
    const v = tensorValues(buffer, blobOffset, t, header.group);
    const base = t.dst / 4;
    if (t.dstT) {
      const [R, C] = t.shape;
      for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) dst[base + c * R + r] = v[r * C + c];
    } else {
      dst.set(v, base);
    }
    if (onProgress) onProgress((ti + 1) / tensors.length);
  }
  return { name: header.external.name, data: new Uint8Array(ext) };
}
