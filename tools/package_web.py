"""Package the model for the web page: docs/model/ben3.onnx (graph, ~0.4 MB) and
docs/model/ben3-w4.bin (packed 4-bit weights plus everything the browser needs to
rebuild the graph's external weights file).

Reads work/build/ben3-w4.bin (from build_model.py) and work/build/ben3.onnx +
weights-map.json (from export_onnx.py, which must have run on the GPTQ weights).
Tensors the graph never uses (encoder layer 11, final norm, mask token,
refinenet4.resConfUnit1) are dropped.

Output header = build header with, per tensor, "dst" (byte offset in the rebuilt
external file) and "dstT" (true: write the 2-D tensor transposed, as the exporter
stored it for MatMul), plus "external": {"name", "size"}.

Zero arguments. Also writes work/build/web-check.json with sizes for the JS test.
"""
from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_model import BUILD, MAGIC  # noqa: E402
from quant_sweep import ROOT  # noqa: E402

DOCS_MODEL = ROOT / "docs" / "model"


def read_packed(path):
    raw = path.read_bytes()
    assert raw[:8] == MAGIC
    n = struct.unpack("<I", raw[8:12])[0]
    header = json.loads(raw[12:12 + n])
    start = 12 + n
    start += (-start) % 16
    return header, raw[start:]


def main():
    DOCS_MODEL.mkdir(parents=True, exist_ok=True)
    header, blob = read_packed(BUILD / "ben3-w4.bin")
    wmap = json.loads((BUILD / "weights-map.json").read_text())
    by_param = {}
    for e in wmap["tensors"]:
        assert e["param"] not in by_param, f"param mapped twice: {e['param']}"
        by_param[e["param"]] = e

    out_tensors, new_blob = [], bytearray()

    def copy(off, nbytes):
        while len(new_blob) % 16:
            new_blob.append(0)
        o = len(new_blob)
        new_blob.extend(blob[off:off + nbytes])
        return o

    dropped = []
    for t in header["tensors"]:
        e = by_param.get(t["name"])
        if e is None:
            dropped.append(t["name"])
            continue
        n = 1
        for s in t["shape"]:
            n *= s
        assert e["length"] == n * 4, (t["name"], e["length"], n)
        t = dict(t, dst=e["offset"], dstT=e["transposed"])
        if t["type"] == "q4":
            rows, cols, groups = t["rows"], t["cols"], t["groups"]
            t["codes"] = copy(t["codes"], (rows * cols + 1) // 2)
            t["scale"] = copy(t["scale"], rows * groups * 2)
            t["zp"] = copy(t["zp"], rows * groups)
        else:
            t["data"] = copy(t["data"], n * 2)
        out_tensors.append(t)
    missing = set(by_param) - {t["name"] for t in out_tensors}
    assert not missing, f"graph needs tensors the packed file lacks: {missing}"

    header = dict(header, tensors=out_tensors, external={"name": wmap["external"], "size": wmap["size"]})
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pre = MAGIC + struct.pack("<I", len(hj)) + hj
    pre += b"\0" * ((-len(pre)) % 16)
    data = pre + bytes(new_blob)
    (DOCS_MODEL / "ben3-w4.bin").write_bytes(data)
    shutil.copyfile(BUILD / "ben3.onnx", DOCS_MODEL / "ben3.onnx")
    print(f"dropped {len(dropped)} unused tensors: {dropped}")
    print(f"docs/model/ben3-w4.bin {len(data)/1e6:.2f} MB, ben3.onnx {(DOCS_MODEL / 'ben3.onnx').stat().st_size/1e6:.2f} MB, "
          f"external file rebuilt in the browser: {wmap['size']/1e6:.1f} MB")
    (BUILD / "web-check.json").write_text(json.dumps({"bin_bytes": len(data), "onnx_bytes": (DOCS_MODEL / 'ben3.onnx').stat().st_size}))


if __name__ == "__main__":
    main()
