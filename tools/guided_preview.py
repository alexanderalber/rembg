"""Visual check of the optional guided-filter edge refinement (docs/guided.js).

For a few test photos: model alpha (onnxruntime CPU, shipped graph and weights),
dumps for tools/test_guided.mjs, runs it, then renders crops of the densest edge
region: filter off and on, over black and white.

Zero arguments. Optional: radius eps band (passed to the filter).
Writes work/guided/crop_*.png.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, ROOT, SIZE  # noqa: E402

OUT = WORK / "guided"
# The first 5 test photos by name (the photos themselves stay out of git).
PICK = sorted(p.name for p in (WORK / "images" / "user").iterdir())[:5] if (WORK / "images" / "user").exists() else []


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(WORK / "build" / "ben3.onnx"), providers=["CPUExecutionProvider"])
    for k, name in enumerate(PICK):
        key = f"{k:02d}"
        if (OUT / f"{key}_alpha.f32").exists():
            continue
        img = np.asarray(ImageOps.exif_transpose(Image.open(WORK / "images" / "user" / name)).convert("RGB"))
        H, W = img.shape[:2]
        small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        x = (small.astype(np.float32) / 255).transpose(2, 0, 1)[None].copy()
        alpha = sess.run(["alpha"], {"image": x})[0][0, 0].astype(np.float32)
        rgba = np.dstack([img, np.full((H, W), 255, np.uint8)])
        srgba = np.dstack([small, np.full((SIZE, SIZE), 255, np.uint8)])
        rgba.tofile(OUT / f"{key}_full.rgba")
        srgba.tofile(OUT / f"{key}_small.rgba")
        alpha.tofile(OUT / f"{key}_alpha.f32")
        (OUT / f"{key}.json").write_text(json.dumps({"W": W, "H": H, "w": SIZE, "h": SIZE, "name": name}))
        print("dumped", name)
    subprocess.run(["node", str(ROOT / "tools" / "test_guided.mjs"), str(OUT), *sys.argv[1:]], check=True)

    for meta in sorted(OUT.glob("*.json")):
        key = meta.stem
        m = json.loads(meta.read_text())
        W, H = m["W"], m["H"]
        img = np.fromfile(OUT / f"{key}_full.rgba", np.uint8).reshape(H, W, 4)[..., :3].astype(np.float32)
        off = np.fromfile(OUT / f"{key}_off.u8", np.uint8).reshape(H, W).astype(np.float32) / 255
        on = np.fromfile(OUT / f"{key}_on.u8", np.uint8).reshape(H, W).astype(np.float32) / 255
        # crop where the two differ most, 600 px square
        d = cv2.blur(np.abs(on - off), (151, 151))
        y, x = np.unravel_index(d.argmax(), d.shape)
        r = 300
        y0, x0 = max(0, min(H - 2 * r, y - r)), max(0, min(W - 2 * r, x - r))
        sl = (slice(y0, y0 + 2 * r), slice(x0, x0 + 2 * r))
        tiles = []
        for bg in (0.0, 255.0):
            row = []
            for a in (off, on):
                c = img[sl] * a[sl][..., None] + bg * (1 - a[sl][..., None])
                row.append(c.clip(0, 255).astype(np.uint8))
            tiles.append(np.hstack(row))
        sheet = np.vstack(tiles)
        cv2.putText(sheet, "off", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.putText(sheet, "guided", (2 * r + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        Image.fromarray(sheet).save(OUT / f"crop_{key}.png")
        print(OUT / f"crop_{key}.png", m["name"])


if __name__ == "__main__":
    main()
