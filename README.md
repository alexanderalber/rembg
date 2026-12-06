# rembg

Background removal in the browser: [alber.me/rembg](https://alber.me/rembg/).

The page runs [BEN3](https://huggingface.co/PramaLLC/BEN3) (Prama LLC, MIT), whose
encoder is [DINOv3](https://github.com/facebookresearch/dinov3) ViT-B/16 (DINOv3
License), through [ONNX Runtime Web](https://onnxruntime.ai/) on WebGPU, with a
single-threaded WASM fallback. Images never leave the browser.

**Built with DINOv3.**

## How the model gets small

The original checkpoint is 464 MB of fp32. The page downloads 58 MB:

- BatchNorm folded into the convolutions (same model, fewer tensors).
- Every Linear/Conv weight quantized to 4 bit with GPTQ, groups of 128, asymmetric,
  fp16 scales. Calibration: 339 unlabelled photos (not published).
- Everything else in fp16. Tensors the graph never uses (the last encoder block,
  the final norm, one unused fusion unit) are dropped.
- The browser dequantizes to fp32 at load time and hands the result to ONNX Runtime
  as external data, so the runtime only ever sees a plain fp32 graph.

Quality against the fp32 model, measured on 1024 x 1024 alpha (0..255 scale), 14
representative photos: mean absolute error 0.24, worst photo 0.48, 0.5 % of pixels
off by more than 8. Visible when flipping between the two, with no consistent winner.
Details and the 8-bit and 5-bit alternatives: `tools/quant_sweep.py`, `tools/gptq.py`.

## Optional edge refinement

The model sees the photo at 1024 x 1024, so on a large photo the edge is a soft band
a few pixels wide (plus a faint dotted fringe from the model's upsampling layer). A
switch on the page, off by default, redraws that band with a fast guided filter
(`docs/guided.js`): coefficients on the 1024 grid, applied to the full-resolution
photo, only near the mask's transitions, clamped to the local range of the coarse
mask. Under a second for 20 megapixels. Visual check: `tools/guided_preview.py`.

## Layout

- `docs/`: the GitHub Pages site (served at `/rembg/`). Page shell (CSS, nav, React,
  htm, icons) comes from the [alber.me site repo](https://github.com/alexanderalber/alexanderalber.github.io)
  on the same origin, so the page looks like the other tools there.
  - `index.html`: page, `worker.js`: model loading and inference, `unpack.js`: packed
    4-bit format to fp32.
  - `model/`: `ben3.onnx` (graph, 0.4 MB) and `ben3-w4.bin` (weights).
  - `vendor/ort/`: onnxruntime-web 1.31.1, unchanged.
- `tools/`: the pipeline that produces `docs/model/`.

## Rebuilding the model

Python 3.12, venv in `venv/`:

```
py -3.12 -m venv venv
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\pip install -r requirements.txt
```

Put the BEN3 files (`ben3.py`, `ben3.pth`) from Hugging Face into `work/hf/` and the
calibration photos into `dataset/`. Then, each script runs with zero arguments:

1. `tools/build_model.py`: fold, GPTQ, pack (`work/build/ben3-w4.bin`), about 20 min on an RTX 3090.
2. `tools/export_onnx.py`: ONNX graph with external weights, checked against PyTorch.
3. `tools/package_web.py`: writes `docs/model/`.
4. `node tools/test_unpack.mjs`: the JS unpacker must rebuild the weights byte for byte.

Browser checks (with `tools/serve.py` running, which also serves the site repo next to
this one): `tools/make_browsertest.py`, then `node tools/browser_test.mjs` (WebGPU result
against onnxruntime CPU) and `node tools/ui_test.mjs` (the real page, end to end).

## Licenses

Own code: MIT (`LICENSE`). Model weights: derived from BEN3 (MIT) and DINOv3
(`docs/LICENSE-DINOv3.txt`). ONNX Runtime Web: MIT (`docs/vendor/ort/LICENSE`).
Not affiliated with Prama LLC or Meta.
