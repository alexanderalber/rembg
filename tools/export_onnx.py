"""Export BEN3 (BatchNorm folded) to ONNX for onnxruntime-web, with the large weights
moved to an external file whose layout the browser rebuilds from the packed 4-bit file.

Graph: input "image" [1, 3, 1024, 1024] float32 RGB in 0..1, output "alpha"
[1, 1, 1024, 1024] in 0..1 (ImageNet normalization, sigmoid and the choice of the best
of the three heads are inside the graph).

External data: every initializer that equals a model weight (possibly transposed, as
the exporter does for MatMul) is stored in "weights.bin" at an offset recorded in
work/build/weights-map.json: [{onnx, param, transposed, offset, length}]. The browser
dequantizes the packed tensors and writes them there. Small constants stay inside.

Zero arguments: exports from work/build/ben3-w4-deq.pt if it exists, else from the
original fp32 weights (for testing the export). Writes work/build/ben3.onnx and
weights-map.json, and checks the result with onnxruntime against PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, SIZE, DPTSegmentation, load_images  # noqa: E402
from build_model import BUILD, fold_batchnorm  # noqa: E402

EXTERNAL = "weights.bin"


class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        masks, aux = self.model((image - self.mean) / self.std)
        best = (aux == aux.amax(1, keepdim=True)).float()  # one-hot of the chosen head
        return (torch.sigmoid(masks) * best[:, :, None, None]).sum(1, keepdim=True)


def load_model():
    model = DPTSegmentation().eval()
    deq = BUILD / "ben3-w4-deq.pt"
    if deq.exists():
        fold_batchnorm(model)
        model.load_state_dict(torch.load(deq, map_location="cpu", weights_only=True))
        print(f"weights: {deq}")
    else:
        model.load_state_dict(torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True))
        fold_batchnorm(model)
        print("weights: original fp32 (no build yet)")
    return model.float()


def digest(a):
    return hashlib.sha1(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    model = load_model()
    wrapper = Wrapper(model).eval()
    x = torch.rand(1, 3, SIZE, SIZE)
    tmp = BUILD / "ben3-full.onnx"
    torch.onnx.export(wrapper, (x,), str(tmp), input_names=["image"], output_names=["alpha"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(tmp))

    params = {}
    for name, t in model.state_dict().items():
        a = t.numpy()
        params[digest(a)] = (name, False)
        if a.ndim == 2:
            params.setdefault(digest(a.T), (name, True))

    mapping, inside, offset = [], 0, 0
    blob = bytearray()
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        hit = params.get(digest(a)) if a.dtype == np.float32 and a.size >= 256 else None
        if hit is None:
            inside += a.nbytes
            continue
        while offset % 16:
            blob.append(0)
            offset += 1
        raw = np.ascontiguousarray(a).tobytes()
        mapping.append({"onnx": init.name, "param": hit[0], "transposed": hit[1], "offset": offset, "length": len(raw)})
        blob.extend(raw)
        offset += len(raw)
        init.ClearField("raw_data")
        del init.float_data[:]
        init.data_location = onnx.TensorProto.EXTERNAL
        for k, v in (("location", EXTERNAL), ("offset", str(mapping[-1]["offset"])), ("length", str(len(raw)))):
            e = init.external_data.add()
            e.key, e.value = k, v
    mapped = {e["param"] for e in mapping}
    missing = [n for n, t in model.state_dict().items() if n not in mapped and t.numel() >= 256]
    print(f"{len(mapping)} initializers external ({offset/1e6:.1f} MB), {inside/1e6:.2f} MB stay inside; "
          f"large params not found as initializers: {missing}")
    onnx.save(m, str(BUILD / "ben3.onnx"))
    (BUILD / EXTERNAL).write_bytes(bytes(blob))  # reference copy for the check below and the JS loader test
    (BUILD / "weights-map.json").write_text(json.dumps({"external": EXTERNAL, "size": offset, "tensors": mapping}, indent=0))
    tmp.unlink()
    print(f"onnx graph {(BUILD / 'ben3.onnx').stat().st_size/1e6:.2f} MB")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(BUILD / "ben3.onnx"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("onnxruntime providers:", sess.get_providers())
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    diffs = []
    with torch.inference_mode():
        for name, xn in load_images()[:8]:
            x01 = xn * std + mean
            ref = wrapper(x01).numpy()
            out = sess.run(["alpha"], {"image": x01.numpy()})[0]
            diffs.append(np.abs(out - ref).max() * 255)
    print(f"onnxruntime vs PyTorch, 8 images: max abs diff {max(diffs):.4f} / 255")


if __name__ == "__main__":
    main()
