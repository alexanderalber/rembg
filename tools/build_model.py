"""Build the shipped BEN3 weights: BatchNorm folded into the convs, GPTQ 4 bit,
groups of 128, packed into one binary the browser dequantizes at load time.

Steps:
1. load fp32, fold every BatchNorm into the conv before it (mathematically the same model)
2. GPTQ w4 g128 with the calibration photos (see gptq.py)
3. all other tensors rounded to fp16, exactly as shipped
4. evaluate against the original fp32 model on the test images
5. write work/build/ben3-w4.bin (packed) and work/build/ben3-w4-deq.pt (the same
   weights dequantized to fp32, used for the ONNX export and for checks)

Packed format, little endian:
  8 bytes magic "BEN3Q4\\0\\0", uint32 header length, header JSON (UTF-8), zero padding
  to a multiple of 16, then the data blob. Offsets in the header are relative to the blob.
  q4 tensors: codes [rows, cols] as 4-bit, two per byte, low nibble first, row-major;
  scale [rows, groups] fp16; zp [rows, groups] uint8. value = (code - zp) * scale.
  "transposed": the stored rows are dim 1 of the tensor (ConvTranspose2d weights).
  f16 tensors: plain fp16.

Zero arguments. Takes about 20 minutes on an RTX 3090.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, DPTSegmentation, load_images  # noqa: E402
from quant_sensitivity import run_all, errors  # noqa: E402
from gptq import load_calib, quantize_gptq  # noqa: E402

BUILD = WORK / "build"
BITS, GROUP = 4, 128
MAGIC = b"BEN3Q4\0\0"


def fold_batchnorm(model):
    """ResidualConvUnit: conv1 -> bn1, conv2 -> bn2. Fold and replace bn by Identity."""
    n = 0
    for mod in model.modules():
        if getattr(mod, "bn", False) and hasattr(mod, "bn1"):
            for conv_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2")):
                conv, bn = getattr(mod, conv_name), getattr(mod, bn_name)
                k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv.weight.data = conv.weight.data * k.view(-1, 1, 1, 1)
                conv.bias.data = (conv.bias.data - bn.running_mean) * k + bn.bias
                setattr(mod, bn_name, nn.Identity())
                n += 1
    return n


def write_packed(path, model, packed):
    header = {"format": "BEN3Q4", "bits": BITS, "group": GROUP, "tensors": []}
    blob = bytearray()

    def add(arr):
        while len(blob) % 16:
            blob.append(0)
        off = len(blob)
        blob.extend(arr.tobytes())
        return off

    for name, t in model.state_dict().items():
        if name in packed:
            p = packed[name]
            codes = p["codes"].numpy()
            rows, cols = codes.shape
            flat = codes.reshape(-1)
            if flat.size % 2:
                flat = np.concatenate([flat, np.zeros(1, np.uint8)])
            nib = (flat[0::2] & 15) | ((flat[1::2] & 15) << 4)
            header["tensors"].append({
                "name": name, "shape": list(t.shape), "type": "q4", "rows": rows, "cols": cols,
                "transposed": p["transposed"], "groups": int(p["scale"].shape[1]),
                "codes": add(nib.astype(np.uint8)), "scale": add(p["scale"].numpy().astype("<f2")),
                "zp": add(p["zp"].numpy().astype(np.uint8))})
        else:
            header["tensors"].append({"name": name, "shape": list(t.shape), "type": "f16",
                                      "data": add(t.detach().cpu().numpy().astype("<f2"))})
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pre = MAGIC + struct.pack("<I", len(hj)) + hj
    pre += b"\0" * ((-len(pre)) % 16)
    path.write_bytes(pre + bytes(blob))
    return len(pre) + len(blob)


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sd = torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True)
    ref_model = DPTSegmentation().eval()
    ref_model.load_state_dict(sd)
    ref_model = ref_model.float().cuda()
    images = load_images()
    user = [i for i, (n, _) in enumerate(images) if n.startswith("user/")]
    refs = [run_all(ref_model, x) for _, x in images]

    model = DPTSegmentation().eval()
    model.load_state_dict(sd)
    model = model.float().cuda()
    print(f"folded {fold_batchnorm(model)} BatchNorms")
    e = errors(refs, [run_all(model, x) for _, x in images])
    print(f"after folding: same-head MAE {e['same_mae']:.5f}, worst {e['same_worst']:.5f}")
    del ref_model

    calib = load_calib()
    print(f"{len(calib)} calibration images")
    packed = {}
    t0 = time.time()
    quantize_gptq(model, calib, BITS, GROUP, packed)
    print(f"GPTQ took {time.time()-t0:.0f}s")
    with torch.no_grad():
        for name, t in model.state_dict().items():
            if name not in packed and t.is_floating_point():
                t.copy_(t.half().float())

    # the dequantized weights must equal what the packed file reproduces
    sdq = model.state_dict()
    for name, p in packed.items():
        c = p["codes"].float()
        rows, cols = c.shape
        g = torch.arange(cols) // GROUP
        deq = (c - p["zp"].float()[:, g]) * p["scale"].float()[:, g]
        w = sdq[name].cpu()
        w = w.transpose(0, 1) if p["transposed"] else w
        diff = (deq - w.reshape(rows, cols)).abs().max().item()
        assert diff < 1e-6, (name, diff)
    print("packed codes reproduce the model weights exactly")

    outs = [run_all(model, x) for _, x in images]
    e = errors(refs, outs)
    u = errors([refs[i] for i in user], [outs[i] for i in user])
    print(f"all 38: same MAE {e['same_mae']:.3f} worst {e['same_worst']:.3f} >8 {e['same_gt8']:.3f}% flips {e['flips']} | "
          f"user 14: same MAE {u['same_mae']:.3f} worst {u['same_worst']:.3f} >8 {u['same_gt8']:.3f}%")

    size = write_packed(BUILD / "ben3-w4.bin", model, packed)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, BUILD / "ben3-w4-deq.pt")
    print(f"wrote {BUILD / 'ben3-w4.bin'} ({size/1e6:.1f} MB) and ben3-w4-deq.pt")


if __name__ == "__main__":
    main()
