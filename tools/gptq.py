"""GPTQ weight quantization for BEN3, evaluated against naive rounding.

Calibration: the photos in dataset/ (unlabelled, only forward passes). Photos that are
test images or burst shots taken seconds next to a test image are excluded, so the
test numbers stay honest.

Procedure (standard GPTQ, sequential per stage): for each encoder block, collect the
input Hessian H = sum X^T X of its six linears on the already-quantized model, then
quantize those weights column by column, pushing each rounding error onto the columns
not yet quantized. The decoder is one stage (convs via unfolded patches, positions
subsampled). ConvTranspose layers and the patch embedding stay naive / unquantized as
in quant_sweep.py.

Zero arguments. Writes work/quant/gptq.md and work/quant/gptq_<variant>.pt (state dicts).
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, OUT, ROOT, SIZE, MEAN, STD, DPTSegmentation, load_images, quant_layers, fake_quant  # noqa: E402
from quant_sensitivity import run_all, errors  # noqa: E402

CALIB_DIR = ROOT / "dataset"
# Burst shots seconds away from a test photo (exact copies are dropped via hash):
# file names, one per line, in work/calib-exclude.txt (kept out of git with the photos).
_EXCL = WORK / "calib-exclude.txt"
NEAR_DUPLICATES = {l.strip() for l in _EXCL.read_text(encoding="utf-8").splitlines() if l.strip()} if _EXCL.exists() else set()
CONV_SAMPLES = 65536  # unfolded positions per image and conv layer
VARIANTS = [(4, 32), (5, 32), (4, 128)]


class Stop(Exception):
    pass


def load_calib():
    test_hashes = {hashlib.md5(p.read_bytes()).hexdigest() for p in (WORK / "images" / "user").iterdir()}
    out = []
    for p in sorted(CALIB_DIR.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"} or p.name in NEAR_DUPLICATES:
            continue
        if hashlib.md5(p.read_bytes()).hexdigest() in test_hashes:
            continue
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        out.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())  # uint8, normalized on use
    return out


def to_input(u8):
    return ((u8.float().div(255).unsqueeze(0) - MEAN) / STD).cuda()


def quant_col(w, scale, zp, qmax):
    return (torch.clamp(torch.round(w / scale) + zp, 0, qmax) - zp) * scale


def gptq(W, H, bits, group, blocksize=128, percdamp=0.01, codes_out=None):
    """W [out, in] fp32, H [in, in]. Asymmetric, groups of `group` input columns.

    Scales are rounded to fp16 so the result is exactly reproducible from the packed
    form. If codes_out is a dict, it receives codes [out, in] uint8, scale [out, groups]
    fp16 and zp [out, groups] uint8."""
    W = W.clone()
    n = W.shape[1]
    qmax = 2**bits - 1
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(n, device=H.device) * percdamp * torch.mean(torch.diag(H))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    codes = torch.zeros(W.shape, dtype=torch.uint8, device=W.device)
    scales, zps = [], []
    scale = zp = None
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                g = torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :group]
                lo = g.amin(1, keepdim=True)
                hi = g.amax(1, keepdim=True)
                scale = ((hi - lo) / qmax).clamp_min(1e-7).half().float()
                zp = torch.round(-lo / scale).clamp(0, qmax)
                scales.append(scale)
                zps.append(zp)
            w = W1[:, i:i + 1]
            c = torch.clamp(torch.round(w / scale) + zp, 0, qmax)
            codes[:, col:col + 1] = c.to(torch.uint8)
            q = (c - zp) * scale
            Q1[:, i:i + 1] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i:i + 1, i:]
            Err1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if codes_out is not None:
        codes_out.update(codes=codes.cpu(), scale=torch.cat(scales, 1).half().cpu(), zp=torch.cat(zps, 1).to(torch.uint8).cpu())
    return Q


def naive_codes(W, bits, group, codes_out=None):
    """Naive asymmetric block rounding of W [out, in] with fp16 scales, same packed form as gptq()."""
    out, n = W.shape
    qmax = 2**bits - 1
    Q = torch.empty_like(W)
    codes = torch.empty(W.shape, dtype=torch.uint8, device=W.device)
    scales, zps = [], []
    for c0 in range(0, n, group):
        g = W[:, c0:c0 + group]
        lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
        scale = ((hi - lo) / qmax).clamp_min(1e-7).half().float()
        zp = torch.round(-lo / scale).clamp(0, qmax)
        c = torch.clamp(torch.round(g / scale) + zp, 0, qmax)
        codes[:, c0:c0 + group] = c.to(torch.uint8)
        Q[:, c0:c0 + group] = (c - zp) * scale
        scales.append(scale)
        zps.append(zp)
    if codes_out is not None:
        codes_out.update(codes=codes.cpu(), scale=torch.cat(scales, 1).half().cpu(), zp=torch.cat(zps, 1).to(torch.uint8).cpu())
    return Q


def flat_weight(m):
    return m.weight.data.reshape(m.weight.shape[0], -1).float()


def hessian_hook(m, store, stop_after=False):
    def hook(mod, inp, _out):
        x = inp[0].detach().float()
        if isinstance(mod, nn.Linear):
            x = x.reshape(-1, x.shape[-1])
        else:
            x = F.unfold(x, mod.kernel_size, dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
            x = x[0].t()  # [positions, C*kh*kw]
            if x.shape[0] > CONV_SAMPLES:
                x = x[torch.randperm(x.shape[0], device=x.device)[:CONV_SAMPLES]]
        x = x * (1.0 / np.sqrt(x.shape[0]))  # per-image mean, keeps sums in range
        if mod not in store:
            store[mod] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
        store[mod] += x.t() @ x
        if stop_after:
            raise Stop
    return m.register_forward_hook(hook)


def quantize_gptq(model, calib, bits, group, packed=None):
    """packed: optional dict name -> {codes, scale, zp, transposed} for the shipped format."""
    layers = dict(quant_layers(model, "all"))
    stages = []
    for b in range(len(model.encoder.layer)):
        prefix = f"encoder.layer.{b}."
        stages.append([(n, m) for n, m in layers.items() if n.startswith(prefix)])
    stages.append([(n, m) for n, m in layers.items() if not n.startswith("encoder.")])
    for si, stage in enumerate(stages):
        t0 = time.time()
        store = {}
        hooks = []
        for n, m in stage:
            if isinstance(m, nn.ConvTranspose2d):
                continue
            hooks.append(hessian_hook(m, store))  # no early stop: exceptions break transformers 4.57 output capturing
        with torch.inference_mode():
            for u8 in calib:
                try:
                    model(to_input(u8))
                except Stop:
                    pass
        for h in hooks:
            h.remove()
        for n, m in stage:
            info = {} if packed is not None else None
            if isinstance(m, nn.ConvTranspose2d):  # weight [in, out, kh, kw]: group along in*kh*kw per out channel
                wt = m.weight.data.transpose(0, 1).contiguous()
                Q = naive_codes(wt.reshape(wt.shape[0], -1).float(), bits, group, info)
                m.weight.data = Q.reshape(wt.shape).transpose(0, 1).contiguous().to(m.weight.dtype)
            elif m not in store:  # never called (refinenet4.resConfUnit1 has no second input)
                Q = naive_codes(flat_weight(m), bits, group, info)
                m.weight.data = Q.reshape(m.weight.shape).to(m.weight.dtype)
            else:
                H = store.pop(m) / len(calib)
                Q = gptq(flat_weight(m), H, bits, group, codes_out=info)
                m.weight.data = Q.reshape(m.weight.shape).to(m.weight.dtype)
                del H
            if packed is not None:
                info["transposed"] = isinstance(m, nn.ConvTranspose2d)
                packed[n + ".weight"] = info
        torch.cuda.empty_cache()
        print(f"    stage {si} ({len(stage)} layers) {time.time()-t0:.0f}s", flush=True)
    return model


def naive(model, bits, group):
    for _, m in quant_layers(model, "all"):
        w = m.weight.data
        if isinstance(m, nn.ConvTranspose2d):
            m.weight.data = fake_quant(w.transpose(0, 1), bits, group, True).transpose(0, 1).contiguous()
        else:
            m.weight.data = fake_quant(w, bits, group, True)
    return model


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sd = torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True)

    def fresh():
        m = DPTSegmentation().eval()
        m.load_state_dict(sd)
        return m.float().cuda()

    calib = load_calib()
    print(f"{len(calib)} calibration images")
    images = load_images()
    user = [i for i, (n, _) in enumerate(images) if n.startswith("user/")]
    ref_model = fresh()
    refs = [run_all(ref_model, x) for _, x in images]
    del ref_model

    lines = ["| variant | all: same-head MAE | worst | % px >8 | selected MAE | flips | user photos: same-head MAE | worst | % px >8 |",
             "|---|---|---|---|---|---|---|---|---|"]

    def report(label, model):
        outs = [run_all(model, x) for _, x in images]
        e = errors(refs, outs)
        u = errors([refs[i] for i in user], [outs[i] for i in user])
        line = (f"| {label} | {e['same_mae']:.3f} | {e['same_worst']:.3f} | {e['same_gt8']:.3f} | {e['sel_mae']:.3f} | "
                f"{e['flips']} | {u['same_mae']:.3f} | {u['same_worst']:.3f} | {u['same_gt8']:.3f} |")
        print(line, flush=True)
        lines.append(line)

    report("naive w8 g128 (accepted)", naive(fresh(), 8, 128))
    for bits, group in VARIANTS:
        report(f"naive w{bits} g{group}", naive(fresh(), bits, group))
        t0 = time.time()
        m = quantize_gptq(fresh(), calib, bits, group)
        print(f"  gptq w{bits} g{group} took {time.time()-t0:.0f}s")
        report(f"GPTQ w{bits} g{group}", m)
        torch.save({k: v.half() for k, v in m.state_dict().items()}, OUT / f"gptq_w{bits}_g{group}.pt")
        del m
        torch.cuda.empty_cache()
        (OUT / "gptq.md").write_text(
            f"GPTQ vs naive, calibration {len(calib)} photos from dataset/, test 38 images (14 user photos).\n"
            "Errors vs fp32 alpha, 0..255 scale.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
