"""Quantization sweep for BEN3: how far can the weights go before the alpha mask suffers?

Runs the fp32 PyTorch model as reference, then fake-quantizes the weights
(quantize, dequantize, run in fp32) for a grid of bit widths, group sizes and scopes,
plus fp16 compute. Every variant is compared to the fp32 alpha at 1024x1024.

Weight-only fake quantization measures exactly what a "ship quantized weights,
dequantize at load time" scheme costs, independent of which ONNX ops exist.

Zero arguments: uses work/hf/ben3.pth and all images under work/images,
writes work/quant/results.csv and work/quant/summary.md.
"""
from __future__ import annotations

import csv
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
sys.path.insert(0, str(WORK / "hf"))
from ben3 import DPTSegmentation  # noqa: E402

OUT = WORK / "quant"
SIZE = 1024
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_images():
    files = sorted(p for p in (WORK / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    out = []
    for p in files:
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        out.append((p.parent.name + "/" + p.name, (t - MEAN) / STD))
    return out


@torch.inference_mode()
def run(model, x, dtype=torch.float32):
    masks, aux = model(x.to("cuda", dtype))
    masks = torch.sigmoid(masks.float())
    idx = int(aux.float().argmax(dim=1)[0])
    return masks[0, idx].cpu(), idx


def quant_layers(model, scope):
    """Linear/Conv weights that would be quantized. Patch embedding stays full precision."""
    layers = []
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            continue
        if "embeddings" in name:
            continue
        enc = name.startswith("encoder.")
        if scope == "all" or (scope == "enc" and enc) or (scope == "dec" and not enc):
            layers.append((name, m))
    return layers


def fake_quant(w, bits, group, asym):
    """Block quantization along the input dimension (like ORT MatMulNBits).

    w is [out, in, ...]; for ConvTranspose2d the caller passes the transposed view.
    group=0 means one scale per output channel.
    """
    shape = w.shape
    w2 = w.reshape(shape[0], -1)
    n = w2.shape[1]
    g = n if group == 0 else group
    pad = (-n) % g
    if pad:
        w2 = torch.cat([w2, w2.new_zeros(shape[0], pad)], 1)
    blocks = w2.reshape(shape[0], -1, g)
    if asym:
        lo = blocks.amin(-1, keepdim=True)
        hi = blocks.amax(-1, keepdim=True)
        qmax = 2**bits - 1
        scale = ((hi - lo) / qmax).clamp_min(1e-12)
        zp = torch.round(-lo / scale).clamp(0, qmax)
        q = torch.clamp(torch.round(blocks / scale) + zp, 0, qmax)
        deq = (q - zp) * scale
    else:
        qmax = 2 ** (bits - 1) - 1
        scale = (blocks.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
        deq = torch.clamp(torch.round(blocks / scale), -qmax - 1, qmax) * scale
    deq = deq.reshape(shape[0], -1)[:, :n]
    return deq.reshape(shape)


def quantize_model(base, scope, bits, group, asym):
    model = copy.deepcopy(base)
    with torch.no_grad():
        for _, m in quant_layers(model, scope):
            w = m.weight.data
            if isinstance(m, nn.ConvTranspose2d):  # weight is [in, out, kh, kw]
                m.weight.data = fake_quant(w.transpose(0, 1), bits, group, asym).transpose(0, 1).contiguous()
            else:
                m.weight.data = fake_quant(w, bits, group, asym)
    return model


def size_mb(base, scope, bits, group, asym):
    """Download size estimate: quantized weights + fp16 scales (+ zero points), rest fp16."""
    q_ids = {id(m.weight) for _, m in quant_layers(base, scope)}
    total_bits = 0.0
    for p in base.parameters():
        if id(p) in q_ids:
            n = p.numel()
            g = (n // p.shape[0]) if group == 0 else group
            total_bits += n * bits + (n / g) * (16 + (bits if asym else 0))
        else:
            total_bits += p.numel() * 16
    for b in base.buffers():
        total_bits += b.numel() * 16
    return total_bits / 8 / 1e6


def compare(ref, ref_idx, out, idx):
    d = (out - ref).abs()
    ra, oa = ref > 0.5, out > 0.5
    inter = (ra & oa).sum().item()
    union = (ra | oa).sum().item()
    return {
        "mae255": d.mean().item() * 255,
        "p999_255": torch.quantile(d.flatten()[::7], 0.999).item() * 255,
        "max255": d.max().item() * 255,
        "pct_gt8": (d > 8 / 255).float().mean().item() * 100,
        "iou_loss": (1 - inter / union) * 100 if union else 0.0,
        "head_flip": int(idx != ref_idx),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    base = DPTSegmentation().eval()
    sd = torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True)
    base.load_state_dict(sd, strict=True)
    base = base.float().cuda()
    n_enc = sum(m.weight.numel() for _, m in quant_layers(base, "enc"))
    n_dec = sum(m.weight.numel() for _, m in quant_layers(base, "dec"))
    n_all = sum(p.numel() for p in base.parameters())
    print(f"params total {n_all/1e6:.1f}M, quantizable enc {n_enc/1e6:.1f}M, dec {n_dec/1e6:.1f}M")

    images = load_images()
    print(f"{len(images)} images")
    t0 = time.time()
    refs = [run(base, x) for _, x in images]
    print(f"reference done in {time.time()-t0:.1f}s")
    torch.save({"names": [n for n, _ in images], "alpha": [r[0].half() for r in refs], "idx": [r[1] for r in refs]}, OUT / "ref.pt")

    variants = [("fp16 autocast", None)]
    variants.append(("fp16 full", None))
    for scope in ("all", "enc", "dec"):
        for bits in (8, 6, 5, 4, 3):
            for group in (0, 128, 32):
                for asym in (True, False):
                    if scope != "all" and bits not in (4, 3):
                        continue
                    if scope != "all" and not asym:
                        continue
                    if bits >= 6 and group == 32:
                        continue
                    variants.append((f"w{bits} g{group or 'ch'} {'asym' if asym else 'sym'} {scope}", (scope, bits, group, asym)))

    rows = []
    for label, q in variants:
        t0 = time.time()
        if label == "fp16 autocast":
            model, dtype, mb = base, None, n_all * 2 / 1e6
        elif label == "fp16 full":
            model, dtype, mb = copy.deepcopy(base).half(), torch.float16, n_all * 2 / 1e6
        else:
            model, dtype, mb = quantize_model(base, *q), torch.float32, size_mb(base, *q)
        per = []
        for (name, x), (ref, ref_idx) in zip(images, refs):
            if dtype is None:
                with torch.autocast("cuda", dtype=torch.float16):
                    out, idx = run(model, x)
            else:
                out, idx = run(model, x, dtype)
            per.append((name, compare(ref, ref_idx, out, idx)))
        if model is not base:
            del model
            torch.cuda.empty_cache()
        keys = per[0][1].keys()
        mean = {k: float(np.mean([p[1][k] for p in per])) for k in keys}
        worst_name, worst = max(per, key=lambda p: p[1]["mae255"])
        row = {"variant": label, "size_mb": round(mb, 1), **{f"mean_{k}": round(v, 4) for k, v in mean.items()},
               "worst_mae255": round(worst["mae255"], 4), "worst_pct_gt8": round(worst["pct_gt8"], 4),
               "worst_iou_loss": round(max(p[1]["iou_loss"] for p in per), 4), "worst_image": worst_name,
               "head_flips": sum(p[1]["head_flip"] for p in per)}
        rows.append(row)
        print(f"{label:28s} {mb:6.1f}MB  mae {mean['mae255']:.3f}  >8 {mean['pct_gt8']:.3f}%  "
              f"iou-loss {mean['iou_loss']:.3f}%  worst mae {worst['mae255']:.3f}  flips {row['head_flips']}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "summary.md", "w", encoding="utf-8") as f:
        f.write(f"BEN3 weight quantization vs fp32 reference, {len(images)} images at {SIZE}px. "
                "Alpha differences on a 0..255 scale.\n\n")
        f.write("| variant | MB | mean MAE | mean % px >8 | mean IoU loss % | worst MAE | worst % >8 | worst IoU loss % | head flips |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['variant']} | {r['size_mb']} | {r['mean_mae255']:.3f} | {r['mean_pct_gt8']:.3f} | "
                    f"{r['mean_iou_loss']:.3f} | {r['worst_mae255']:.3f} | {r['worst_pct_gt8']:.3f} | "
                    f"{r['worst_iou_loss']:.3f} | {r['head_flips']} |\n")
    print(f"wrote {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
