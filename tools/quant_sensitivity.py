"""Per-layer sensitivity of BEN3 to weight quantization, then mixed-precision candidates.

Step 1: quantize one layer at a time (w4 g32 asym), measure the alpha error on a subset.
        Error is measured on the same head the fp32 reference picked, so a head flip
        between two near-identical candidates does not count as damage.
Step 2: keep the k most sensitive layers at higher precision, quantize the rest,
        evaluate on all images (same-head error and selected-mask error).

"Kept" layers stay at full precision here; shipping them as fp16 costs a negligible
error (see the fp16 rows of quant_sweep.py). Zero arguments, recomputes the fp32
reference itself. Writes work/quant/sensitivity.csv and work/quant/mixed.md.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, OUT, DPTSegmentation, load_images, quant_layers, fake_quant  # noqa: E402


@torch.inference_mode()
def run_all(model, x):
    masks, aux = model(x.cuda())
    return torch.sigmoid(masks.float())[0].cpu(), int(aux.argmax(1)[0])


def set_quant(m, orig, bits, group, asym=True):
    if bits >= 16:
        m.weight.data = orig.clone()
    elif isinstance(m, nn.ConvTranspose2d):
        m.weight.data = fake_quant(orig.transpose(0, 1), bits, group, asym).transpose(0, 1).contiguous()
    else:
        m.weight.data = fake_quant(orig, bits, group, asym)


def errors(refs, outs):
    same, sel, flips, gt8 = [], [], 0, []
    for (rm, ri), (om, oi) in zip(refs, outs):
        d_same = (om[ri] - rm[ri]).abs()
        same.append(d_same.mean().item() * 255)
        gt8.append((d_same > 8 / 255).float().mean().item() * 100)
        sel.append((om[oi] - rm[ri]).abs().mean().item() * 255)
        flips += oi != ri
    return {"same_mae": float(np.mean(same)), "same_worst": float(np.max(same)), "same_gt8": float(np.mean(gt8)),
            "sel_mae": float(np.mean(sel)), "sel_worst": float(np.max(sel)), "flips": flips}


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = DPTSegmentation().eval()
    model.load_state_dict(torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True))
    model = model.float().cuda()
    layers = quant_layers(model, "all")
    origs = {n: m.weight.data.clone() for n, m in layers}

    images = load_images()
    refs = [run_all(model, x) for _, x in images]
    head_gap = [min((r[0][r[1]] - r[0][j]).abs().mean().item() * 255 for j in range(3) if j != r[1]) for r in refs]
    print(f"reference: mean MAE between chosen head and closest other head {np.mean(head_gap):.2f}, min {np.min(head_gap):.2f}")
    sub = list(range(0, len(images), 3))

    rows = []
    t0 = time.time()
    for name, m in layers:
        set_quant(m, origs[name], 4, 32)
        outs = [run_all(model, images[i][1]) for i in sub]
        e = errors([refs[i] for i in sub], outs)
        set_quant(m, origs[name], 16, 0)
        rows.append({"layer": name, "params": m.weight.numel(), **e})
    print(f"sensitivity scan {len(layers)} layers in {time.time()-t0:.0f}s")
    rows.sort(key=lambda r: -r["same_mae"])
    with open(OUT / "sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows[:20]:
        print(f"  {r['layer']:55s} {r['params']/1e6:5.2f}M  same-head MAE {r['same_mae']:.3f}  worst {r['same_worst']:.3f}")

    order = [r["layer"] for r in rows]
    by_name = dict(layers)
    total = sum(p.numel() for p in model.parameters())

    def evaluate(label, plan):
        bits_total = 0.0
        q_params = 0
        for name, m in layers:
            bits, group = plan(name)
            set_quant(m, origs[name], bits, group)
            n = m.weight.numel()
            q_params += n
            bits_total += n * 16 if bits >= 16 else n * bits + n / group * (16 + bits)
        bits_total += (total - q_params) * 16
        outs = [run_all(model, x) for _, x in images]
        e = errors(refs, outs)
        mb = bits_total / 8 / 1e6
        print(f"{label:40s} {mb:6.1f}MB  same MAE {e['same_mae']:.3f} worst {e['same_worst']:.3f} >8 {e['same_gt8']:.3f}%  "
              f"sel MAE {e['sel_mae']:.3f} worst {e['sel_worst']:.3f} flips {e['flips']}", flush=True)
        return {"variant": label, "mb": round(mb, 1), **e}

    results = [evaluate("fp32 weights (sanity)", lambda n: (16, 0))]
    for base_bits, group in ((8, 128), (6, 64), (5, 32), (4, 32)):
        for k in (0, 4, 8, 16, 32):
            keep = set(order[:k])
            results.append(evaluate(f"w{base_bits} g{group}, top{k} kept fp16",
                                    lambda n, keep=keep, b=base_bits, g=group: (16, 0) if n in keep else (b, g)))
        if base_bits <= 5:
            for k in (8, 16, 32):
                keep = set(order[:k])
                results.append(evaluate(f"w{base_bits} g{group}, top{k} at w8 g128",
                                        lambda n, keep=keep, b=base_bits, g=group: (8, 128) if n in keep else (b, g)))

    with open(OUT / "mixed.md", "w", encoding="utf-8") as f:
        f.write("| variant | MB | same-head MAE | worst | % px >8 | selected MAE | worst | head flips |\n|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['variant']} | {r['mb']} | {r['same_mae']:.3f} | {r['same_worst']:.3f} | {r['same_gt8']:.3f} | "
                    f"{r['sel_mae']:.3f} | {r['sel_worst']:.3f} | {r['flips']} |\n")
    print(f"wrote {OUT / 'mixed.md'}")


if __name__ == "__main__":
    main()
