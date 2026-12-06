"""Visual check of quantization damage: for the images hurt most by w8, show
fp32 alpha, variant alphas and amplified differences side by side.

Zero arguments. Writes work/quant/visual_*.png (one sheet per image).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, OUT, DPTSegmentation, load_images, quantize_model  # noqa: E402

VARIANTS = [("w8 g128", ("all", 8, 128, True)), ("w6 g64", ("all", 6, 64, True)), ("w4 g32", ("all", 4, 32, True))]
N_SHOW = 5
TILE = 384


@torch.inference_mode()
def alpha(model, x):
    masks, aux = model(x.cuda())
    return torch.sigmoid(masks.float())[0, int(aux.argmax(1)[0])].cpu().numpy()


def tile(img, label):
    img = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)
    cv2.putText(img, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = DPTSegmentation().eval()
    base.load_state_dict(torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True))
    base = base.float().cuda()
    images = load_images()
    refs = [alpha(base, x) for _, x in images]
    outs = {}
    for label, q in VARIANTS:
        m = quantize_model(base, *q)
        outs[label] = [alpha(m, x) for _, x in images]
        del m
        torch.cuda.empty_cache()
    w8 = outs["w8 g128"]
    order = np.argsort([-np.abs(a - r).mean() for a, r in zip(w8, refs)])
    for rank, i in enumerate(order[:N_SHOW]):
        name, x = images[i]
        rgb = (x * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        rgb = (rgb[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
        row1 = [tile(rgb, "input"), tile(cv2.cvtColor((refs[i] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), "fp32")]
        row2 = [tile(np.zeros_like(rgb), ""), tile(np.zeros_like(rgb), "diff x10 below")]
        for label, _ in VARIANTS:
            a = outs[label][i]
            row1.append(tile(cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), label))
            d = np.clip(np.abs(a - refs[i]) * 10 * 255, 0, 255).astype(np.uint8)
            row2.append(tile(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), f"{label} MAE {np.abs(a-refs[i]).mean()*255:.2f}"))
        sheet = np.vstack([np.hstack(row1), np.hstack(row2)])
        path = OUT / f"visual_{rank}.png"
        cv2.imencode(".png", sheet)[1].tofile(str(path))
        print(path, name)


if __name__ == "__main__":
    main()
