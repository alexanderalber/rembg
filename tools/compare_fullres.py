"""Full-resolution cutouts of the user's photos, fp32 vs 8-bit weights (g128 asym),
each composited on black and on white, plus a flip viewer (compare.html).

Postprocessing as in BEN3: alpha at 1024, bilinear up to the original size, 8-bit.
Zero arguments: 8-bit naive, output to work/fullres/. Optional argument: name of a GPTQ
state dict in work/quant (e.g. gptq_w4_g128), output to work/fullres_<name>/.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_sweep import WORK, DPTSegmentation, quantize_model, MEAN, STD, SIZE  # noqa: E402
import cv2  # noqa: E402

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "w8"
OUT = WORK / ("fullres" if VARIANT == "w8" else f"fullres_{VARIANT}")


@torch.inference_mode()
def alpha_fullres(model, rgb):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
    x = (torch.from_numpy(small).permute(2, 0, 1).float().div(255).unsqueeze(0) - MEAN) / STD
    masks, aux = model(x.cuda())
    a = torch.sigmoid(masks.float())[:, int(aux.argmax(1)[0])].unsqueeze(1)
    a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
    return a[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()


def composite(rgb, alpha, bg):
    a = alpha.astype(np.float32)[..., None] / 255
    return (rgb.astype(np.float32) * a + bg * (1 - a)).round().astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = DPTSegmentation().eval()
    base.load_state_dict(torch.load(WORK / "hf" / "ben3.pth", map_location="cpu", weights_only=True))
    base = base.float().cuda()
    if VARIANT == "w8":
        q = quantize_model(base, "all", 8, 128, True)
    else:
        q = DPTSegmentation().eval()
        q.load_state_dict({k: v.float() for k, v in torch.load(WORK / "quant" / f"{VARIANT}.pt", weights_only=True).items()})
        q = q.float().cuda()
    models = {"fp32": base, VARIANT: q}

    photos = sorted(p for p in (WORK / "images" / "user").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    entries = []
    for i, p in enumerate(photos):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        stem = f"{i:02d}"
        alphas = {k: alpha_fullres(m, rgb) for k, m in models.items()}
        d_alpha = np.abs(alphas["fp32"].astype(int) - alphas[VARIANT].astype(int))
        stats = []
        for bg_name, bg in (("black", 0.0), ("white", 255.0)):
            comps = {k: composite(rgb, a, bg) for k, a in alphas.items()}
            for k, c in comps.items():
                Image.fromarray(c).save(OUT / f"{stem}_{bg_name}_{k}.png", compress_level=1)
            d = np.abs(comps["fp32"].astype(int) - comps[VARIANT].astype(int)).max(-1)
            stats.append(f"{bg_name}: max {d.max()}, px >=2: {(d >= 2).mean()*100:.3f} %, >=8: {(d >= 8).mean()*100:.3f} %")
        line = (f"{stem} {p.name} {rgb.shape[1]}x{rgb.shape[0]}  alpha max diff {d_alpha.max()}, "
                f">=2: {(d_alpha >= 2).mean()*100:.3f} %, >=8: {(d_alpha >= 8).mean()*100:.3f} % | " + " | ".join(stats))
        print(line, flush=True)
        entries.append((stem, p.name, line))

    rows = "\n".join(
        f'<option value="{s}">{html.escape(s + " " + n)}</option>' for s, n, _ in entries)
    stats = "\n".join(f'"{s}": {html.escape(l)!r},' for s, _, l in entries)
    (OUT / "compare.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>BEN3 fp32 vs {VARIANT}</title>
<style>body{{margin:0;background:#777;font:14px sans-serif;color:#fff}}#bar{{position:fixed;top:0;left:0;right:0;padding:6px;background:#222c;z-index:1}}
img{{display:block;max-width:100vw;max-height:100vh;margin:auto}}img.full{{max-width:none;max-height:none}}#lbl{{font-weight:bold;font-size:18px;margin-left:12px}}</style>
<div id="bar"><select id="sel">{rows}</select>
<button id="bg">Hintergrund wechseln (B)</button> <button id="fl">fp32 / {VARIANT} (Leertaste)</button>
<button id="zm">100 % / einpassen (Z)</button> <span id="lbl"></span><div id="st"></div></div>
<img id="im">
<script>
const S={{{stats}}};let bg="black",v="fp32";const im=document.getElementById("im"),sel=document.getElementById("sel");
function show(){{im.src=sel.value+"_"+bg+"_"+v+".png";document.getElementById("lbl").textContent=v+" auf "+bg;document.getElementById("st").textContent=S[sel.value]}}
document.getElementById("bg").onclick=()=>{{bg=bg=="black"?"white":"black";show()}};
document.getElementById("fl").onclick=()=>{{v=v=="fp32"?"{VARIANT}":"fp32";show()}};
document.getElementById("zm").onclick=()=>im.classList.toggle("full");
sel.onchange=show;
addEventListener("keydown",e=>{{if(e.key==" "){{e.preventDefault();v=v=="fp32"?"{VARIANT}":"fp32";show()}}if(e.key=="b")document.getElementById("bg").click();if(e.key=="z")im.classList.toggle("full");
if(e.key=="ArrowRight"||e.key=="ArrowLeft"){{sel.selectedIndex=Math.max(0,Math.min(sel.length-1,sel.selectedIndex+(e.key=="ArrowRight"?1:-1)));show()}}}});
show();
</script>
""", encoding="utf-8")
    print(f"open {OUT / 'compare.html'}")


if __name__ == "__main__":
    main()
