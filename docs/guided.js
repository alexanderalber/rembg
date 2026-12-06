/* guided.js: edge refinement for the upscaled alpha, as an optional step.
 *
 * The model returns alpha at 1024 x 1024 for a photo that is usually much larger,
 * so plain bilinear upscaling leaves a soft seam several pixels wide. The guided
 * filter (He, Sun, Tang 2013) fits, in every small window, a linear rule
 * alpha = a . RGB + b between the colours and the mask, and applies that rule to
 * the full-resolution photo. Where foreground and background differ in colour,
 * the edge then follows the photo instead of the coarse mask.
 *
 * This is the "fast guided filter" variant (He and Sun 2015): a and b are computed
 * on the model's own 1024 x 1024 grid (the squashed photo is the guide there) and
 * only interpolated to full resolution, so memory stays at a few planes of 1 Mpx
 * whatever the photo size.
 *
 * The result only replaces alpha in a band around the mask's own transitions. Away
 * from edges the filter has nothing to gain and would smear clean areas. Inside the
 * band it is clamped to the range the coarse mask spans within one grid cell around
 * the pixel: the filter may sharpen an edge, but it may not invent alpha where the
 * model saw none. Without that clamp, light background next to light foreground
 * (bright leaves against a white wall) got a halo several pixels wide.
 *
 * Plain script, no DOM: sets globalThis.RembgGuided. Used by index.html and by
 * tools/test_guided.mjs.
 */
(function () {
  'use strict';

  const DEFAULTS = { radius: 4, eps: 1e-4, band: 6 };

  // Separable box sum with radius r over ch interleaved channels, running sums in
  // double precision. Divided by the window size actually inside the image.
  function boxMean(src, w, h, ch, r, dst) {
    const tmp = new Float64Array(w * h * ch);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let c = 0; c < ch; c++) {
        let s = 0, lo = 0, hi = -1;
        for (let x = 0; x < w; x++) {
          const wl = Math.max(0, x - r), wh = Math.min(w - 1, x + r);
          while (hi < wh) { hi++; s += src[(row + hi) * ch + c]; }
          while (lo < wl) { s -= src[(row + lo) * ch + c]; lo++; }
          tmp[(row + x) * ch + c] = s / (wh - wl + 1);
        }
      }
    }
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < ch; c++) {
        let s = 0, lo = 0, hi = -1;
        for (let y = 0; y < h; y++) {
          const wl = Math.max(0, y - r), wh = Math.min(h - 1, y + r);
          while (hi < wh) { hi++; s += tmp[(hi * w + x) * ch + c]; }
          while (lo < wl) { s -= tmp[(lo * w + x) * ch + c]; lo++; }
          dst[(y * w + x) * ch + c] = s / (wh - wl + 1);
        }
      }
    }
    return dst;
  }

  function inv3sym(a, b, c, d, e, f, out) {
    const A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
    let det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-30) det = det < 0 ? -1e-30 : 1e-30;
    const k = 1 / det;
    out[0] = A * k; out[1] = B * k; out[2] = C * k;
    out[3] = (a * f - c * c) * k; out[4] = (b * c - a * e) * k; out[5] = (a * d - b * b) * k;
  }

  /* Coefficients on the low-resolution grid.
     guide: RGBA bytes (w*h*4), alpha: Float32Array (w*h) in 0..1.
     Returns { coef: Float32Array (w*h*4: aR, aG, aB, b, window-averaged), band, lo, hi: Float32Array (w*h) }. */
  function coefficients(guide, alpha, w, h, opts) {
    const o = Object.assign({}, DEFAULTS, opts || {});
    const n = w * h;
    const I = new Float32Array(n * 3);
    const II = new Float32Array(n * 6);
    const Ip = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const R = guide[4 * i] / 255, G = guide[4 * i + 1] / 255, B = guide[4 * i + 2] / 255, p = alpha[i];
      I[3 * i] = R; I[3 * i + 1] = G; I[3 * i + 2] = B;
      II[6 * i] = R * R; II[6 * i + 1] = R * G; II[6 * i + 2] = R * B;
      II[6 * i + 3] = G * G; II[6 * i + 4] = G * B; II[6 * i + 5] = B * B;
      Ip[3 * i] = R * p; Ip[3 * i + 1] = G * p; Ip[3 * i + 2] = B * p;
    }
    const r = o.radius;
    const mI = boxMean(I, w, h, 3, r, new Float32Array(n * 3));
    const mp = boxMean(alpha, w, h, 1, r, new Float32Array(n));
    const mII = boxMean(II, w, h, 6, r, II);   // in place is safe: boxMean reads src fully into tmp first per pass
    const mIp = boxMean(Ip, w, h, 3, r, Ip);

    const ab = new Float32Array(n * 4);
    const V = new Float64Array(6);
    const eps = o.eps;
    for (let i = 0; i < n; i++) {
      const t = 3 * i, s = 6 * i;
      const mR = mI[t], mG = mI[t + 1], mB = mI[t + 2], pm = mp[i];
      inv3sym(mII[s] - mR * mR + eps, mII[s + 1] - mR * mG, mII[s + 2] - mR * mB,
              mII[s + 3] - mG * mG + eps, mII[s + 4] - mG * mB, mII[s + 5] - mB * mB + eps, V);
      const cR = mIp[t] - mR * pm, cG = mIp[t + 1] - mG * pm, cB = mIp[t + 2] - mB * pm;
      const aR = V[0] * cR + V[1] * cG + V[2] * cB;
      const aG = V[1] * cR + V[3] * cG + V[4] * cB;
      const aB = V[2] * cR + V[4] * cG + V[5] * cB;
      ab[4 * i] = aR; ab[4 * i + 1] = aG; ab[4 * i + 2] = aB;
      ab[4 * i + 3] = pm - (aR * mR + aG * mG + aB * mB);
    }
    const coef = boxMean(ab, w, h, 4, r, new Float32Array(n * 4));

    // Band: pixels within o.band of a transition (soft alpha, or a 0/1 jump).
    const seed = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x, a = alpha[i];
        let s = a > 0.02 && a < 0.98;
        if (!s) {
          const fg = a >= 0.5;
          if ((x + 1 < w && (alpha[i + 1] >= 0.5) !== fg) || (y + 1 < h && (alpha[i + w] >= 0.5) !== fg)) s = true;
        }
        seed[i] = s ? 1 : 0;
      }
    }
    const near = boxMean(seed, w, h, 1, o.band, new Float32Array(n));
    const band = new Float32Array(n);
    for (let i = 0; i < n; i++) band[i] = near[i] > 0 ? 1 : 0;
    const { lo, hi } = minMax3(alpha, w, h);
    return { coef, band, lo, hi };
  }

  // Minimum and maximum over the 3 x 3 neighbourhood (separable).
  function minMax3(src, w, h) {
    const n = w * h;
    const tlo = new Float32Array(n), thi = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        let mn = src[i], mx = mn;
        if (x > 0) { const v = src[i - 1]; if (v < mn) mn = v; if (v > mx) mx = v; }
        if (x + 1 < w) { const v = src[i + 1]; if (v < mn) mn = v; if (v > mx) mx = v; }
        tlo[i] = mn; thi[i] = mx;
      }
    }
    const lo = new Float32Array(n), hi = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        let mn = tlo[i], mx = thi[i];
        if (y > 0) { if (tlo[i - w] < mn) mn = tlo[i - w]; if (thi[i - w] > mx) mx = thi[i - w]; }
        if (y + 1 < h) { if (tlo[i + w] < mn) mn = tlo[i + w]; if (thi[i + w] > mx) mx = thi[i + w]; }
        lo[i] = mn; hi[i] = mx;
      }
    }
    return { lo, hi };
  }

  /* Full-resolution alpha. rgba: the photo's RGBA bytes (W*H*4); alpha: the model's
     Float32 alpha (w*h); guide: the squashed photo at w x h (RGBA bytes).
     enabled=false gives the plain bilinear upscale, so both paths share the same
     interpolation. Returns Uint8ClampedArray (W*H). */
  function upscaleAlpha(rgba, W, H, alpha, guide, w, h, enabled, opts) {
    const out = new Uint8ClampedArray(W * H);
    const sx = w / W, sy = h / H;
    let coef = null, band = null, lo = null, hi = null;
    if (enabled) ({ coef, band, lo, hi } = coefficients(guide, alpha, w, h, opts));
    for (let Y = 0; Y < H; Y++) {
      let v = (Y + 0.5) * sy - 0.5;
      if (v < 0) v = 0; else if (v > h - 1) v = h - 1;
      const y0 = Math.floor(v), y1 = Math.min(h - 1, y0 + 1), fy = v - y0;
      for (let X = 0; X < W; X++) {
        let u = (X + 0.5) * sx - 0.5;
        if (u < 0) u = 0; else if (u > w - 1) u = w - 1;
        const x0 = Math.floor(u), x1 = Math.min(w - 1, x0 + 1), fx = u - x0;
        const i00 = y0 * w + x0, i01 = y0 * w + x1, i10 = y1 * w + x0, i11 = y1 * w + x1;
        const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
        let a = alpha[i00] * w00 + alpha[i01] * w01 + alpha[i10] * w10 + alpha[i11] * w11;
        if (enabled) {
          const bw = band[i00] * w00 + band[i01] * w01 + band[i10] * w10 + band[i11] * w11;
          if (bw > 0) {
            const P = 4 * (Y * W + X);
            let q = 0;
            for (let c = 0; c < 4; c++) {
              const k = coef[4 * i00 + c] * w00 + coef[4 * i01 + c] * w01 + coef[4 * i10 + c] * w10 + coef[4 * i11 + c] * w11;
              q += c < 3 ? k * (rgba[P + c] / 255) : k;
            }
            const qlo = lo[i00] * w00 + lo[i01] * w01 + lo[i10] * w10 + lo[i11] * w11;
            const qhi = hi[i00] * w00 + hi[i01] * w01 + hi[i10] * w10 + hi[i11] * w11;
            q = q < qlo ? qlo : q > qhi ? qhi : q;
            a = bw * q + (1 - bw) * a;
          }
        }
        out[Y * W + X] = Math.round(a * 255);
      }
    }
    return out;
  }

  globalThis.RembgGuided = { DEFAULTS, boxMean, coefficients, upscaleAlpha };
})();
