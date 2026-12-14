/*
 * Emmanuel Dashboard for Pecan Thinning: image analysis in the browser.
 *
 * Same method as the pecan canopy notebook:
 *   1. colour + multi-scale texture features;
 *   2. training pixels harvested from the image itself (canopy, ground
 *      vegetation, soil / road, shadow) and a classifier for P(canopy);
 *   3. with an elevation file (DSM): canopy height = DSM - terrain; only
 *      canopy at least 1 m tall is a tree (grass and weeds go), crown edges
 *      from the image;
 *   4. clear cast shadow trimmed from the crown edges (gentle);
 *   5. crowns split by a marker-controlled watershed (treetops from the DSM,
 *      or crown centres with the image only);
 *   6. planting grid measured from the treetops; grid position of every
 *      crown; one crown per planting position (a crown is never cut in two);
 *   7. young (replanted) trees: a small, round, sunlit crown as green as the
 *      pecan leaves, standing on an EMPTY planting position on bare ground,
 *      becomes a crown (flag YOUNG_TREE) although it is under 2 m² / 1 m;
 *      then every empty position of the 40 x 20 ft grid is searched for a
 *      sapling (an island of leaves on the tree strip), counted only when
 *      the measured grid matches the design and the same search finds far
 *      fewer lone spots halfway between positions (planted saplings, not
 *      weeds); a run of young trees halfway between positions is a row
 *      planted half a spacing off and is counted too; then, where the
 *      original image is given (opts.chip), the positions still empty are
 *      looked at in full resolution: a young crown of at least 0.3 m² with
 *      its own dark tree shadow beside it (weeds and grass lie flat);
 *   8. EVEN / ODD diagonals as wavy lines through the crowns, one unbroken
 *      line per diagonal (also across white areas), ending in the direction
 *      of the diagonal, never crossing each other, keeping off canopy of the
 *      other colour wherever there is a free path; along every row
 *      neighbouring crowns always alternate (1 blue, 2 red ...), also across
 *      a missing tree.
 * Input: RGBA pixels on a square grid of `pixel` metres (north up), and
 * optionally `surface`: DSM elevation on the same grid (NaN = no data).
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ rasters
  function boxesForGauss(sigma, n = 3) {
    const ideal = Math.sqrt((12 * sigma * sigma) / n + 1);
    let wl = Math.floor(ideal);
    if (wl % 2 === 0) wl--;
    const wu = wl + 2;
    const m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
    const sizes = [];
    for (let i = 0; i < n; i++) sizes.push(i < m ? wl : wu);
    return sizes;
  }

  function boxPass(src, dst, w, h, r, horizontal) {
    if (r <= 0) { dst.set(src); return; }
    const norm = 1 / (2 * r + 1);
    if (horizontal) {
      for (let y = 0; y < h; y++) {
        const o = y * w;
        let acc = 0;
        for (let k = -r; k <= r; k++) acc += src[o + Math.min(w - 1, Math.max(0, k))];
        for (let x = 0; x < w; x++) {
          dst[o + x] = acc * norm;
          acc += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
        }
      }
    } else {
      const acc = new Float64Array(w);
      for (let k = -r; k <= r; k++) {
        const o = Math.min(h - 1, Math.max(0, k)) * w;
        for (let x = 0; x < w; x++) acc[x] += src[o + x];
      }
      for (let y = 0; y < h; y++) {
        const o = y * w;
        const add = Math.min(h - 1, y + r + 1) * w, sub = Math.max(0, y - r) * w;
        for (let x = 0; x < w; x++) {
          dst[o + x] = acc[x] * norm;
          acc[x] += src[add + x] - src[sub + x];
        }
      }
    }
  }

  function gauss(src, w, h, sigma) {
    const out = Float32Array.from(src);
    if (!(sigma >= 0.35)) return out;
    const tmp = new Float32Array(src.length);
    for (const size of boxesForGauss(sigma)) {
      const r = (size - 1) >> 1;
      boxPass(out, tmp, w, h, r, true);
      boxPass(tmp, out, w, h, r, false);
    }
    return out;
  }

  function maskedGauss(values, weight, w, h, sigma, weightBlur) {
    const n = values.length;
    const prod = new Float32Array(n);
    for (let i = 0; i < n; i++) prod[i] = values[i] * weight[i];
    const num = gauss(prod, w, h, sigma);
    const den = weightBlur || gauss(weight, w, h, sigma);
    for (let i = 0; i < n; i++) num[i] = den[i] > 1e-6 ? num[i] / den[i] : 0;
    return num;
  }

  // Exact Euclidean distance (pixels) from each pixel with mask=1 to the
  // nearest pixel with mask=0 (Felzenszwalb & Huttenlocher).
  function edt(mask, w, h) {
    const INF = 1e20;
    const g = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) g[i] = mask[i] ? INF : 0;
    const n = Math.max(w, h);
    const f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
    const pass = (len) => {
      let k = 0;
      v[0] = 0; z[0] = -INF; z[1] = INF;
      for (let q = 1; q < len; q++) {
        let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        while (s <= z[k]) { k--; s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
        k++; v[k] = q; z[k] = s; z[k + 1] = INF;
      }
      k = 0;
      for (let q = 0; q < len; q++) {
        while (z[k + 1] < q) k++;
        d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
      }
    };
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) f[y] = g[y * w + x];
      pass(h);
      for (let y = 0; y < h; y++) g[y * w + x] = d[y];
    }
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const o = y * w;
      for (let x = 0; x < w; x++) f[x] = g[o + x];
      pass(w);
      for (let x = 0; x < w; x++) out[o + x] = Math.sqrt(d[x]);
    }
    return out;
  }

  const not = (m) => { const o = new Uint8Array(m.length); for (let i = 0; i < m.length; i++) o[i] = m[i] ? 0 : 1; return o; };
  function erode(mask, w, h, r) {
    if (r < 0.5) return Uint8Array.from(mask);
    const d = edt(mask, w, h), o = new Uint8Array(mask.length);
    for (let i = 0; i < o.length; i++) o[i] = mask[i] && d[i] > r ? 1 : 0;
    return o;
  }
  function dilate(mask, w, h, r) {
    if (r < 0.5) return Uint8Array.from(mask);
    const d = edt(not(mask), w, h), o = new Uint8Array(mask.length);
    for (let i = 0; i < o.length; i++) o[i] = mask[i] || d[i] <= r ? 1 : 0;
    return o;
  }
  const opening = (m, w, h, r) => dilate(erode(m, w, h, r), w, h, r);
  const closing = (m, w, h, r) => erode(dilate(m, w, h, r), w, h, r);

  // 3 x 3 median (edges: the cell itself).
  function median3(src, w, h) {
    const out = Float32Array.from(src), v = new Float32Array(9);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      let k = 0;
      for (let dy = -1; dy <= 1; dy++) { const o = (y + dy) * w + x; v[k++] = src[o - 1]; v[k++] = src[o]; v[k++] = src[o + 1]; }
      // (insertion sort of 9 values)
      for (let a = 1; a < 9; a++) { const t = v[a]; let b = a - 1; while (b >= 0 && v[b] > t) { v[b + 1] = v[b]; b--; } v[b + 1] = t; }
      out[y * w + x] = v[4];
    }
    return out;
  }

  // Inverse and log-determinant of a symmetric positive-definite k x k matrix
  // (Cholesky); null when it is not positive definite.
  function invertSym(C, k) {
    const L = new Float64Array(k * k);
    for (let a = 0; a < k; a++) for (let b = 0; b <= a; b++) {
      let s = C[a * k + b];
      for (let j = 0; j < b; j++) s -= L[a * k + j] * L[b * k + j];
      if (a === b) { if (!(s > 0)) return null; L[a * k + a] = Math.sqrt(s); } else L[a * k + b] = s / L[b * k + b];
    }
    let logdet = 0;
    for (let a = 0; a < k; a++) logdet += 2 * Math.log(L[a * k + a]);
    const inv = new Float64Array(k * k);
    for (let c = 0; c < k; c++) {
      const e = new Float64Array(k); e[c] = 1;
      const z = new Float64Array(k);
      for (let a = 0; a < k; a++) { let s = e[a]; for (let j = 0; j < a; j++) s -= L[a * k + j] * z[j]; z[a] = s / L[a * k + a]; }
      for (let a = k - 1; a >= 0; a--) { let s = z[a]; for (let j = a + 1; j < k; j++) s -= L[j * k + a] * inv[j * k + c]; inv[a * k + c] = s / L[a * k + a]; }
    }
    return { inv, logdet };
  }

  // 4-connected components. Returns { labels: Int32Array, count }.
  function label(mask, w, h) {
    const labels = new Int32Array(w * h);
    const parent = [0];
    const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!mask[i]) continue;
        const up = y ? labels[i - w] : 0, left = x ? labels[i - 1] : 0;
        if (!up && !left) { parent.push(parent.length); labels[i] = parent.length - 1; }
        else if (up && left) {
          const a = find(up), b = find(left);
          labels[i] = Math.min(a, b);
          if (a !== b) parent[Math.max(a, b)] = Math.min(a, b);
        } else labels[i] = up || left;
      }
    }
    const remap = new Int32Array(parent.length);
    let count = 0;
    for (let k = 1; k < parent.length; k++) { const r = find(k); if (!remap[r]) remap[r] = ++count; remap[k] = remap[r]; }
    for (let i = 0; i < labels.length; i++) if (labels[i]) labels[i] = remap[labels[i]];
    return { labels, count };
  }

  function dropSmall(mask, w, h, minPixels) {
    const { labels, count } = label(mask, w, h);
    const size = new Int32Array(count + 1);
    for (let i = 0; i < labels.length; i++) size[labels[i]]++;
    const o = new Uint8Array(mask.length);
    for (let i = 0; i < o.length; i++) o[i] = labels[i] && size[labels[i]] >= minPixels ? 1 : 0;
    return o;
  }

  // Holes of the mask smaller than maxPixels are filled.
  function fillSmallHoles(mask, w, h, maxPixels) {
    const { labels, count } = label(not(mask), w, h);
    const size = new Int32Array(count + 1), edge = new Uint8Array(count + 1);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const l = labels[y * w + x];
      if (!l) continue;
      size[l]++;
      if (!x || !y || x === w - 1 || y === h - 1) edge[l] = 1;
    }
    const o = Uint8Array.from(mask);
    for (let i = 0; i < o.length; i++) { const l = labels[i]; if (l && !edge[l] && size[l] < maxPixels) o[i] = 1; }
    return o;
  }

  function sample(values, every, test) {
    const out = [];
    for (let i = 0; i < values.length; i += every) if (!test || test(i)) out.push(values[i]);
    return out;
  }
  function percentile(list, p) {
    if (!list.length) return 0;
    const s = Float64Array.from(list).sort();
    const k = Math.min(s.length - 1, Math.max(0, Math.round((p / 100) * (s.length - 1))));
    return s[k];
  }
  function otsu(list) {
    let lo = Infinity, hi = -Infinity;
    for (const v of list) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!(hi > lo)) return lo;
    const bins = 256, hist = new Float64Array(bins);
    for (const v of list) hist[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))]++;
    let total = list.length, sum = 0;
    for (let i = 0; i < bins; i++) sum += i * hist[i];
    let wB = 0, sumB = 0, best = 0, at = 0;
    for (let i = 0; i < bins; i++) {
      wB += hist[i];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += i * hist[i];
      const mB = sumB / wB, mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > best) { best = between; at = i; }
    }
    return lo + ((at + 0.5) / bins) * (hi - lo);
  }
  // Lowest point of the smoothed histogram between its two main modes.
  function histogramValley(list, low, high, bins = 60) {
    const counts = new Float64Array(bins);
    for (const v of list) if (v >= low && v <= high) counts[Math.min(bins - 1, Math.floor(((v - low) / (high - low)) * bins))]++;
    const smooth = new Float64Array(bins);
    for (let i = 0; i < bins; i++) { let s = 0; for (let k = -2; k <= 2; k++) { const j = i + k; if (j >= 0 && j < bins) s += counts[j]; } smooth[i] = s / 5; }
    const peaks = [];
    for (let i = 1; i < bins - 1; i++) if (smooth[i] >= smooth[i - 1] && smooth[i] >= smooth[i + 1]) peaks.push(i);
    if (peaks.length < 2) return null;
    const top = peaks.sort((a, b) => smooth[a] - smooth[b]).slice(-2).sort((a, b) => a - b);
    if (top[1] - top[0] < 3) return null;
    let at = top[0];
    for (let i = top[0]; i <= top[1]; i++) if (smooth[i] < smooth[at]) at = i;
    return low + ((at + 0.5) / bins) * (high - low);
  }

  // ------------------------------------------------------------------ canopy
  const FEATURES = ["Y", "exg", "astar", "bstar", "t025", "t050", "t100", "ll_m1", "ll_m3", "reldark", "exg_s05", "exg_s15", "bstar_s05", "astar_s05"];

  function features(rgba, valid, w, h, pixel) {
    const n = w * h;
    const lin = new Float32Array(256);
    for (let i = 0; i < 256; i++) { const c = i / 255; lin[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
    const F = {};
    for (const k of ["Y", "exg", "astar", "bstar"]) F[k] = new Float32Array(n);
    const logY = new Float32Array(n), weight = new Float32Array(n);
    const fl = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    for (let i = 0; i < n; i++) {
      const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
      const tot = R + G + B + 1;
      F.exg[i] = (2 * G - R - B) / tot;
      const Y = 0.299 * R + 0.587 * G + 0.114 * B;
      F.Y[i] = Y;
      logY[i] = Math.log1p(Y);
      weight[i] = valid[i];
      const r = lin[R], g = lin[G], b = lin[B];
      const X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
      const YY = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
      const fx = fl(X), fy = fl(YY), fz = fl(Z);
      F.astar[i] = 500 * (fx - fy);
      F.bstar[i] = 200 * (fy - fz);
    }
    // Texture: local spread of log-brightness at three scales (at least ~1.5 px).
    const base = Math.max(0.25, 1.5 * pixel);
    const sq = new Float32Array(n);
    for (let i = 0; i < n; i++) sq[i] = logY[i] * logY[i];
    for (const [name, sigmaM] of [["t025", base], ["t050", 2 * base], ["t100", 4 * base]]) {
      const s = sigmaM / pixel;
      const wb = gauss(weight, w, h, s);
      const mean = maskedGauss(logY, weight, w, h, s, wb);
      const meanSq = maskedGauss(sq, weight, w, h, s, wb);
      const t = new Float32Array(n);
      for (let i = 0; i < n; i++) t[i] = Math.sqrt(Math.max(meanSq[i] - mean[i] * mean[i], 0));
      F[name] = t;
      if (name === "t100") F.ll_m1 = mean;
    }
    F.ll_m3 = maskedGauss(logY, weight, w, h, 3.0 / pixel);
    F.reldark = new Float32Array(n);
    for (let i = 0; i < n; i++) F.reldark[i] = F.ll_m3[i] - logY[i];
    F.exg_s05 = maskedGauss(F.exg, weight, w, h, 0.5 / pixel);
    F.exg_s15 = maskedGauss(F.exg, weight, w, h, 1.5 / pixel);
    F.bstar_s05 = maskedGauss(F.bstar, weight, w, h, 0.5 / pixel);
    F.astar_s05 = maskedGauss(F.astar, weight, w, h, 0.5 / pixel);
    return F;
  }

  function harvest(F, valid, w, h, pixel) {
    const n = w * h, area = pixel * pixel;
    const texture = F.t050, wide = F.t100, Y = F.Y, exgLocal = F.exg_s05;
    const ownExg = gauss(F.exg, w, h, 1.0), ownA = gauss(F.astar, w, h, 1.0);
    const greenLoose = new Uint8Array(n);
    for (let i = 0; i < n; i++) greenLoose[i] = valid[i] && exgLocal[i] > 0.05 ? 1 : 0;
    const tSample = sample(texture, 7, (i) => greenLoose[i]);
    if (tSample.length < 300) throw new Error("Too few green pixels to learn the pecan canopy. Is this an RGB image of a pecan orchard?");
    const tOtsu = otsu(tSample);
    let tValley = histogramValley(tSample, 0, 0.8);
    if (tValley === null || !(tValley > 0.05 && tValley < tOtsu)) tValley = 0.5 * tOtsu;
    const fieldY = sample(Y, 3, (i) => valid[i]);
    const darkY = percentile(fieldY, 30), brightY = percentile(fieldY, 50);
    let darkValley = histogramValley(sample(ownExg, 5, (i) => valid[i] && Y[i] < darkY), -0.1, 0.4);
    if (darkValley === null || !(darkValley > 0.03 && darkValley < 0.25)) darkValley = 0.12;

    let tg = new Uint8Array(n);
    for (let i = 0; i < n; i++) tg[i] = greenLoose[i] && texture[i] > tValley ? 1 : 0;
    tg = opening(tg, w, h, 0.3 / pixel);
    tg = dropSmall(tg, w, h, Math.round(4.0 / area));
    const core = erode(tg, w, h, 0.6 / pixel);
    const toTexture = edt(not(tg), w, h);

    const seeds = new Int8Array(n).fill(-1);
    for (let i = 0; i < n; i++) {
      if (!valid[i]) continue;
      const ownGreen = ownExg[i] > darkValley + 0.01 && ownA[i] < -5;
      const ownNeutral = ownExg[i] < darkValley - 0.04 && ownA[i] > -4.5;
      if (ownExg[i] > 0.08 && exgLocal[i] > 0.06 && texture[i] < 0.85 * tValley && wide[i] < tOtsu && Y[i] > darkY && toTexture[i] * pixel > 1.0) seeds[i] = 1;
      if (ownExg[i] < 0.03 && Y[i] > brightY && !core[i]) seeds[i] = 2;
      if (Y[i] < darkY && ownNeutral && !core[i]) seeds[i] = 3;
      if (core[i] && ownGreen && texture[i] > tValley) seeds[i] = 0;
    }
    return { seeds, ownExg, thresholds: { tOtsu, tValley, darkY, brightY, darkValley } };
  }

  // Quadratic discriminant (one Gaussian per class, shrunk covariance).
  function trainQda(F, seeds, perClass = 25000) {
    const k = FEATURES.length;
    const cols = FEATURES.map((name) => F[name]);
    const classes = [];
    let seed = 12345;
    const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
    const picks = [[], [], [], []];
    for (let i = 0; i < seeds.length; i++) if (seeds[i] >= 0) picks[seeds[i]].push(i);
    if (picks[0].length < 50) throw new Error("No clear pecan crowns were found to learn from. Check that this is an RGB orchard image and the pixel size is right.");
    const all = [];
    for (let c = 0; c < 4; c++) {
      let list = picks[c];
      if (list.length < 30) continue;
      if (list.length > perClass) {
        for (let j = list.length - 1; j > 0; j--) { const r = Math.floor(rand() * (j + 1)); [list[j], list[r]] = [list[r], list[j]]; }
        list = list.slice(0, perClass);
      }
      classes.push({ c, idx: list });
      all.push(...list);
    }
    if (classes.length < 2) throw new Error("Could not separate canopy from the ground in this image.");
    const mean = new Float64Array(k), std = new Float64Array(k);
    for (const i of all) for (let f = 0; f < k; f++) mean[f] += cols[f][i];
    for (let f = 0; f < k; f++) mean[f] /= all.length;
    for (const i of all) for (let f = 0; f < k; f++) std[f] += (cols[f][i] - mean[f]) ** 2;
    for (let f = 0; f < k; f++) std[f] = Math.sqrt(std[f] / all.length) || 1;
    const total = all.length;
    const models = classes.map(({ c, idx }) => {
      const mu = new Float64Array(k), cov = new Float64Array(k * k), x = new Float64Array(k);
      for (const i of idx) for (let f = 0; f < k; f++) mu[f] += (cols[f][i] - mean[f]) / std[f];
      for (let f = 0; f < k; f++) mu[f] /= idx.length;
      for (const i of idx) {
        for (let f = 0; f < k; f++) x[f] = (cols[f][i] - mean[f]) / std[f] - mu[f];
        for (let a = 0; a < k; a++) for (let b = 0; b <= a; b++) cov[a * k + b] += x[a] * x[b];
      }
      for (let a = 0; a < k; a++) for (let b = 0; b <= a; b++) { cov[a * k + b] /= idx.length; cov[b * k + a] = cov[a * k + b]; }
      const lam = 0.1;
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) cov[a * k + b] = (a === b ? cov[a * k + a] + 1e-3 : (1 - lam) * cov[a * k + b]);
      const L = new Float64Array(k * k);  // Cholesky
      for (let a = 0; a < k; a++) {
        for (let b = 0; b <= a; b++) {
          let s = cov[a * k + b];
          for (let j = 0; j < b; j++) s -= L[a * k + j] * L[b * k + j];
          L[a * k + b] = a === b ? Math.sqrt(Math.max(s, 1e-9)) : s / L[b * k + b];
        }
      }
      let logdet = 0;
      for (let a = 0; a < k; a++) logdet += 2 * Math.log(L[a * k + a]);
      return { c, mu, L, bias: -0.5 * logdet + Math.log(idx.length / total) };
    });
    return { models, mean, std, cols, k };
  }

  function predictCanopy(model, valid, skip, n) {
    const { models, mean, std, cols, k } = model;
    const P = new Float32Array(n);
    const z = new Float64Array(k), y = new Float64Array(k), score = new Float64Array(models.length);
    const canopy = models.findIndex((m) => m.c === 0);
    for (let i = 0; i < n; i++) {
      if (!valid[i] || skip[i]) continue;
      for (let f = 0; f < k; f++) z[f] = (cols[f][i] - mean[f]) / std[f];
      let best = -Infinity;
      for (let m = 0; m < models.length; m++) {
        const { mu, L, bias } = models[m];
        let q = 0;
        for (let a = 0; a < k; a++) {
          let s = z[a] - mu[a];
          const row = a * k;
          for (let j = 0; j < a; j++) s -= L[row + j] * y[j];
          y[a] = s / L[row + a];
          q += y[a] * y[a];
        }
        score[m] = bias - 0.5 * q;
        if (score[m] > best) best = score[m];
      }
      let sum = 0;
      for (let m = 0; m < models.length; m++) sum += Math.exp(score[m] - best);
      P[i] = Math.exp(score[canopy] - best) / sum;
    }
    return P;
  }

  // ------------------------------------------------------------------ crowns
  function maxFilter(src, w, h, r) {
    const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
    const run = (get, set, len) => {
      // simple deque sliding max
      const q = new Int32Array(len);
      let head = 0, tail = 0;
      for (let i = 0; i < len + r; i++) {
        if (i < len) {
          while (tail > head && get(q[tail - 1]) <= get(i)) tail--;
          q[tail++] = i;
        }
        const c = i - r;
        if (c >= 0) {
          while (q[head] < c - r) head++;
          set(c, get(q[head]));
        }
      }
    };
    for (let y = 0; y < h; y++) { const o = y * w; run((i) => src[o + i], (i, v) => { tmp[o + i] = v; }, w); }
    for (let x = 0; x < w; x++) run((i) => tmp[i * w + x], (i, v) => { out[i * w + x] = v; }, h);
    return out;
  }

  function watershed(score, markers, mask, w, h) {
    const n = w * h;
    const labels = Int32Array.from(markers);
    let max = 0;
    for (let i = 0; i < n; i++) if (mask[i] && score[i] > max) max = score[i];
    const levels = 1024;
    const level = (i) => Math.min(levels - 1, Math.max(0, Math.floor(((max - score[i]) / (max || 1)) * (levels - 1))));
    const buckets = Array.from({ length: levels }, () => []);
    for (let i = 0; i < n; i++) if (labels[i]) buckets[level(i)].push(i);
    for (let b = 0; b < levels; b++) {
      const bucket = buckets[b];
      for (let t = 0; t < bucket.length; t++) {
        const i = bucket[t], x = i % w, l = labels[i];
        const nb = [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w];
        for (const j of nb) {
          if (j < 0 || j >= n || !mask[j] || labels[j]) continue;
          labels[j] = l;
          buckets[Math.max(b, level(j))].push(j);
        }
      }
      buckets[b] = null;
    }
    return labels;
  }

  // Outer boundary (and holes) of one label inside its box, as polygons in
  // pixel-corner coordinates (x right, y down).
  function tracePolygons(labels, w, lab, box) {
    const [x0, y0, x1, y1] = box;
    const W = x1 - x0 + 1;
    const edges = new Map();
    const starts = [];
    const add = (ax, ay, bx, by) => {
      const key = ay * (W + 2) + ax;
      const e = { ax, ay, bx, by, used: false };
      if (!edges.has(key)) edges.set(key, []);
      edges.get(key).push(e);
      starts.push(e);
    };
    const at = (x, y) => x >= x0 && x <= x1 && y >= y0 && y <= y1 && labels[y * w + x] === lab;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        if (labels[y * w + x] !== lab) continue;
        const cx = x - x0, cy = y - y0;
        if (!at(x, y - 1)) add(cx, cy, cx + 1, cy);
        if (!at(x + 1, y)) add(cx + 1, cy, cx + 1, cy + 1);
        if (!at(x, y + 1)) add(cx + 1, cy + 1, cx, cy + 1);
        if (!at(x - 1, y)) add(cx, cy + 1, cx, cy);
      }
    }
    const loops = [];
    for (const first of starts) {
      if (first.used) continue;
      const pts = [];
      let e = first;
      while (e && !e.used) {
        e.used = true;
        pts.push([e.ax, e.ay]);
        const dx = e.bx - e.ax, dy = e.by - e.ay;
        const options = (edges.get(e.by * (W + 2) + e.bx) || []).filter((o) => !o.used);
        if (!options.length) break;
        if (options.length === 1) { e = options[0]; continue; }
        const pref = [[-dy, dx], [dx, dy], [dy, -dx]];  // right, straight, left (y down)
        e = null;
        for (const [px, py] of pref) {
          const hit = options.find((o) => o.bx - o.ax === px && o.by - o.ay === py);
          if (hit) { e = hit; break; }
        }
        if (!e) e = options[0];
      }
      if (pts.length < 4) continue;
      // drop collinear points
      const clean = [];
      for (let i = 0; i < pts.length; i++) {
        const a = pts[(i - 1 + pts.length) % pts.length], b = pts[i], c = pts[(i + 1) % pts.length];
        if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) !== 0) clean.push([b[0] + x0, b[1] + y0]);
      }
      if (clean.length < 3) continue;
      let area = 0;
      for (let i = 0; i < clean.length; i++) { const [ax, ay] = clean[i], [bx, by] = clean[(i + 1) % clean.length]; area += ax * by - bx * ay; }
      loops.push({ pts: clean, area: area / 2 });
    }
    // (the biggest piece first: labels and outlines start with the crown itself)
    const outers = loops.filter((l) => l.area > 0).sort((p, q) => q.area - p.area);
    const holes = loops.filter((l) => l.area < 0);
    const polys = outers.map((o) => [o.pts]);
    for (const hole of holes) {
      const [px, py] = hole.pts[0];
      const owner = outers.findIndex((o) => inside(o.pts, px + 0.5, py + 0.5)) ;
      if (owner >= 0) polys[owner].push(hole.pts);
    }
    return polys;
  }

  function inside(ring, x, y) {
    let c = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
    }
    return c;
  }

  function simplifyRing(points, tol) {
    if (points.length <= 4) return points;
    const n = points.length;
    const keep = new Uint8Array(n);
    keep[0] = keep[n - 1] = 1;
    const stack = [[0, n - 1]];
    const t2 = tol * tol;
    const d2 = (p, a, b) => {
      const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
      let t = l2 ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 : 0;
      t = Math.max(0, Math.min(1, t));
      return (a[0] + t * dx - p[0]) ** 2 + (a[1] + t * dy - p[1]) ** 2;
    };
    while (stack.length) {
      const [a, b] = stack.pop();
      let best = 0, at = -1;
      for (let i = a + 1; i < b; i++) { const d = d2(points[i], points[a], points[b]); if (d > best) { best = d; at = i; } }
      if (best > t2) { keep[at] = 1; stack.push([a, at], [at, b]); }
    }
    const out = points.filter((_, i) => keep[i]);
    return out.length >= 3 ? out : points;
  }

  // A crown outline as the eye sees it: the staircase of the pixel edges
  // rounded off (Chaikin corner cutting, closed ring in and out). The area
  // stays the crown's own pixel count; only the drawn line is smooth.
  function smoothRing(ring, rounds) {
    let pts = ring.slice(0, ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1] ? -1 : ring.length);
    if (pts.length < 4) return ring;
    for (let k = 0; k < rounds; k++) {
      const next = [];
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        next.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]], [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
      }
      pts = next;
    }
    pts.push(pts[0]);
    return pts;
  }

  // ------------------------------------------------------------------ grid
  function pairsWithin(points, radius) {
    const cell = radius, grid = new Map();
    const key = (cx, cy) => cx * 73856093 ^ cy * 19349663;
    points.forEach(([x, y], i) => {
      const k = key(Math.floor(x / cell), Math.floor(y / cell));
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(i);
    });
    const pairs = [], r2 = radius * radius;
    points.forEach(([x, y], i) => {
      const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        const list = grid.get(key(cx + dx, cy + dy));
        if (!list) continue;
        for (const j of list) {
          if (j <= i) continue;
          const ex = points[j][0] - x, ey = points[j][1] - y;
          if (ex * ex + ey * ey <= r2) pairs.push([i, j]);
        }
      }
    });
    return pairs;
  }

  function nearestDistances(points) {
    let r = 4;
    for (let attempt = 0; attempt < 6; attempt++, r *= 2) {
      const best = new Float64Array(points.length).fill(Infinity);
      for (const [i, j] of pairsWithin(points, r)) {
        const d = Math.hypot(points[j][0] - points[i][0], points[j][1] - points[i][1]);
        if (d < best[i]) best[i] = d;
        if (d < best[j]) best[j] = d;
      }
      const finite = Array.from(best).filter(Number.isFinite);
      if (finite.length > 0.8 * points.length) return percentile(finite, 50);
    }
    return 6;
  }

  const len = (v) => Math.hypot(v[0], v[1]);
  const cross = (u, v) => Math.abs(u[0] * v[1] - u[1] * v[0]) / (len(u) * len(v));
  const inv2 = (a, b) => { const det = a[0] * b[1] - b[0] * a[1]; return [[b[1] / det, -b[0] / det], [-a[1] / det, a[0] / det]]; };

  // Distance between rows: treetops projected across the rows; the profile
  // repeats every row. Returns { P, at(m) }: P = the smallest distance that
  // repeats clearly (also at twice that distance), at(m) = how strongly a
  // distance m repeats (0..1). null: too few rows to tell.
  function rowPeriod(points, across, inRow) {
    const proj = points.map(([x, y]) => x * across[0] + y * across[1]);
    const lo = Math.min(...proj), hi = Math.max(...proj), bin = 0.25;
    const nb = Math.floor((hi - lo) / bin) + 1;
    if (nb < 40) return null;
    let hist = new Float32Array(nb);
    for (const v of proj) hist[Math.floor((v - lo) / bin)]++;
    hist = gauss(hist, nb, 1, 0.6 / bin);
    let mean = 0;
    for (const v of hist) mean += v;
    mean /= nb;
    const acRaw = (lag) => { let s = 0; for (let i = 0; i + lag < nb; i++) s += (hist[i] - mean) * (hist[i + lag] - mean); return s / (nb - lag); };
    const ac0 = acRaw(0);
    if (!(ac0 > 0)) return null;
    const maxLag = Math.min(nb - 1, Math.floor(80 / bin));
    const vals = new Float32Array(maxLag + 1);
    for (let lag = 0; lag <= maxLag; lag++) vals[lag] = acRaw(lag) / ac0;
    const at = (m, tol = 0.04) => {
      let best = -1;
      for (let l = Math.round((m * (1 - tol)) / bin); l <= Math.round((m * (1 + tol)) / bin); l++) if (l >= 0 && l <= maxLag) best = Math.max(best, vals[l]);
      return best;
    };
    let P = null;
    for (let l = Math.ceil((1.2 * inRow) / bin); l < Math.min(maxLag, Math.floor(40 / bin)); l++) {
      if (!(vals[l] >= 0.35 && vals[l] >= vals[l - 1] && vals[l] >= vals[l + 1])) continue;
      const twice = 2 * l <= maxLag ? at(2 * l * bin, 0.08) : vals[l];
      if (twice >= 0.35) { P = l * bin; break; }
    }
    return { P, at };
  }

  // How clearly the treetops form rows running at angle ang (radians):
  // projected across the rows they pile up every row spacing (lag within
  // 0.7 to 1.4 times the design distance), and not at half of it (that
  // would be the trees within a row, i.e. columns).
  function rowScore(points, ang, between) {
    const across = [-Math.sin(ang), Math.cos(ang)], bin = 0.25;
    const proj = points.map(([x, y]) => x * across[0] + y * across[1]);
    let lo = Infinity, hi = -Infinity;
    for (const v of proj) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const nb = Math.floor((hi - lo) / bin) + 1;
    if (nb < 40) return { score: 0, lag: 0 };
    let hist = new Float32Array(nb);
    for (const v of proj) hist[Math.floor((v - lo) / bin)]++;
    hist = gauss(hist, nb, 1, 0.6 / bin);
    let mean = 0;
    for (const v of hist) mean += v;
    mean /= nb;
    const ac = (lag) => { let s = 0; for (let i = 0; i + lag < nb; i++) s += (hist[i] - mean) * (hist[i + lag] - mean); return s / (nb - lag); };
    const ac0 = ac(0);
    if (!(ac0 > 0)) return { score: 0, lag: 0 };
    let best = { score: -Infinity, lag: 0 };
    for (let l = Math.round((0.7 * between) / bin); l <= Math.min(nb - 1, Math.round((1.4 * between) / bin)); l++) {
      const v = ac(l) / ac0, half = ac(Math.round(l / 2)) / ac0;
      const sc = v - Math.max(0, half);
      if (sc > best.score) best = { score: sc, lag: l * bin };
    }
    return best;
  }
  // The direction of the rows: the angle at which the treetops form rows
  // most clearly (0.5° steps, then refined).
  function bestRowDirection(points, between) {
    let best = { score: -Infinity, ang: 0 };
    for (let d = 0; d < 180; d += 1) {
      const r = rowScore(points, (d * Math.PI) / 180, between);
      if (r.score > best.score) best = { score: r.score, ang: (d * Math.PI) / 180, lag: r.lag };
    }
    for (let d = -1; d <= 1; d += 0.25) {
      const ang = best.ang + (d * Math.PI) / 180, r = rowScore(points, ang, between);
      if (r.score > best.score) best = { score: r.score, ang, lag: r.lag };
    }
    return best.score > 0 ? best : null;
  }

  function measureGrid(points, designFt, opts0 = {}) {
    const nearest = nearestDistances(points);
    const radius = 3.2 * nearest;
    const pairs = pairsWithin(points, radius);
    if (points.length < 20 || pairs.length < 50) throw new Error("Too few crowns to measure the planting grid.");
    const width = nearest / 24;
    const nb = Math.ceil((2 * radius) / width) + 1;
    const hist = new Float32Array(nb * nb);
    for (const [i, j] of pairs) {
      for (const s of [1, -1]) {
        const dx = s * (points[j][0] - points[i][0]), dy = s * (points[j][1] - points[i][1]);
        const bx = Math.floor((dx + radius) / width), by = Math.floor((dy + radius) / width);
        if (bx >= 0 && by >= 0 && bx < nb && by < nb) hist[bx * nb + by]++;
      }
    }
    const smooth = gauss(hist, nb, nb, 1.2);
    const win = Math.max(3, Math.round(nearest / 3 / width) | 1);
    const mx = maxFilter(smooth, nb, nb, win >> 1);
    let top = 0;
    for (let i = 0; i < smooth.length; i++) if (smooth[i] > top) top = smooth[i];
    const found = [];
    for (let bx = 0; bx < nb; bx++) for (let by = 0; by < nb; by++) {
      const i = bx * nb + by;
      if (smooth[i] === mx[i] && smooth[i] > 0.15 * top) {
        const v = [-radius + (bx + 0.5) * width, -radius + (by + 0.5) * width];
        if (len(v) > 0.4 * nearest) found.push({ v, s: smooth[i] });
      }
    }
    if (!found.length) throw new Error("No regular planting grid found in the crowns.");
    const strongest = Math.max(...found.map((f) => f.s));
    const strong = found.filter((f) => f.s >= 0.35 * strongest);
    let a = null, b = null;
    if (designFt) {
      const [inRow, between] = designFt.map((f) => 0.3048 * f);
      const near = strong.filter((f) => Math.abs(len(f.v) - inRow) < 0.1 * inRow);
      if (near.length) {
        a = near.reduce((p, q) => (q.s > p.s ? q : p)).v;
        const nearB = strong.filter((f) => Math.abs(len(f.v) - between) < 0.1 * between && cross(a, f.v) > Math.sin((75 * Math.PI) / 180));
        b = nearB.length ? nearB.reduce((p, q) => (q.s > p.s ? q : p)).v : null;
      }
    }
    if (!a || !b) {
      const ordered = strong.map((f) => f.v).sort((p, q) => len(p) - len(q));
      a = ordered[0];
      b = ordered.slice(1).find((v) => cross(a, v) > Math.sin((20 * Math.PI) / 180)) || null;
      if (!b) throw new Error("Only one planting direction found in the crowns.");
    }
    // The rows must run where the treetops really form rows. Old orchards
    // with touching crowns have no clear tree-to-tree distance, and the
    // step picked above can then be a chance direction across the rows;
    // the rows themselves (parallel lines one row spacing apart) are then
    // the better guide, and the grid is turned to them.
    let turned = false;
    if (designFt && opts0.checkRows !== false) {
      const between = designFt[1] * 0.3048;
      const best = bestRowDirection(points, between);
      if (best) {
        const angA = Math.atan2(a[1], a[0]);
        let diff = Math.abs(angA - best.ang) % Math.PI;
        diff = Math.min(diff, Math.PI - diff);
        const own = rowScore(points, angA, between);
        if (opts0.debug) opts0.debug({ bestDeg: (best.ang * 180) / Math.PI, bestScore: best.score, bestLag: best.lag, ownDeg: (angA * 180) / Math.PI, ownScore: own.score, ownLag: own.lag });   // testing only
        // (only to rows one design spacing apart, clearly better than the
        // direction picked above)
        if (diff > (4 * Math.PI) / 180 && own.score < 0.6 * best.score && Math.abs(best.lag / between - 1) <= 0.15 && best.score >= 0.25) {
          const L = len(a);
          a = [L * Math.cos(best.ang), L * Math.sin(best.ang)];
          turned = true;
        }
      }
    }
    // The real distance between rows, measured on the treetops (the trees
    // of a row pile up at one place across the rows). Where the design
    // spacing is not what was planted, the measured one is used.
    {
      const ah = [a[0] / len(a), a[1] / len(a)], across = [-ah[1], ah[0]];
      const rp = rowPeriod(points, across, len(a));
      const P = rp && rp.P;
      const perp = (v) => Math.abs(v[0] * across[0] + v[1] * across[1]);
      if (P && (turned || (Math.abs(perp(b) / P - 1) > 0.12 && rp.at(perp(b)) < 0.7 * rp.at(P)))) {
        const fits = found.filter((f) => Math.abs(perp(f.v) / P - 1) <= 0.12 && cross(a, f.v) > Math.sin((20 * Math.PI) / 180));
        if (fits.length) b = fits.reduce((p, q) => (q.s > p.s ? q : p)).v;
        else {
          // step across one row; how far the next row is shifted along the
          // row comes from the tree pairs one row apart (circular mean)
          const sgn = b[0] * across[0] + b[1] * across[1] < 0 ? -1 : 1;
          const ia = len(a);
          let cs = 0, sn = 0;
          for (const [i, j] of pairsWithin(points, 1.3 * P)) {
            let dx = points[j][0] - points[i][0], dy = points[j][1] - points[i][1];
            let pp = dx * across[0] + dy * across[1];
            if (pp < 0) { dx = -dx; dy = -dy; pp = -pp; }
            if (Math.abs(pp / P - 1) > 0.15) continue;
            const along = dx * ah[0] + dy * ah[1], ang = (2 * Math.PI * along) / ia;
            cs += Math.cos(ang); sn += Math.sin(ang);
          }
          const shift = Math.hypot(cs, sn) > 0 ? (Math.atan2(sn, cs) / (2 * Math.PI)) * ia : 0;
          b = [sgn * (P * across[0] + shift * ah[0]), sgn * (P * across[1] + shift * ah[1])];
        }
      } else if (turned && !P) {
        const between = designFt[1] * 0.3048, sgn = b[0] * across[0] + b[1] * across[1] < 0 ? -1 : 1;
        b = [sgn * between * across[0], sgn * between * across[1]];
      }
    }
    for (let k = 0; k < 20; k++) {
      if (len(b) < len(a)) [a, b] = [b, a];
      const m = Math.round((a[0] * b[0] + a[1] * b[1]) / (a[0] * a[0] + a[1] * a[1]));
      if (m === 0) break;
      b = [b[0] - m * a[0], b[1] - m * a[1]];
    }
    const near = pairsWithin(points, 1.3 * Math.max(len(a), len(b)));
    for (let it = 0; it < 4; it++) {
      const I = inv2(a, b);
      let s00 = 0, s01 = 0, s11 = 0, d00 = 0, d01 = 0, d10 = 0, d11 = 0;
      const step = len(a);
      for (const [i, j] of near) {
        const dx = points[j][0] - points[i][0], dy = points[j][1] - points[i][1];
        const p = Math.round(I[0][0] * dx + I[0][1] * dy), q = Math.round(I[1][0] * dx + I[1][1] * dy);
        const ex = dx - (p * a[0] + q * b[0]), ey = dy - (p * a[1] + q * b[1]);
        if (Math.hypot(ex, ey) >= 0.25 * step || Math.max(Math.abs(p), Math.abs(q)) > 2 || !(Math.abs(p) + Math.abs(q))) continue;
        s00 += p * p; s01 += p * q; s11 += q * q;
        d00 += p * dx; d01 += p * dy; d10 += q * dx; d11 += q * dy;
      }
      const det = s00 * s11 - s01 * s01;
      if (Math.abs(det) < 1e-9) break;
      a = [(s11 * d00 - s01 * d10) / det, (s11 * d01 - s01 * d11) / det];
      b = [(-s01 * d00 + s00 * d10) / det, (-s01 * d01 + s00 * d11) / det];
    }
    // In-row step points down the image (south-ish), row step points right.
    if (a[1] > 0) a = [-a[0], -a[1]];
    if (b[0] < 0) b = [-b[0], -b[1]];
    if (opts0.debug) opts0.debug({ measured: { aLen: len(a), bLen: len(b), nearest, turned, strong: strong.map((f) => [Math.round(len(f.v) * 100) / 100, Math.round(f.s)]).sort((p, q) => p[0] - q[0]).slice(0, 12) } });   // testing only
    return { a, b, nearest };
  }

  // The planting grid over the WHOLE field: the wave along the rows and the
  // wave across them at which the crown centres line up most clearly (the
  // peak of the 2D Fourier transform of the crown centres, searched near the
  // grid measured above and near the design spacing). One grid for the whole
  // field cannot drift: a tree 60 places along a row is still counted on its
  // own place (tree-to-tree chaining slips by a place wherever one link is
  // wrong, and the diagonal then jumps a tree). Returns the grid vectors a
  // (along the row) and b (to the next row), and every point's place (p, q)
  // and how far it is from it (in grid steps).
  function fitLattice(points, a, b, design) {
    const n = points.length;
    const det = a[0] * b[1] - a[1] * b[0];
    const recip = [[b[1] / det, -b[0] / det], [-a[1] / det, a[0] / det]];
    const coh = (k) => {
      let c = 0, s = 0;
      for (let i = 0; i < n; i++) { const ph = 2 * Math.PI * (k[0] * points[i][0] + k[1] * points[i][1]); c += Math.cos(ph); s += Math.sin(ph); }
      return [Math.hypot(c, s) / n, Math.atan2(s, c) / (2 * Math.PI)];
    };
    const spacing = [len(a), Math.abs(det) / len(a)];
    const fitted = [], info = [];
    for (let wv = 0; wv < 2; wv++) {
      const k0 = recip[wv], m0 = len(k0), ang0 = Math.atan2(k0[1], k0[0]);
      // (wave number is 1 / spacing: the design spacing is at ratio r)
      const r = design ? spacing[wv] / (design[wv] * 0.3048) : 1;
      const fLo = Math.min(1, r) * 0.97, fHi = Math.max(1, r) * 1.03;
      const at = (f, da) => { const m = m0 * f, an = ang0 + da; return [m * Math.cos(an), m * Math.sin(an)]; };
      let best = { c: -1, f: 1, da: 0, ph: 0 }, atDesign = { c: -1, f: r, da: 0, ph: 0 };
      const deg = Math.PI / 180;
      for (let f = fLo; f <= fHi + 1e-9; f += 0.002) for (let da = -3 * deg; da <= 3 * deg + 1e-12; da += 0.25 * deg) {
        const [c, ph] = coh(at(f, da));
        if (c > best.c) best = { c, f, da, ph };
        if (design && f >= r / 1.015 && f <= r / 0.985 && c > atDesign.c) atDesign = { c, f, da, ph };
      }
      // (the grower's design spacing is what was planted - measured on every
      // field within 1 %. Where the crowns touch along the row the trees
      // show no clear step and the strongest wave can be a chance one far
      // from the design (Register: 15.9 ft found for 20 ft planted, cutting
      // every tree into slices). A spacing over 8 % off the design is taken
      // only when it is clearly there: a strong wave (0.25 at least) half as
      // strong again as the best one at the design.)
      let offDesign = false;
      if (design && atDesign.c > 0 && Math.abs(r / best.f - 1) > 0.08 && !(best.c >= 0.25 && best.c >= 1.5 * atDesign.c)) { best = atDesign; offDesign = true; }
      const c0 = best;
      for (let f = c0.f - 0.002; f <= c0.f + 0.002 + 1e-9; f += 0.0002) for (let da = c0.da - 0.25 * deg; da <= c0.da + 0.25 * deg + 1e-12; da += 0.025 * deg) {
        const [c, ph] = coh(at(f, da));
        if (c > best.c) best = { c, f, da, ph };
      }
      fitted.push(at(best.f, best.da));
      info.push({ coherence: best.c, start: coh(k0)[0], phase: best.ph, kept_to_design: offDesign });
    }
    const [ku, kv] = fitted;
    const dk = ku[0] * kv[1] - ku[1] * kv[0];
    const A = [kv[1] / dk, -kv[0] / dk], B = [-ku[1] / dk, ku[0] / dk];
    // A drone image is often a little warped (most at its edges): the grid
    // may sit up to a quarter of a step off in one part of the field. The
    // grid's offset at any point is that of the crowns around it (circular
    // mean, Gaussian weights over about two grid steps), so the grid follows
    // the image gently while one odd crown cannot move it.
    const sigma = 2 * Math.max(len(A), Math.abs(dk ? 1 / len(kv) : len(B))), cell = 2 * sigma;
    const buckets = new Map();
    points.forEach(([x, y], i) => {
      const k = Math.floor(x / cell) + "," + Math.floor(y / cell);
      if (!buckets.has(k)) buckets.set(k, []);
      buckets.get(k).push(i);
    });
    const angU = points.map(([x, y]) => 2 * Math.PI * (ku[0] * x + ku[1] * y));
    const angV = points.map(([x, y]) => 2 * Math.PI * (kv[0] * x + kv[1] * y));
    const phaseAt = (x, y, self = -1) => {
      const bx = Math.floor(x / cell), by = Math.floor(y / cell);
      let cu = 0, su = 0, cv = 0, sv = 0, wsum = 0;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const j of buckets.get((bx + dx) + "," + (by + dy)) || []) {
        if (j === self) continue;
        const d2 = (points[j][0] - x) ** 2 + (points[j][1] - y) ** 2;
        if (d2 > cell * cell) continue;
        const wt = Math.exp(-d2 / (2 * sigma * sigma));
        cu += wt * Math.cos(angU[j]); su += wt * Math.sin(angU[j]);
        cv += wt * Math.cos(angV[j]); sv += wt * Math.sin(angV[j]);
        wsum += wt;
      }
      // (too few crowns around, or no clear offset: the field's own phase)
      if (wsum < 3 || Math.hypot(cu, su) < 0.15 * wsum) return [info[0].phase, info[1].phase];
      const pu = Math.atan2(su, cu) / (2 * Math.PI), pv = Math.hypot(cv, sv) < 0.15 * wsum ? info[1].phase : Math.atan2(sv, cv) / (2 * Math.PI);
      // nearest to the field's phase (no jump of a whole step)
      const near = (p, p0) => p0 + (((p - p0) % 1) + 1.5) % 1 - 0.5;
      return [near(pu, info[0].phase), near(pv, info[1].phase)];
    };
    const placeBy = (phase) => points.map(([x, y], i) => {
      const [phU, phV] = phase(x, y, i);
      const fu = ku[0] * x + ku[1] * y - phU, fv = kv[0] * x + kv[1] * y - phV;
      const p = Math.round(fu), q = Math.round(fv);
      return { p, q, du: fu - p, dv: fv - q };
    });
    const placeField = placeBy(phaseAt);
    // Every row is planted as its own straight line of equally spaced trees,
    // from its own start point, so a whole row can sit a few feet along from
    // its neighbours (Bennett: five rows 7-8 ft along). The offset of a row
    // therefore comes from the crowns of THAT row (Gaussian over about five
    // places along it, which also follows a slightly warped image along a
    // long row); the offset of all crowns around is a light prior, which
    // decides where a row has few crowns.
    const SR = 5, W0 = 2;
    const tAlong = points.map(([x, y]) => ku[0] * x + ku[1] * y);
    const rowsOf = new Map();
    placeField.forEach((pl, i) => {
      if (Math.abs(pl.du) > 0.4 || Math.abs(pl.dv) > 0.3) return;
      if (!rowsOf.has(pl.q)) rowsOf.set(pl.q, []);
      rowsOf.get(pl.q).push(i);
    });
    for (const list of rowsOf.values()) list.sort((i, j) => tAlong[i] - tAlong[j]);
    const near = (p, p0) => p0 + (((p - p0) % 1) + 1.5) % 1 - 0.5;
    const rowPhaseAt = (x, y, self = -1) => {
      const [pu0, pv0] = phaseAt(x, y, self);
      const fv = kv[0] * x + kv[1] * y - pv0, q = Math.round(fv);
      const list = rowsOf.get(q);
      if (!list) return [pu0, pv0];
      const t = ku[0] * x + ku[1] * y;
      let lo = 0, hi = list.length;
      while (lo < hi) { const m = (lo + hi) >> 1; if (tAlong[list[m]] < t - 3 * SR) lo = m + 1; else hi = m; }
      let cu = W0 * Math.cos(2 * Math.PI * pu0), su = W0 * Math.sin(2 * Math.PI * pu0);
      let cv = W0 * Math.cos(2 * Math.PI * pv0), sv = W0 * Math.sin(2 * Math.PI * pv0);
      for (let k = lo; k < list.length; k++) {
        const j = list[k], dt = tAlong[j] - t;
        if (dt > 3 * SR) break;
        if (j === self) continue;
        const wt = Math.exp(-dt * dt / (2 * SR * SR));
        cu += wt * Math.cos(angU[j]); su += wt * Math.sin(angU[j]);
        cv += wt * Math.cos(angV[j]); sv += wt * Math.sin(angV[j]);
      }
      const pu = near(Math.atan2(su, cu) / (2 * Math.PI), pu0);
      // (across: at most a fifth of the row gap from the field's offset, and
      // fading into it toward the alley, so the cut between rows stays midway)
      let pv = Math.max(pv0 - 0.2, Math.min(pv0 + 0.2, near(Math.atan2(sv, cv) / (2 * Math.PI), pv0)));
      const f = Math.min(1, Math.max(0, (Math.abs(fv - q) - 0.25) / 0.15));
      pv = pv * (1 - f) + pv0 * f;
      return [pu, pv];
    };
    const place = placeBy(rowPhaseAt);
    // Each row's start point against the field grid (places), from all of
    // its crowns: rows planted shifted along show here.
    const rowShift = [];
    for (const [q, list] of rowsOf) {
      if (list.length < 6) continue;
      let c = 0, s = 0;
      for (const j of list) { c += Math.cos(angU[j]); s += Math.sin(angU[j]); }
      if (Math.hypot(c, s) < 0.5 * list.length) continue;
      rowShift.push({ q, trees: list.length, shift: near(Math.atan2(s, c) / (2 * Math.PI), info[0].phase) - info[0].phase });
    }
    info.rowShift = rowShift;
    info.placesMovedByRows = place.reduce((n, pl, i) => n + (pl.p !== placeField[i].p || pl.q !== placeField[i].q ? 1 : 0), 0);
    return { a: A, b: B, place, placeField, info, phaseAt: (x, y) => rowPhaseAt(x, y) };
  }

  function gridPositions(points, a, b, tolerance = 0.3) {
    const n = points.length;
    const I = inv2(a, b);
    const inRow = len(a);
    const link = 1.25 * Math.max(len(a), len(b));
    const fit = (dx, dy) => {
      const u = I[0][0] * dx + I[0][1] * dy, v = I[1][0] * dx + I[1][1] * dy;
      const p = Math.round(u), q = Math.round(v);
      return { p, q, err: Math.max(Math.abs(u - p), Math.abs(v - q)) };
    };
    const edges = [];
    for (const [i, j] of pairsWithin(points, link)) {
      const f = fit(points[j][0] - points[i][0], points[j][1] - points[i][1]);
      if (f.err < tolerance && Math.max(Math.abs(f.p), Math.abs(f.q)) <= 2 && Math.abs(f.p) + Math.abs(f.q) > 0) {
        edges.push({ i, j, w: f.err + 0.01 * (Math.abs(f.p) + Math.abs(f.q)), p: f.p, q: f.q });
      }
    }
    edges.sort((x, y) => x.w - y.w);
    const parent = Int32Array.from({ length: n }, (_, i) => i);
    const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    const adj = Array.from({ length: n }, () => []);
    for (const e of edges) {
      const ra = find(e.i), rb = find(e.j);
      if (ra === rb) continue;
      parent[ra] = rb;
      adj[e.i].push([e.j, e.p, e.q]);
      adj[e.j].push([e.i, -e.p, -e.q]);
    }
    const local = Array.from({ length: n }, () => [0, 0]);
    const group = new Int32Array(n).fill(-1);
    let groups = 0;
    const sizes = [];
    for (let s = 0; s < n; s++) {
      if (group[s] >= 0) continue;
      const queue = [s];
      group[s] = groups;
      let size = 0;
      while (queue.length) {
        const u = queue.pop();
        size++;
        for (const [v, p, q] of adj[u]) {
          if (group[v] >= 0) continue;
          group[v] = groups;
          local[v] = [local[u][0] + p, local[u][1] + q];
          queue.push(v);
        }
      }
      sizes.push(size);
      groups++;
    }
    // The largest group is the planting block; other groups join it when
    // nearby placed trees agree on their position.
    const order = sizes.map((s, g) => g).sort((x, y) => sizes[y] - sizes[x]);
    const pos = Array.from({ length: n }, () => null);
    const placed = new Uint8Array(n);
    const members = Array.from({ length: groups }, () => []);
    for (let i = 0; i < n; i++) members[group[i]].push(i);
    for (const i of members[order[0]]) { pos[i] = local[i].slice(); placed[i] = 1; }
    let pending = order.slice(1);
    let changed = true;
    while (changed && pending.length) {
      changed = false;
      const placedPts = [], placedIdx = [];
      for (let i = 0; i < n; i++) if (placed[i]) { placedPts.push(points[i]); placedIdx.push(i); }
      for (const g of pending.slice()) {
        const votes = new Map();
        for (const u of members[g]) {
          for (let k = 0; k < placedIdx.length; k++) {
            const v = placedIdx[k];
            const dx = points[u][0] - points[v][0], dy = points[u][1] - points[v][1];
            const d = Math.hypot(dx, dy);
            if (d > 2.5 * link) continue;
            const f = fit(dx, dy);
            if (f.err >= tolerance) continue;
            const key = (pos[v][0] + f.p - local[u][0]) + "," + (pos[v][1] + f.q - local[u][1]);
            votes.set(key, (votes.get(key) || 0) + 1 / (1 + d / inRow));
          }
        }
        if (!votes.size) continue;
        let bestKey = null, best = 0, total = 0;
        for (const [k, w] of votes) { total += w; if (w > best) { best = w; bestKey = k; } }
        if (best >= 0.6 * total) {
          const [oi, oj] = bestKey.split(",").map(Number);
          for (const u of members[g]) { pos[u] = [local[u][0] + oi, local[u][1] + oj]; placed[u] = 1; }
          pending = pending.filter((x) => x !== g);
          changed = true;
        }
      }
    }
    // Off grid: far from where its placed neighbours put it.
    const fitM = new Float64Array(n).fill(NaN);
    const near = pairsWithin(points, link);
    const nbr = Array.from({ length: n }, () => []);
    for (const [i, j] of near) { nbr[i].push(j); nbr[j].push(i); }
    for (let t = 0; t < n; t++) {
      if (!placed[t]) continue;
      const px = [], py = [];
      for (const v of nbr[t]) {
        if (!placed[v]) continue;
        const di = pos[t][0] - pos[v][0], dj = pos[t][1] - pos[v][1];
        px.push(points[v][0] + di * a[0] + dj * b[0]);
        py.push(points[v][1] + di * a[1] + dj * b[1]);
      }
      if (!px.length) continue;
      const ex = points[t][0] - percentile(px, 50), ey = points[t][1] - percentile(py, 50);
      const u = I[0][0] * ex + I[0][1] * ey, v = I[1][0] * ex + I[1][1] * ey;
      fitM[t] = Math.hypot(ex, ey);
      if (Math.max(Math.abs(u), Math.abs(v)) > 0.4) { placed[t] = 0; pos[t] = null; }
    }
    return { pos, placed, fitM };
  }

  // ------------------------------------------------------------------ elevation (DSM)
  // Ground elevation under the trees: the DSM median (1 m cells) on pixels
  // the RGB classifier calls ground, filled in under the crowns by
  // multi-scale normalized convolution (same as the notebook).
  function terrainModel(surface, ground, w, h, pixel) {
    const step = Math.max(1, Math.round(1.0 / pixel));
    const W = Math.ceil(w / step), H = Math.ceil(h / step);
    const level = new Float32Array(W * H), usable = new Float32Array(W * H);
    const buf = [];
    const levels = [];
    for (let cy = 0; cy < H; cy++) for (let cx = 0; cx < W; cx++) {
      buf.length = 0;
      for (let y = cy * step; y < Math.min(h, (cy + 1) * step); y++) {
        for (let x = cx * step; x < Math.min(w, (cx + 1) * step); x++) {
          const i = y * w + x;
          if (ground[i]) buf.push(surface[i]);
        }
      }
      if (buf.length >= 0.25 * step * step) {
        buf.sort((p, q) => p - q);
        level[cy * W + cx] = buf[buf.length >> 1];
        usable[cy * W + cx] = 1;
        levels.push(level[cy * W + cx]);
      }
    }
    if (levels.length < 10) return null;
    const fallback = percentile(levels, 50);
    const terrain = new Float32Array(W * H).fill(NaN);
    const weighted = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) weighted[i] = level[i] * usable[i];
    for (const sigmaM of [1.5, 3, 6, 12, 24, 48]) {
      const s = sigmaM / (step * pixel);
      const support = gauss(usable, W, H, s), estimate = gauss(weighted, W, H, s);
      for (let i = 0; i < W * H; i++) if (Number.isNaN(terrain[i]) && support[i] > 0.15) terrain[i] = estimate[i] / Math.max(support[i], 1e-6);
    }
    for (let i = 0; i < W * H; i++) if (Number.isNaN(terrain[i])) terrain[i] = fallback;
    // Where hardly any bare ground shows (lush weeds or grass everywhere),
    // the terrain filled in from far away can lie metres above the real
    // ground (on a slope, in a hollow), and every tree there would look
    // too low. The DSM itself shows the ground: its low surface with the
    // trees taken off (morphological opening over 8 m). The terrain never
    // lies above that (plus 0.3 m).
    {
      const lowCell = new Float32Array(W * H).fill(Infinity);
      for (let cy = 0; cy < H; cy++) for (let cx = 0; cx < W; cx++) {
        buf.length = 0;
        for (let y = cy * step; y < Math.min(h, (cy + 1) * step); y++) {
          for (let x = cx * step; x < Math.min(w, (cx + 1) * step); x++) {
            const s = surface[y * w + x];
            if (Number.isFinite(s)) buf.push(s);
          }
        }
        if (buf.length >= 0.25 * step * step) { buf.sort((p, q) => p - q); lowCell[cy * W + cx] = buf[buf.length >> 2]; }
      }
      const R = Math.max(1, Math.round(8.0 / (step * pixel)));
      const pass = (src, horizontal, take, none) => {
        const out = new Float32Array(W * H);
        const L = horizontal ? W : H, M = horizontal ? H : W;
        for (let m = 0; m < M; m++) for (let l = 0; l < L; l++) {
          let best = none;
          for (let k = Math.max(0, l - R); k <= Math.min(L - 1, l + R); k++) {
            const v = src[horizontal ? m * W + k : k * W + m];
            if (Number.isFinite(v)) best = take(best, v);
          }
          out[horizontal ? m * W + l : l * W + m] = best;
        }
        return out;
      };
      const eroded = pass(pass(lowCell, true, Math.min, Infinity), false, Math.min, Infinity);
      const opened = pass(pass(eroded, true, Math.max, -Infinity), false, Math.max, -Infinity);
      for (let i = 0; i < W * H; i++) if (Number.isFinite(opened[i]) && Number.isFinite(lowCell[i]) && opened[i] + 0.3 < terrain[i]) terrain[i] = opened[i] + 0.3;
    }
    const smooth = gauss(terrain, W, H, 1.0 / (step * pixel));
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(H - 1, Math.max(0, (y + 0.5) / step - 0.5)), y0 = Math.floor(fy), y1 = Math.min(H - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(W - 1, Math.max(0, (x + 0.5) / step - 0.5)), x0 = Math.floor(fx), x1 = Math.min(W - 1, x0 + 1), tx = fx - x0;
        out[y * w + x] = (1 - ty) * ((1 - tx) * smooth[y0 * W + x0] + tx * smooth[y0 * W + x1]) + ty * ((1 - tx) * smooth[y1 * W + x0] + tx * smooth[y1 * W + x1]);
      }
    }
    return out;
  }

  // The DSM decides WHAT is a tree (canopy at least 1 m tall), the RGB image
  // decides WHERE the crown edge is (a DSM smears crown edges).
  function elevationRefine(surface, mask, P, valid, w, h, pixel) {
    const n = w * h, area = pixel * pixel;
    const known = new Uint8Array(n);
    let knownCount = 0, validCount = 0;
    for (let i = 0; i < n; i++) {
      if (valid[i]) validCount++;
      if (valid[i] && Number.isFinite(surface[i])) { known[i] = 1; knownCount++; }
    }
    const coverage = knownCount / Math.max(validCount, 1);
    if (coverage < 0.5) return { mask, chm: null, info: { used: false, reason: `the elevation file covers only ${Math.round(100 * coverage)}% of the field` } };

    const low = percentile(sample(surface, 7, (i) => known[i]), 5);
    const isHeight = low >= -1 && low <= 1;
    let chm;
    if (isHeight) {
      chm = Float32Array.from(surface);
    } else {
      const clearance = edt(not(mask), w, h);
      const ground = new Uint8Array(n);
      for (let i = 0; i < n; i++) ground[i] = known[i] && P[i] < 0.2 && clearance[i] * pixel >= 0.6 ? 1 : 0;
      const terrain = terrainModel(surface, ground, w, h, pixel);
      if (!terrain) return { mask, chm: null, info: { used: false, reason: "too few ground pixels to model the terrain" } };
      chm = new Float32Array(n);
      for (let i = 0; i < n; i++) chm[i] = surface[i] - terrain[i];
    }
    for (let i = 0; i < n; i++) if (!known[i]) chm[i] = NaN;

    const under = sample(chm, 3, (i) => mask[i] && Number.isFinite(chm[i]));
    if (under.length && percentile(under, 90) < 1.0) {
      return { mask, chm: null, info: { used: false, reason: "no tree heights under the canopy (terrain-only file, or not the same field)" } };
    }

    const before = mask.reduce((s, v) => s + v, 0);
    const confirmed = new Uint8Array(n);
    for (let i = 0; i < n; i++) confirmed[i] = mask[i] && chm[i] >= 1.0 ? 1 : 0;
    const near = dilate(confirmed, w, h, 0.5 / pixel);
    let out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = mask[i] && (near[i] || !known[i]) ? 1 : 0;
    out = fillSmallHoles(out, w, h, Math.round(4.0 / area));
    out = opening(out, w, h, 0.2 / pixel);

    // Every canopy patch must be a tree: its 90th-percentile height >= 1 m.
    const { labels, count } = label(out, w, h);
    const values = Array.from({ length: count + 1 }, () => []);
    for (let i = 0; i < n; i++) if (labels[i] && Number.isFinite(chm[i])) values[labels[i]].push(chm[i]);
    const keep = new Uint8Array(count + 1);
    let lowPatches = 0;
    for (let l = 1; l <= count; l++) {
      keep[l] = !values[l].length || percentile(values[l], 90) >= 1.0 ? 1 : 0;
      if (!keep[l]) lowPatches++;
    }
    for (let i = 0; i < n; i++) out[i] = labels[i] && keep[labels[i]] ? 1 : 0;
    out = dropSmall(out, w, h, Math.round(2.0 / area));
    for (let i = 0; i < n; i++) if (!valid[i]) out[i] = 0;
    const after = out.reduce((s, v) => s + v, 0);
    return {
      mask: out, chm,
      info: {
        used: true, field_coverage: coverage, is_height_raster: isHeight,
        removed_by_height_m2: (before - after) * area, low_patches_removed: lowPatches,
      },
    };
  }

  // Clear cast shadow trimmed from the crown edges (gentle, as in the
  // notebook): dark AND less green than leaves AND at ground level in the
  // DSM; without a DSM, darker than the field's typical ground shadow.
  function trimShadow(rgba, mask, valid, chm, w, h, pixel, darkY) {
    const n = w * h, area = pixel * pixel;
    const Y = new Float32Array(n), E = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
      Y[i] = 0.299 * R + 0.587 * G + 0.114 * B;
      E[i] = (2 * G - R - B) / (R + G + B + 1);
    }
    const ys = gauss(Y, w, h, 0.25 / pixel), es = gauss(E, w, h, 0.25 / pixel);
    const groundExg = sample(es, 3, (i) => valid[i] && !mask[i] && ys[i] < darkY);
    const canopyExg = sample(es, 3, (i) => mask[i] && ys[i] < darkY);
    const enough = groundExg.length > 300 && canopyExg.length > 300;
    const cut = enough ? 0.5 * (percentile(groundExg, 50) + percentile(canopyExg, 50)) : 0.12;
    const veryDark = chm ? null : (enough ? percentile(sample(ys, 3, (i) => valid[i] && !mask[i] && ys[i] < darkY), 50) : 0.6 * darkY);
    const shadow = new Uint8Array(n);
    let candidates = 0;
    for (let i = 0; i < n; i++) {
      let s = mask[i] && ys[i] < darkY && es[i] < cut;
      if (s) s = chm ? chm[i] < 0.5 : ys[i] < veryDark;  // NaN height: kept
      if (s) { shadow[i] = 1; candidates++; }
    }
    if (!chm && candidates) {
      // Image only: without height a dark leaf can look like shadow, so only
      // the crown edge (1 m) is trimmed, and at most the darkest 3 % of the
      // canopy.
      const inside = edt(mask, w, h);
      let canopyPx = 0;
      const darkness = [];
      for (let i = 0; i < n; i++) {
        if (mask[i]) canopyPx++;
        if (shadow[i] && inside[i] * pixel > 1.0) shadow[i] = 0;
        if (shadow[i]) darkness.push(ys[i]);
      }
      const cap = Math.floor(0.03 * canopyPx);
      if (darkness.length > cap) {
        const limit = cap > 0 ? percentile(darkness, (100 * cap) / darkness.length) : -Infinity;
        for (let i = 0; i < n; i++) if (shadow[i] && !(ys[i] <= limit)) shadow[i] = 0;
      }
    }
    const keepPx = new Uint8Array(n);
    for (let i = 0; i < n; i++) keepPx[i] = mask[i] && !shadow[i] ? 1 : 0;
    let out = opening(keepPx, w, h, 0.2 / pixel);
    const filled = fillSmallHoles(out, w, h, Math.round(1.0 / area));
    for (let i = 0; i < n; i++) if (filled[i] && mask[i]) out[i] = 1;
    out = dropSmall(out, w, h, Math.round(2.0 / area));
    let removed = 0;
    for (let i = 0; i < n; i++) { if (!valid[i]) out[i] = 0; if (mask[i] && !out[i]) removed++; }
    return { mask: out, removed_m2: removed * area };
  }

  // ------------------------------------------------------------------ row alternation
  // Crowns next to each other in a row always get opposite colours, also
  // across a missing tree: the crowns on one side of the gap move one
  // position toward it (next diagonal, other colour). Per row there are two
  // ways to do it; the choice for all rows together with the fewest extra
  // steps in the diagonals (then the fewest moved crowns) is found exactly
  // by dynamic programming over the rows (as in the notebook).
  function alternateAlongRows(pos, alive, stepDir, coordinate = true) {
    const shifted = pos.map((p) => (p ? p.slice() : null));
    const moved = new Uint8Array(pos.length);
    const rows = new Map();
    pos.forEach((p, t) => {
      if (!p || !alive[t]) return;
      if (!rows.has(p[1])) rows.set(p[1], []);
      rows.get(p[1]).push(t);
    });
    const rowIds = [...rows.keys()].sort((p, q) => p - q);
    const optionsFor = (members, row) => {
      members = members.slice().sort((p, q) => pos[p][0] - pos[q][0]);
      const runs = [[members[0]]];
      for (let k = 1; k < members.length; k++) {
        if (pos[members[k]][0] - pos[members[k - 1]][0] > 1) runs.push([]);
        runs[runs.length - 1].push(members[k]);
      }
      const gaps = runs.slice(0, -1).map((run, r) => pos[runs[r + 1][0]][0] - pos[run[run.length - 1]][0]);
      const flip = [0];
      for (const g of gaps) flip.push(flip[flip.length - 1] ^ (g % 2 === 0 ? 1 : 0));
      const patterns = runs.length < 2 ? [flip] : [flip, flip.map((f) => 1 - f)];
      return patterns.map((pattern) => {
        const shift = new Map();
        runs.forEach((run, r) => {
          let s = 0;
          if (pattern[r]) {
            const intoLeft = r > 0 && !pattern[r - 1] && gaps[r - 1] % 2 === 0;
            const intoRight = r < runs.length - 1 && !pattern[r + 1] && gaps[r] % 2 === 0;
            s = intoLeft ? -1 : intoRight ? 1 : r > 0 ? -1 : 1;
          }
          for (const t of run) shift.set(t, s);
        });
        const diag = new Map();
        for (const [t, s] of shift) diag.set((pos[t][0] + s) * stepDir[1] - row * stepDir[0], s);
        let movedCount = 0;
        for (const s of shift.values()) if (s) movedCount++;
        return { shift, diag, moved: movedCount };
      });
    };
    const between = (earlier, later) => {
      let c = 0;
      for (const [k, s] of later.diag) if (earlier.diag.has(k) && earlier.diag.get(k) !== s) c++;
      return c;
    };
    const choices = rowIds.map((row) => optionsFor(rows.get(row), row));
    let extraSteps = 0;
    if (rowIds.length) {
      const cost = [choices[0].map((o) => 0.01 * o.moved)], back = [choices[0].map(() => 0)];
      for (let k = 1; k < rowIds.length; k++) {
        const adjacent = rowIds[k] - rowIds[k - 1] === 1;
        const here = [], prev = [];
        for (const option of choices[k]) {
          let best = 0, bestCost = Infinity;
          choices[k - 1].forEach((p, pi) => {
            const c = cost[k - 1][pi] + (adjacent ? between(p, option) : 0);
            if (c < bestCost) { bestCost = c; best = pi; }
          });
          here.push(bestCost + 0.01 * option.moved);
          prev.push(best);
        }
        cost.push(here); back.push(prev);
      }
      const last = cost[cost.length - 1];
      let pick = last.indexOf(Math.min(...last));
      const picked = new Array(rowIds.length);
      for (let k = rowIds.length - 1; k >= 0; k--) { picked[k] = pick; pick = back[k][pick]; }
      // A moved run may move either way (one position left or right: both
      // give it the other colour, so the colours stay exactly the same). It
      // moves the way the crowns of the rows beside it moved, so the lines
      // do not jog from row to row (iterated, each row against both of its
      // neighbours, until nothing changes).
      const current = rowIds.map((row, k) => choices[k][picked[k]]);
      if (coordinate) {
        const keyOf = (t, s, row) => (pos[t][0] + s) * stepDir[1] - row * stepDir[0];
        const runsOf = rowIds.map((row) => {
          const members = rows.get(row).slice().sort((p, q) => pos[p][0] - pos[q][0]);
          const runs = [[members[0]]];
          for (let k = 1; k < members.length; k++) {
            if (pos[members[k]][0] - pos[members[k - 1]][0] > 1) runs.push([]);
            runs[runs.length - 1].push(members[k]);
          }
          return runs;
        });
        const jogCost = (k, run, s) => {
          let c = 0;
          for (const kk of [k - 1, k + 1]) {
            if (kk < 0 || kk >= rowIds.length || Math.abs(rowIds[kk] - rowIds[k]) !== 1) continue;
            const nd = current[kk].diag;
            for (const t of run) { const key = keyOf(t, s, rowIds[k]); if (nd.has(key)) c += Math.abs(nd.get(key) - s); }
          }
          return c;
        };
        for (let sweep = 0; sweep < 12; sweep++) {
          let changed = 0;
          for (let k = 0; k < rowIds.length; k++) {
            const row = rowIds[k];
            let bestOpt = null, bestCost = 0.01 * current[k].moved;
            for (const run of runsOf[k]) bestCost += jogCost(k, run, current[k].shift.get(run[0]));
            bestCost -= 1e-6;                                   // keep the current choice on a tie
            for (const base of choices[k]) {
              const shift = new Map();
              let c = 0;
              for (const run of runsOf[k]) {
                const s0 = base.shift.get(run[0]);
                if (!s0) { for (const t of run) shift.set(t, 0); c += jogCost(k, run, 0); continue; }
                const cA = jogCost(k, run, s0), cB = jogCost(k, run, -s0);
                const s = cB < cA ? -s0 : s0;
                for (const t of run) shift.set(t, s);
                c += Math.min(cA, cB);
              }
              c += 0.01 * base.moved;
              if (c < bestCost - 1e-9) {
                const diag = new Map();
                for (const [t, s] of shift) diag.set(keyOf(t, s, row), s);
                bestCost = c; bestOpt = { shift, diag, moved: base.moved };
              }
            }
            if (bestOpt) { current[k] = bestOpt; changed++; }
          }
          if (!changed) break;
        }
      }
      rowIds.forEach((row, k) => {
        for (const [t, s] of current[k].shift) if (s) { shifted[t][0] += s; moved[t] = 1; }
        if (k && rowIds[k] - rowIds[k - 1] === 1) extraSteps += between(current[k - 1], current[k]);
      });
    }
    return { shifted, moved, extraSteps };
  }

  // ------------------------------------------------------------------ input
  // Shared by the dashboard and the Kaggle notebook, so both analyse exactly
  // the same pixels: the full-resolution image is averaged onto the analysis
  // grid (every source pixel goes to exactly one grid cell; integer sums, so
  // the order of reading does not matter), and the elevation (DSM) is sampled
  // at the centre of every grid cell.
  const DETAIL_PIXELS = { fast: 3e6, standard: 5e6, fine: 9e6 };

  // Ground size of one image pixel in metres, from its coordinate system.
  function groundPixelSize({ kind, rx, ry, miny, maxy, unitFactor = 1 }) {
    rx = Math.abs(rx); ry = Math.abs(ry);
    if (kind === "geographic") {
      const lat0 = ((miny + maxy) / 2) * Math.PI / 180;
      return { px: rx * 111320 * Math.cos(lat0), py: ry * 110574 };
    }
    if (kind === "webmercator") {
      const k = Math.cos(2 * Math.atan(Math.exp((miny + maxy) / 2 / 6378137)) - Math.PI / 2);
      return { px: rx * k, py: ry * k };
    }
    return { px: rx * unitFactor, py: ry * unitFactor };
  }

  // Analysis grid: at most `budget` pixels on the field (Detail setting).
  function gridSize(width, height, px, py, fieldFraction, budget) {
    const total = Math.min(budget / Math.max(0.05, fieldFraction), 16e6);
    const native = Math.sqrt(px * py);
    const pixel = Math.max(native, Math.sqrt((width * px * height * py) / total), 0.03);
    return {
      W: Math.max(64, Math.round((width * px) / pixel)),
      H: Math.max(64, Math.round((height * py) / pixel)),
      pixel,
    };
  }

  // Field fraction of the image: share of pixels with alpha > 127.
  function countField(alpha) {
    let inside = 0;
    for (let i = 0; i < alpha.length; i++) if (alpha[i] > 127) inside++;
    return inside;
  }

  // Averages full-resolution rows onto the W x H grid. bands = [R, G, B] (+ A).
  // Also the FINE TEXTURE of every cell: the spread (standard deviation) of
  // the brightness over its full-resolution pixels, returned as rgba.fine.
  // Leaves are a mosaic of lit leaves and dark gaps; grass, even in shade,
  // is smooth (the grower: "look drone images deeply").
  function createGrid(width, height, W, H, { hasAlpha = false, nodata = null, bits = 8 } = {}) {
    const n = W * H;
    const sum = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
    const sumYY = new Float64Array(n);
    const good = new Uint32Array(n), all = new Uint32Array(n);
    const colOf = new Int32Array(width);
    for (let c = 0; c < width; c++) colOf[c] = Math.min(W - 1, Math.floor(((c + 0.5) * W) / width));
    const nd = nodata === null || nodata === undefined || Number.isNaN(Number(nodata)) ? null : Number(nodata);
    return {
      addRows(r0, rows, bands) {
        const [R, G, B, A] = bands;
        for (let k = 0; k < rows; k++) {
          const r = r0 + k;
          const o = Math.min(H - 1, Math.floor(((r + 0.5) * H) / height)) * W;
          for (let c = 0; c < width; c++) {
            const s = k * width + c, i = o + colOf[c];
            all[i]++;
            let ok = hasAlpha ? A[s] > 127 : true;
            if (ok && !hasAlpha && nd !== null && R[s] === nd && G[s] === nd && B[s] === nd) ok = false;
            if (!ok) continue;
            good[i]++;
            const r = R[s], g = G[s], b = B[s], y = 0.299 * r + 0.587 * g + 0.114 * b;
            sum[0][i] += r; sum[1][i] += g; sum[2][i] += b; sumYY[i] += y * y;
          }
        }
      },
      finish() {
        const rgba = new Uint8ClampedArray(n * 4);
        const mean = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
        const fine = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          if (good[i]) {
            for (let c = 0; c < 3; c++) mean[c][i] = sum[c][i] / good[i];
            const my = 0.299 * mean[0][i] + 0.587 * mean[1][i] + 0.114 * mean[2][i];
            fine[i] = Math.sqrt(Math.max(sumYY[i] / good[i] - my * my, 0));
          }
          rgba[4 * i + 3] = good[i] * 2 > all[i] ? 255 : 0;
        }
        if (bits > 8) {  // 16-bit: stretch the 1st-99th percentiles to 0-255
          let scale = 0;
          for (let c = 0; c < 3; c++) {
            const vals = [];
            for (let i = 0; i < n; i += 7) if (rgba[4 * i + 3]) vals.push(mean[c][i]);
            vals.sort((p, q) => p - q);
            const lo = vals[Math.floor(0.01 * (vals.length - 1))] || 0, hi = vals[Math.floor(0.99 * (vals.length - 1))] || 1;
            for (let i = 0; i < n; i++) mean[c][i] = ((mean[c][i] - lo) / Math.max(hi - lo, 1e-9)) * 255;
            scale += 255 / Math.max(hi - lo, 1e-9) / 3;
          }
          for (let i = 0; i < n; i++) fine[i] *= scale;
        }
        for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) rgba[4 * i + c] = Math.round(mean[c][i]);
        rgba.fine = fine;
        return rgba;
      },
    };
  }

  // Elevation at the centre of every grid cell (same coordinate system as
  // the image). img/dsm: { left, top, resX, resY } (resY < 0 for north-up);
  // dsm also { data, width, height, nodata }.
  function sampleSurface(dsm, img, width, height, W, H) {
    const spanX = (width * img.resX) / W, spanY = (height * img.resY) / H;
    const nd = dsm.nodata === null || dsm.nodata === undefined ? null : Number(dsm.nodata);
    const surface = new Float32Array(W * H);
    let inside = 0;
    for (let y = 0; y < H; y++) {
      const r = Math.floor((img.top + (y + 0.5) * spanY - dsm.top) / dsm.resY);
      for (let x = 0; x < W; x++) {
        const c = Math.floor((img.left + (x + 0.5) * spanX - dsm.left) / dsm.resX);
        let v = NaN;
        if (r >= 0 && c >= 0 && r < dsm.height && c < dsm.width) {
          v = dsm.data[r * dsm.width + c];
          if (!Number.isFinite(v) || (nd !== null && v === nd) || v < -1e5 || v > 1e5) v = NaN;
        }
        surface[y * W + x] = v;
        if (Number.isFinite(v)) inside++;
      }
    }
    return { surface, inside };
  }

  // ------------------------------------------------------------------ main
  async function analyze(input, opts = {}, progress = () => {}) {
    const step = async (text) => { progress(text); await new Promise((r) => setTimeout(r, 0)); };
    // progress inside a long step (at most about once a second): the page
    // stays responsive and shows how far the step is
    let lastTick = 0;
    const tick = async (text, i, n) => {
      const now = Date.now();
      if (now - lastTick < 800) return;
      lastTick = now;
      await step(`${text} … ${Math.min(99, Math.round((100 * i) / Math.max(1, n)))} %`);
    };
    const { rgba, width: w, height: h, pixel } = input;
    const n = w * h, area = pixel * pixel;
    const design = opts.designFt === undefined ? [20, 40] : opts.designFt;
    const hint = opts.directionHintDeg || 114;

    // Field = mask pixels (alpha) or, without a mask, the image minus empty
    // black / white borders touching the edge.
    await step("Finding the field …");
    let valid = new Uint8Array(n);
    let hasMask = false;
    for (let i = 0; i < n; i++) { valid[i] = rgba[4 * i + 3] > 0 ? 1 : 0; if (!valid[i]) hasMask = true; }
    if (!hasMask || input.noMask) {
      const flat = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
        flat[i] = (R <= 3 && G <= 3 && B <= 3) || (R >= 252 && G >= 252 && B >= 252) ? 1 : 0;
      }
      const { labels, count } = label(flat, w, h);
      const edge = new Uint8Array(count + 1);
      for (let x = 0; x < w; x++) { edge[labels[x]] = 1; edge[labels[(h - 1) * w + x]] = 1; }
      for (let y = 0; y < h; y++) { edge[labels[y * w]] = 1; edge[labels[y * w + w - 1]] = 1; }
      for (let i = 0; i < n; i++) valid[i] = valid[i] && !(labels[i] && edge[labels[i]]) ? 1 : 0;
    }

    // Only part of the image (e.g. the grower's older planting block): an
    // outline in metres (x east, y north from the lower-left corner of the
    // image); everything outside it is left out from the start.
    let areaUsed = null;
    if (opts.area && Array.isArray(opts.area.ring) && opts.area.ring.length >= 3) {
      const ring = opts.area.ring.map(([x, y]) => [Number(x), Number(y)]);
      // (exclude: everything EXCEPT the outline, e.g. the other planting block)
      const keepInside = !opts.area.exclude;
      let kept = 0, before = 0;
      for (let y = 0; y < h; y++) {
        const py = (h - y - 0.5) * pixel;
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (!valid[i]) continue;
          before++;
          if (inside(ring, (x + 0.5) * pixel, py) === keepInside) kept++;
          else valid[i] = 0;
        }
      }
      areaUsed = { name: opts.area.name || null, field_share: before ? kept / before : 0 };
      if (!kept) throw new Error("The area to analyse does not overlap this image.");
    }

    await step("Colour and texture of every pixel …");
    const F = features(rgba, valid, w, h, pixel);

    await step("Learning what pecan canopy looks like in this image …");
    const { seeds, ownExg, thresholds } = harvest(F, valid, w, h, pixel);
    const model = trainQda(F, seeds);

    await step("Finding the pecan canopy (no grass, soil or shadow) …");
    const skip = new Uint8Array(n);
    for (let i = 0; i < n; i++) skip[i] = ownExg[i] < 0.03 && F.Y[i] > thresholds.brightY && F.t050[i] < thresholds.tValley ? 1 : 0;
    let P = predictCanopy(model, valid, skip, n);
    if (opts.debug) { opts.debug("seeds", seeds); opts.debug("P", P); }   // testing only
    P = gauss(P, w, h, 0.2 / pixel);
    let mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) mask[i] = valid[i] && P[i] >= 0.5 ? 1 : 0;
    // Young trees: their canopy pieces are smaller than 2 m² and lower than
    // 1 m in the DSM, so the steps below drop them. They are kept aside and
    // count only where they stand on an empty planting position.
    const small = opts.youngTrees === false ? null : closing(mask, w, h, 0.25 / pixel);
    if (opts.debug && small) opts.debug("small", small);   // testing only
    mask = closing(mask, w, h, 0.25 / pixel);
    mask = opening(mask, w, h, 0.2 / pixel);
    mask = fillSmallHoles(mask, w, h, Math.round(4.0 / area));
    mask = dropSmall(mask, w, h, Math.round(2.0 / area));
    for (let i = 0; i < n; i++) if (!valid[i]) mask[i] = 0;
    for (const k of FEATURES) F[k] = null;
    const rgbCanopyM2 = mask.reduce((s, v) => s + v, 0) * area;
    if (opts.debug) opts.debug("rgbmask", mask);   // testing only

    // Elevation (DSM): only canopy that stands at least 1 m tall is a tree.
    let chm = null, elevation = { used: false, reason: "no elevation file" };
    if (input.surface) {
      await step("Elevation (DSM): tree heights, removing grass and weeds …");
      const refined = elevationRefine(input.surface, mask, P, valid, w, h, pixel);
      mask = refined.mask; chm = refined.chm; elevation = refined.info;
    }
    P = null;

    // Tall sunlit leaves the colour step missed (the grower: "this pecan, one
    // portion of the canopy was not covered by the segmentation"). Light,
    // yellow-green sunlit leaves of a pecan can look unlike the rest of the
    // canopy to the colour step, so a big part of a crown was left out
    // although the elevation model shows it at tree height. Grass is never
    // that tall: green, sunlit (at least as bright as the usual sunlit leaf)
    // canopy standing at least 3 m and over a third of the pecans' usual
    // height, joined to a crown (within 1 m), is canopy. Dark pixels are not
    // added (the elevation model drapes over the shaded gaps between crowns).
    let tallAdded = null, tallPx = null;
    if (chm && opts.tallLeaves !== false) {
      const canH = sample(chm, 3, (i) => mask[i] && Number.isFinite(chm[i]));
      const canY = [];
      for (let i = 0; i < n; i += 3) if (mask[i]) canY.push((rgba[4 * i] + rgba[4 * i + 1] + rgba[4 * i + 2]) / 3);
      if (canH.length > 200 && canY.length > 200) {
        const T = Math.max(3.0, 0.35 * percentile(canH, 75)), sunY = percentile(canY, 35);
        const cand = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          if (mask[i] || !valid[i] || !(chm[i] >= T)) continue;
          const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
          if ((R + G + B) / 3 < sunY || 2 * G - R - B < 0) continue;
          cand[i] = 1;
        }
        // (it fills out a crown: joined to a canopy piece of 4 m² at least,
        // never to a speck - a hedge or a bush at the field edge does not
        // become a crown of its own)
        const mcomp = label(mask, w, h), msize = new Int32Array(mcomp.count + 1);
        for (let i = 0; i < n; i++) if (mcomp.labels[i]) msize[mcomp.labels[i]]++;
        const bigM = new Uint8Array(n), minPx = Math.round(4.0 / area);
        for (let i = 0; i < n; i++) if (mcomp.labels[i] && msize[mcomp.labels[i]] >= minPx) bigM[i] = 1;
        // (touching it: a young tree or a weed standing apart from the crown,
        // even a metre away, is not part of it)
        const nearC = dilate(bigM, w, h, Math.max(1.5, 0.35 / pixel));
        // (and never to a small piece - under 4 m², a young tree as the
        // colour step sees it: its sunlit top is left as it was, so the young
        // tree stays a young tree)
        const smallM = new Uint8Array(n);
        for (let i = 0; i < n; i++) if (mcomp.labels[i] && !bigM[i]) smallM[i] = 1;
        const nearS = dilate(smallM, w, h, 0.5 / pixel);
        const comp = label(cand, w, h);
        const touchC = new Uint8Array(comp.count + 1), touchS = new Uint8Array(comp.count + 1);
        for (let i = 0; i < n; i++) if (comp.labels[i]) { if (nearC[i]) touchC[comp.labels[i]] = 1; if (nearS[i]) touchS[comp.labels[i]] = 1; }
        // (a patch under 1 m² is left as it was: the sunlit top of a young
        // tree standing near a crown is that small; a crown's missed leaves
        // that matter are larger)
        const compPx = new Int32Array(comp.count + 1), minAdd = Math.round(1.0 / area);
        for (let i = 0; i < n; i++) if (comp.labels[i]) compPx[comp.labels[i]]++;
        for (let k = 1; k <= comp.count; k++) if (touchS[k] || compPx[k] < minAdd) touchC[k] = 0;
        let added = 0;
        tallPx = new Uint8Array(n);
        for (let i = 0; i < n; i++) if (comp.labels[i] && touchC[comp.labels[i]]) { mask[i] = 1; tallPx[i] = 1; added++; }
        if (added) mask = fillSmallHoles(mask, w, h, Math.round(1.0 / area));
        tallAdded = { added_m2: Math.round(added * area), height_from_m: Math.round(T * 10) / 10 };
        if (opts.debugTallPx) opts.debugTallPx(tallPx, Uint8Array.from(mask));   // testing only
      }
    }

    let shadowRemoved = 0;
    const trimmedAway = new Uint8Array(n);
    if (opts.removeShadow !== false) {
      await step("Trimming shadow from the crown edges …");
      const trimmed = trimShadow(rgba, mask, valid, chm, w, h, pixel, thresholds.darkY);
      for (let i = 0; i < n; i++) trimmedAway[i] = mask[i] && !trimmed.mask[i] ? 1 : 0;
      mask = trimmed.mask; shadowRemoved = trimmed.removed_m2;
    }

    // Dark ground between the crowns (the grower, zoomed in: "the pecan is
    // visible, why you make it wrong"). In a closed orchard the grass between
    // the trees lies in their shade: dark, smooth green. The elevation model
    // drapes over such a gap (it reads 3 to 5 m there), and in a dense block
    // the colour step takes all of it for canopy, so the crowns came out far
    // bigger than the leaves. The pecan canopy is the leaves one sees: bright
    // leaf clumps with small dark gaps between them. Canopy darker than half
    // the brightness of the sunlit leaves around it (90th percentile of the
    // canopy within about 40 m) AND in a dark patch over 1.2 m across is
    // ground, not leaves, and is left out; dark gaps inside a crown narrower
    // than that stay, and so does the high part of every crown (over three
    // quarters of the highest canopy within 3 m in the elevation model).
    let darkGround = null;
    if (opts.darkGapTrim !== false) {
      const Yg = new Float32Array(n);
      for (let i = 0; i < n; i++) Yg[i] = 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
      const B = Math.max(16, Math.round(40 / pixel)), bw = Math.ceil(w / B), bh = Math.ceil(h / B);
      const allY = sample(Yg, 7, (i) => mask[i]);
      const globalP90 = allY.length ? percentile(allY, 90) : 0;
      const p90 = new Float32Array(bw * bh);
      for (let by = 0; by < bh; by++) for (let bx = 0; bx < bw; bx++) {
        const vals = [];
        for (let y = by * B; y < Math.min(h, (by + 1) * B); y += 2) for (let x = bx * B; x < Math.min(w, (bx + 1) * B); x += 2) { const i = y * w + x; if (mask[i]) vals.push(Yg[i]); }
        p90[by * bw + bx] = vals.length >= 200 ? percentile(vals, 90) : globalP90;
      }
      // (block values blended between block centres)
      const p90At = (x, y) => {
        const fx = Math.min(bw - 1, Math.max(0, x / B - 0.5)), fy = Math.min(bh - 1, Math.max(0, y / B - 0.5));
        const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(bw - 1, x0 + 1), y1 = Math.min(bh - 1, y0 + 1), ax = fx - x0, ay = fy - y0;
        return (1 - ay) * ((1 - ax) * p90[y0 * bw + x0] + ax * p90[y0 * bw + x1]) + ay * ((1 - ax) * p90[y1 * bw + x0] + ax * p90[y1 * bw + x1]);
      };
      // Leaves: with the full-resolution image, canopy whose FINE TEXTURE
      // (brightness spread within the cell over its mean) is that of leaves,
      // the threshold learnt in this image between the smooth grass and the
      // leaves (lowest point of the histogram between them, 0.08 to 0.25);
      // without it, canopy at least 60 % as bright as the sunlit leaves
      // around. The crown is where leaves lie close together: gaps under
      // 1.2 m between them closed.
      const fineIn = input.fine || (rgba && rgba.fine) || null;
      const fine = fineIn && fineIn.length === n && opts.fineTexture !== false ? fineIn : null;
      const leaf = new Uint8Array(n);
      let leafRule = "brightness", cvCut = null;
      // (learnt in this image: shaded ground well away from the canopy (dark,
      // green, over 1.5 m from it) against the upper crowns (over 70 % of the
      // highest canopy within 3 m in the elevation model); each described by
      // its brightness, fine texture (3 x 3 median), greenness and
      // yellowness; a cell is leaves where the crowns' description fits it
      // better than the shaded ground's)
      let learnt = null;
      if (fine && chm && opts.leafModel !== false) {
        const cvRaw = new Float32Array(n);
        for (let i = 0; i < n; i++) cvRaw[i] = valid[i] ? fine[i] / (Yg[i] + 1) : 0;
        const cvM = median3(cvRaw, w, h);
        const feat = (i) => {
          const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2], y = Yg[i];
          return [Math.log1p(y), Math.log(cvM[i] + 0.01), (2 * G - R - B) / (R + G + B + 1), ((R + G) / 2 - B) / (y + 1)];
        };
        const away = edt(not(mask), w, h);
        const darkYf = percentile(sample(Yg, 5, (i) => valid[i]), 30);
        const T = Math.max(2, Math.round(3 / pixel)), tw = Math.ceil(w / T), th = Math.ceil(h / T);
        const bmax = new Float32Array(tw * th);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x, v = chm[i]; if (mask[i] && Number.isFinite(v)) { const k = ((y / T) | 0) * tw + ((x / T) | 0); if (v > bmax[k]) bmax[k] = v; } }
        const top3 = (x, y) => { const bx = (x / T) | 0, by = (y / T) | 0; let m = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const X = bx + dx, Yb = by + dy; if (X >= 0 && Yb >= 0 && X < tw && Yb < th && bmax[Yb * tw + X] > m) m = bmax[Yb * tw + X]; } return m; };
        // (also the OPEN ground in the sun, grass and soil well away from
        // the canopy: the grower, "never count grass": sunlit grass beside a
        // crown is not leaves either)
        const groundI = [], coreI = [], openI = [];
        for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
          const i = y * w + x;
          if (!valid[i]) continue;
          if (!mask[i]) {
            const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
            if (away[i] * pixel > 1.5 && Yg[i] < darkYf && (2 * G - R - B) / (R + G + B + 1) > 0.02) groundI.push(i);
            else if (away[i] * pixel > 1.5 && Yg[i] >= darkYf && (!Number.isFinite(chm[i]) || chm[i] < 0.5)) openI.push(i);
          } else if (Number.isFinite(chm[i])) {
            const tp = top3(x, y);
            if (tp > 3 && chm[i] >= 0.7 * tp) coreI.push(i);
          }
        }
        const fitG = (list) => {
          let L = list;
          if (L.length > 20000) { const step = L.length / 20000; L = Array.from({ length: 20000 }, (_, k) => list[Math.floor(k * step)]); }
          const k = 4, mu = new Float64Array(k), C = new Float64Array(k * k);
          const rows = L.map(feat);
          for (const r of rows) for (let a2 = 0; a2 < k; a2++) mu[a2] += r[a2] / rows.length;
          for (const r of rows) for (let a2 = 0; a2 < k; a2++) for (let b2 = 0; b2 < k; b2++) C[a2 * k + b2] += (r[a2] - mu[a2]) * (r[b2] - mu[b2]) / rows.length;
          for (let a2 = 0; a2 < k; a2++) C[a2 * k + a2] += 1e-4;
          const inv = invertSym(C, k);
          return inv && { mu, Ci: inv.inv, ld: inv.logdet };
        };
        if (groundI.length >= 500 && coreI.length >= 500) {
          const mG = fitG(groundI), mL = fitG(coreI);
          // (tested 2026-12-12: young pecans in the sun read as sunlit grass
          // and were lost, so it is OFF unless opts.openGround is true)
          const mO = opts.openGround === true && openI.length >= 500 ? fitG(openI) : null;
          if (mG && mL) {
            const llOf = (m, f) => { let q = 0; const d = f.map((v, a2) => v - m.mu[a2]); for (let a2 = 0; a2 < 4; a2++) for (let b2 = 0; b2 < 4; b2++) q += d[a2] * m.Ci[a2 * 4 + b2] * d[b2]; return -0.5 * (q + m.ld); };
            for (let i = 0; i < n; i++) if (mask[i]) { const f = feat(i), lL = llOf(mL, f); if (lL >= llOf(mG, f) && (!mO || lL >= llOf(mO, f))) leaf[i] = 1; }
            learnt = { shaded_ground_cells: groundI.length, crown_cells: coreI.length, sunlit_ground_cells: mO ? openI.length : 0 };
            leafRule = "brightness_texture_colour_learnt";
          }
        }
      }
      if (learnt) {
        // (leaves found by the learnt description)
      } else if (fine) {
        const cv = new Float32Array(n);
        for (let i = 0; i < n; i++) cv[i] = valid[i] ? fine[i] / (Yg[i] + 1) : 0;
        const cvS = gauss(cv, w, h, 0.3 / pixel);
        cvCut = histogramValley(sample(cvS, 3, (i) => mask[i]), 0, 0.5);
        if (cvCut === null || !(cvCut >= 0.08 && cvCut <= 0.25)) cvCut = 0.14;
        if (opts.leafTexture) cvCut = opts.leafTexture;
        for (let i = 0; i < n; i++) if (mask[i] && cvS[i] >= cvCut) leaf[i] = 1;
        leafRule = "fine_texture";
      } else {
        const brightShare = opts.leafShare ?? 0.6;
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (mask[i] && Yg[i] >= brightShare * p90At(x, y)) leaf[i] = 1; }
      }
      // (gaps between leaves closed: under 0.8 m with the learnt leaves,
      // under 1.2 m otherwise; dark holes inside a crown under 6 m² filled)
      let leafy = closing(leaf, w, h, (opts.darkGapWidth ?? (learnt ? 0.8 : 1.2)) / 2 / pixel);
      if (!fine) leafy = dilate(leafy, w, h, 0.2 / pixel);
      if (learnt) {
        const filledL = fillSmallHoles(leafy, w, h, Math.round(6.0 / area));
        for (let i = 0; i < n; i++) if (filledL[i] && mask[i]) leafy[i] = 1;
      }
      const wide = new Uint8Array(n);
      for (let i = 0; i < n; i++) wide[i] = mask[i] && !leafy[i] ? 1 : 0;
      // the highest canopy within 3 m (block maxima over 3 m, then 3 x 3 blocks)
      let topNear = null;
      if (chm) {
        const T = Math.max(2, Math.round(3 / pixel)), tw = Math.ceil(w / T), th = Math.ceil(h / T);
        const bmax = new Float32Array(tw * th);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x, v = chm[i]; if (mask[i] && Number.isFinite(v)) { const k = ((y / T) | 0) * tw + ((x / T) | 0); if (v > bmax[k]) bmax[k] = v; } }
        topNear = (x, y) => {
          const bx = (x / T) | 0, by = (y / T) | 0;
          let m = 0;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const X = bx + dx, Y = by + dy; if (X >= 0 && Y >= 0 && X < tw && Y < th && bmax[Y * tw + X] > m) m = bmax[Y * tw + X]; }
          return m;
        };
      }
      let removed = 0;
      const out = Uint8Array.from(mask);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!wide[i]) continue;
        if (topNear && Number.isFinite(chm[i]) && chm[i] >= 0.75 * topNear(x, y)) continue;
        out[i] = 0;
      }
      let cleaned = opening(out, w, h, 0.2 / pixel);
      const filled = fillSmallHoles(cleaned, w, h, Math.round(1.0 / area));
      for (let i = 0; i < n; i++) if (filled[i] && out[i]) cleaned[i] = 1;
      cleaned = dropSmall(cleaned, w, h, Math.round(2.0 / area));
      for (let i = 0; i < n; i++) { if (!valid[i]) cleaned[i] = 0; if (mask[i] && !cleaned[i]) { removed++; trimmedAway[i] = 1; } }
      mask = cleaned;
      darkGround = { removed_m2: Math.round(removed * area), share_of_canopy: rgbCanopyM2 > 0 ? Math.round((1000 * removed * area) / rgbCanopyM2) / 1000 : 0, leaves_by: leafRule, leaf_texture_from: cvCut === null ? null : Math.round(cvCut * 1000) / 1000, learnt_from: learnt };
      if (opts.debug) opts.debug("darkgap", wide);   // testing only
    }

    await step("Splitting the canopy into crowns …");
    let score, md, peakMin;
    if (chm) {
      // Treetops = local maxima of the smoothed canopy height model.
      const height = new Float32Array(n);
      for (let i = 0; i < n; i++) height[i] = mask[i] && Number.isFinite(chm[i]) ? chm[i] : 0;
      score = gauss(height, w, h, 0.5 / pixel);
      md = Math.max(1, Math.round(2.5 / pixel));
      peakMin = 1.0;
    } else {
      const dist = edt(mask, w, h);
      for (let i = 0; i < n; i++) dist[i] *= pixel;
      score = gauss(dist, w, h, 0.35 / pixel);
      md = Math.max(1, Math.round(3.0 / pixel));
      peakMin = 0.35;
    }
    const mx = maxFilter(score, w, h, md);
    let peaks = [];
    for (let i = 0; i < n; i++) if (mask[i] && score[i] >= mx[i] && score[i] > peakMin) peaks.push(i);
    peaks.sort((p, q) => score[q] - score[p]);
    const taken = new Map(), cell = md;
    const kept = [];
    for (const i of peaks) {
      const x = i % w, y = (i / w) | 0, cx = Math.floor(x / cell), cy = Math.floor(y / cell);
      let ok = true;
      for (let dx = -1; dx <= 1 && ok; dx++) for (let dy = -1; dy <= 1 && ok; dy++) {
        for (const j of taken.get((cx + dx) + "," + (cy + dy)) || []) {
          const jx = j % w, jy = (j / w) | 0;
          if ((jx - x) ** 2 + (jy - y) ** 2 < md * md) { ok = false; break; }
        }
      }
      if (!ok) continue;
      kept.push(i);
      const key = cx + "," + cy;
      if (!taken.has(key)) taken.set(key, []);
      taken.get(key).push(i);
    }
    const markers = new Int32Array(n);
    kept.forEach((i, k) => { markers[i] = k + 1; });
    const comp = label(mask, w, h);
    const seeded = new Uint8Array(comp.count + 1), bestAt = new Int32Array(comp.count + 1).fill(-1);
    for (let i = 0; i < n; i++) {
      const c = comp.labels[i];
      if (!c) continue;
      if (markers[i]) seeded[c] = 1;
      if (bestAt[c] < 0 || score[i] > score[bestAt[c]]) bestAt[c] = i;
    }
    const tops = kept.slice();
    for (let c = 1; c <= comp.count; c++) if (!seeded[c] && bestAt[c] >= 0) { tops.push(bestAt[c]); markers[bestAt[c]] = tops.length; }
    let labels = watershed(score, markers, mask, w, h);
    // (leaves added for their height only complete a crown the colour step
    // found: a "crown" made of them (4 in 5 of its pixels, or less than
    // 2 m² of its own besides) - the elevation model can read
    // tree height over grass beside a big tree, or over a hedge at the field
    // edge - is no pecan, and those added pixels go back out)
    if (tallPx && tallAdded) {
      const totL = new Int32Array(tops.length + 1), addL = new Int32Array(tops.length + 1);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l) { totL[l]++; if (tallPx[i]) addL[l]++; } }
      let back = 0, crownsB = 0;
      const own2 = Math.round(2.0 / area), gone = new Uint8Array(tops.length + 1);
      for (let l = 1; l <= tops.length; l++) if (addL[l] && (addL[l] >= 0.8 * totL[l] || totL[l] - addL[l] < own2)) { gone[l] = 1; crownsB++; }
      if (crownsB) for (let i = 0; i < n; i++) {
        const l = labels[i];
        if (l && tallPx[i] && gone[l]) { labels[i] = 0; mask[i] = 0; back++; }
      }
      tallAdded.not_a_crown_of_their_own_m2 = Math.round(back * area);
      tallAdded.pieces_taken_back = crownsB;
      tallAdded.added_m2 = Math.max(0, tallAdded.added_m2 - tallAdded.not_a_crown_of_their_own_m2);
    }

    // Crown table.
    const pts = tops.map((i) => [((i % w) + 0.5) * pixel, (h - ((i / w) | 0) - 0.5) * pixel]);
    const scores = tops.map((i) => score[i]);
    const count = tops.length;
    const sizes = new Int32Array(count + 1);
    for (let i = 0; i < n; i++) sizes[labels[i]]++;

    await step("Measuring the planting grid …");
    const eligible = Array.from({ length: count }, (_, t) => sizes[t + 1] * area >= 2.0);
    const gridPts = pts.filter((_, t) => eligible[t]);
    const gridIdx = pts.map((_, t) => t).filter((t) => eligible[t]);
    let { a, b } = measureGrid(gridPts, design, { checkRows: opts.checkRows, debug: opts.debugGrid });
    const pos = Array.from({ length: count }, () => null);
    let latticeInfo = null, fitMs = [], phaseAt = null;
    if (opts.latticeFit !== false) {
      // one planting grid for the whole field, fitted on the crown centres
      // (closer to the trunk than the highest point of a big old crown)
      const sx = new Float64Array(count + 1), sy = new Float64Array(count + 1);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const l = labels[y * w + x]; if (l) { sx[l] += x; sy[l] += y; } }
      const centres = gridIdx.map((t) => [((sx[t + 1] / sizes[t + 1]) + 0.5) * pixel, (h - sy[t + 1] / sizes[t + 1] - 0.5) * pixel]);
      const L = fitLattice(centres, a, b, design);
      a = L.a; b = L.b;
      latticeInfo = L.info; phaseAt = L.phaseAt;
      if (opts.debugGrid) opts.debugGrid({ lattice: L.info, a, b });   // testing only
      gridIdx.forEach((t, k) => {
        const pl = L.place[k];
        if (Math.abs(pl.du) <= 0.4 && Math.abs(pl.dv) <= 0.3) pos[t] = [pl.p, pl.q];
        // (how exactly the trees stand on the field's grid: sets the search
        // radius for young trees, as it always has)
        const pf = L.placeField[k];
        fitMs.push(Math.hypot(pf.du * a[0] + pf.dv * b[0], pf.du * a[1] + pf.dv * b[1]));
      });
    } else {
      const gp = gridPositions(gridPts, a, b);
      gridIdx.forEach((t, k) => { if (gp.placed[k]) pos[t] = gp.pos[k]; });
      fitMs = Array.from(gp.fitM);
    }
    // A tree whose top is a little off its planting position (a big or
    // leaning crown) takes the nearest empty position, as its placed
    // neighbours see it, instead of being merged into a neighbour.
    {
      const I0 = inv2(a, b), taken0 = new Set();
      const placedT = [];
      for (let t = 0; t < count; t++) if (pos[t]) { taken0.add(pos[t][0] + "," + pos[t][1]); placedT.push(t); }
      const medSize = percentile(placedT.map((t) => sizes[t + 1]), 50) || 1;
      const cand = [];
      for (let t = 0; t < count; t++) {
        if (pos[t] || !eligible[t] || sizes[t + 1] < 0.25 * medSize) continue;
        const near = placedT.map((s) => [Math.hypot(pts[s][0] - pts[t][0], pts[s][1] - pts[t][1]), s]).sort((p, q) => p[0] - q[0]).slice(0, 6);
        if (near.length < 2 || near[0][0] > 3 * len(b)) continue;
        const us = [], vs = [];
        for (const [, s] of near) {
          const ex = pts[t][0] - pts[s][0], ey = pts[t][1] - pts[s][1];
          us.push(pos[s][0] + I0[0][0] * ex + I0[0][1] * ey);
          vs.push(pos[s][1] + I0[1][0] * ex + I0[1][1] * ey);
        }
        const u = percentile(us, 50), v = percentile(vs, 50), p = Math.round(u), q = Math.round(v);
        if (Math.abs(v - q) > 0.3 || Math.abs(u - p) > 0.5) continue;
        cand.push({ t, p, q, err: Math.abs(u - p) });
      }
      cand.sort((x, y) => x.err - y.err);
      for (const c of cand) {
        const key = c.p + "," + c.q;
        if (taken0.has(key)) continue;
        taken0.add(key);
        pos[c.t] = [c.p, c.q];
      }
    }

    // Only part of the field (the grower's choice): the N planted rows
    // counted from one side, e.g. the 25 eastern rows. Everything past the
    // middle of the alley after the last chosen row is left out (not
    // counted, not coloured, no lines). The rows are those of the planting
    // grid measured on the whole image.
    let rowsKept = null, validField = null, fullRowSpan = null, fullPlaces = null;
    if (opts.rows && opts.rows.count > 0 && opts.rows.side) {
      const side = String(opts.rows.side).toLowerCase();
      const sv = { east: [1, 0], west: [-1, 0], north: [0, 1], south: [0, -1] }[side];
      const ah = [a[0] / len(a), a[1] / len(a)];
      let ac = [-ah[1], ah[0]];
      if (sv && ac[0] * sv[0] + ac[1] * sv[1] < 0) ac = [-ac[0], -ac[1]];
      const facing = sv ? ac[0] * sv[0] + ac[1] * sv[1] : 0;
      if (!sv || facing < 0.5) {
        rowsKept = { side, count: opts.rows.count, applied: false, reason: sv ? `the rows run towards the ${side}, so rows cannot be counted from that side` : "unknown side" };
      } else {
        const cOf = (p) => p[0] * ac[0] + p[1] * ac[1], uOf = (p) => p[0] * ah[0] + p[1] * ah[1];
        const byQ = new Map();
        for (let t = 0; t < count; t++) if (pos[t]) { const q = pos[t][1]; if (!byQ.has(q)) byQ.set(q, []); byQ.get(q).push(t); }
        const rowList = [...byQ].filter(([, ts]) => ts.length >= 2).map(([q, ts]) => [q, percentile(ts.map((t) => cOf(pts[t])), 50), ts]).sort((p, q) => q[1] - p[1]);
        const N = Math.min(opts.rows.count, rowList.length);
        rowsKept = { side, count: N, rows_found: rowList.length, applied: N < rowList.length };
        if (N < rowList.length) {
          // the middle of the alley between row N and row N+1 (fitted along
          // the rows, so a slight tilt of the rows is followed)
          const fitRow = (ts) => {
            let su = 0, sc = 0, suu = 0, suc = 0;
            for (const t of ts) { const u = uOf(pts[t]), c = cOf(pts[t]); su += u; sc += c; suu += u * u; suc += u * c; }
            const m = ts.length, d = m * suu - su * su;
            const k = ts.length >= 6 && Math.abs(d) > 1e-6 ? (m * suc - su * sc) / d : 0;
            return [sc / m - (k * su) / m, k];
          };
          const [c1, k1] = fitRow(rowList[N - 1][2]), [c2, k2] = fitRow(rowList[N][2]);
          const cutAt = (u) => 0.5 * (c1 + k1 * u + c2 + k2 * u);
          const keepRows = new Set(rowList.slice(0, N).map((r) => r[0]));
          const outside = (p) => cOf(p) < cutAt(uOf(p));
          // (the diagonals are still drawn on to the edge of the whole field,
          // through the planting places of the rows left out)
          validField = valid.slice();
          fullPlaces = [];
          for (let t = 0; t < count; t++) if (pos[t]) fullPlaces.push(pos[t].slice());
          for (let t = 0; t < count; t++) if (pos[t]) fullRowSpan = fullRowSpan ? [Math.min(fullRowSpan[0], pos[t][1]), Math.max(fullRowSpan[1], pos[t][1])] : [pos[t][1], pos[t][1]];
          const gone = new Uint8Array(count + 1);
          for (let t = 0; t < count; t++) {
            if (pos[t] ? !keepRows.has(pos[t][1]) : outside(pts[t])) { gone[t + 1] = 1; pos[t] = null; eligible[t] = false; }
          }
          // (a kept crown reaching a little past the cut stays whole)
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const i = y * w + x, l = labels[i];
            if (gone[l]) { labels[i] = 0; mask[i] = 0; if (small) small[i] = 0; }
            if (!(l && !gone[l]) && outside([(x + 0.5) * pixel, (h - y - 0.5) * pixel])) { valid[i] = 0; mask[i] = 0; if (small) small[i] = 0; }
          }
          rowsKept.cut_m = cutAt(0);
        }
      }
    }

    // Earlier thinning: the planting positions inside the rows where no tree
    // stands (bare ground at the place) are counted for each colour of the
    // two diagonal patterns. Where an earlier thinning took out one colour
    // (e.g. Register), most of them are of that colour: the diagonals then
    // follow that pattern, and the new thinning goes on with it.
    const mod2 = (k) => ((k % 2) + 2) % 2;
    const classOf = (style, p, q) => (style === "oblique" ? mod2(p) : mod2(p + q));
    let established = null;
    if (latticeInfo) {
      const spotOf = (p, q) => {
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const u = p + ph[0], v = q + ph[1]; xy = [u * a[0] + v * b[0], u * a[1] + v * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        return xy;
      };
      const occ = new Set(), span = new Map();
      for (let t = 0; t < count; t++) if (pos[t]) {
        const [p, q] = pos[t];
        occ.add(p + "," + q);
        const r = span.get(q);
        span.set(q, r ? [Math.min(r[0], p), Math.max(r[1], p)] : [p, p]);
      }
      const rr = Math.max(1, Math.round((0.15 * len(a)) / pixel));
      const counts = { true: [0, 0], oblique: [0, 0] }, perRow = new Map();
      let bare = 0;
      for (const [q, [p0, p1]] of span) for (let p = p0 + 1; p < p1; p++) {
        if (occ.has(p + "," + q)) continue;
        const [x, y] = spotOf(p, q);
        const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
        if (c < rr || r < rr || c >= w - rr || r >= h - rr || !valid[r * w + c]) continue;
        let canopy = 0, tot = 0;
        for (let dy = -rr; dy <= rr; dy++) for (let dx = -rr; dx <= rr; dx++) { if (dx * dx + dy * dy > rr * rr) continue; tot++; if (mask[(r + dy) * w + c + dx]) canopy++; }
        if (canopy > 0.25 * tot) continue;   // covered: not known to be empty
        bare++;
        counts.true[classOf("true", p, q)]++;
        counts.oblique[classOf("oblique", p, q)]++;
        if (!perRow.has(q)) perRow.set(q, { true: [0, 0], oblique: [0, 0] });
        perRow.get(q).true[classOf("true", p, q)]++;
        perRow.get(q).oblique[classOf("oblique", p, q)]++;
      }
      // The whole field, or a run of neighbouring rows (at least 8): an
      // earlier thinning may have been done in one part of the field only
      // (e.g. the northern rows of Register).
      let best = null;
      const rowIds = [...perRow.keys()].sort((p, q) => p - q);
      const windows = [[0, rowIds.length - 1]];
      for (let i = 0; i < rowIds.length; i++) for (let j = i + 7; j < rowIds.length; j++) windows.push([i, j]);
      for (const style of ["true", "oblique"]) for (const [i, j] of windows) {
        let c0 = 0, c1 = 0;
        for (let k = i; k <= j; k++) { const e = perRow.get(rowIds[k])[style]; c0 += e[0]; c1 += e[1]; }
        // (clearly more than chance: trees that died at random fall half on
        // each colour; z = difference / sqrt(count) at least 3.5, or 4 for a
        // part of the field, which is one of many tried)
        const nE = c0 + c1, share = nE ? Math.max(c0, c1) / nE : 0;
        const z = nE ? Math.abs(c0 - c1) / Math.sqrt(nE) : 0;
        const whole = i === 0 && j === rowIds.length - 1;
        if (nE >= 15 && share >= (whole ? 0.7 : 0.75) && z >= (whole ? 3.5 : 4) && (!best || z > best.z)) best = { style, cls: c0 >= c1 ? 0 : 1, share, z, empty: nE, rows: j - i + 1, whole, qLo: rowIds[i], qHi: rowIds[j] };
      }
      established = { bare_positions: bare, counts, found: best };
    }
    const thinnedClass = established && established.found ? established.found : null;

    // Label helpers.
    const relabel = (from, to) => {
      const map = new Int32Array(count + 1);
      for (let l = 0; l <= count; l++) map[l] = l;
      for (const [f, t] of from.map((f, k) => [f, to[k]])) map[f] = t;
      for (let i = 0; i < n; i++) if (labels[i]) labels[i] = map[labels[i]];
    };

    // One crown per planting position: crowns on the same site merge.
    await step("One crown per planting position …");
    const siteOf = (p) => p[0] + "," + p[1];
    const sites = new Map();
    for (let t = 0; t < count; t++) if (pos[t]) {
      const k = siteOf(pos[t]);
      if (!sites.has(k)) sites.set(k, []);
      sites.get(k).push(t);
    }
    const alive = new Uint8Array(count).fill(1);
    const from = [], to = [];
    const pieces = new Int32Array(count).fill(1);
    for (const list of sites.values()) {
      if (list.length < 2) continue;
      const keep = list.reduce((p, q) => (scores[q] > scores[p] ? q : p));
      for (const t of list) if (t !== keep) { from.push(t + 1); to.push(keep + 1); alive[t] = 0; pieces[keep]++; }
    }
    // Off-grid pieces touching a tree of the grid within one tree spacing join it.
    const inRow = len(a);
    const touching = new Map();
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x, l = labels[i];
      if (!l) continue;
      for (const j of [x < w - 1 ? i + 1 : -1, y < h - 1 ? i + w : -1]) {
        if (j < 0) continue;
        const m = labels[j];
        if (!m || m === l) continue;
        for (const [p, q] of [[l, m], [m, l]]) {
          if (!touching.has(p)) touching.set(p, new Set());
          touching.get(p).add(q);
        }
      }
    }
    const resolve = new Int32Array(count + 1);
    for (let l = 0; l <= count; l++) resolve[l] = l;
    from.forEach((f, k) => { resolve[f] = to[k]; });
    for (let t = 0; t < count; t++) {
      if (pos[t] || !alive[t] || !eligible[t]) continue;
      const near = [...(touching.get(t + 1) || [])].map((l) => resolve[l] - 1).filter((s) => s >= 0 && pos[s] && alive[s]
        && Math.hypot(pts[s][0] - pts[t][0], pts[s][1] - pts[t][1]) < inRow);
      if (!near.length) continue;
      const keep = near.reduce((p, q) => (Math.hypot(pts[q][0] - pts[t][0], pts[q][1] - pts[t][1]) < Math.hypot(pts[p][0] - pts[t][0], pts[p][1] - pts[t][1]) ? q : p));
      from.push(t + 1); to.push(keep + 1); alive[t] = 0; pieces[keep]++;
    }
    relabel(from, to);

    // After the pieces of a tree are joined, the middle of the whole crown
    // says where the tree stands: a crown whose middle lies nearer to an
    // EMPTY neighbouring place than to its own (its highest point leaned
    // over to one side) takes that place, so it gets that place's colour.
    let replaced = 0, replaceKeptOnOwnDot = 0;
    const vacated = new Set();
    // (the dot of a planting place on the map, and the share of the ground
    // within a small circle around it under the given crown)
    const dotXY = (p, q) => {
      let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
      for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
      return xy;
    };
    // (the diagonal of the lines drawn below: one row across and one place
    // along - two for the "oblique" style - the one nearest to the hint;
    // the points of the diagonal through place (p, q) are (p + m t, q + s t))
    const [diagM, diagS] = (() => {
      const angleE = (v) => ((Math.atan2(-v[1], v[0]) * 180) / Math.PI + 360) % 180;
      const gapE = (deg) => { const g = Math.abs(deg - hint) % 180; return Math.min(g, 180 - g); };
      const styleE = opts.diagonalStyle && opts.diagonalStyle !== "auto" ? opts.diagonalStyle : (thinnedClass ? thinnedClass.style : "true");
      const mE = styleE === "oblique" ? 2 : 1;
      return [mE, [[[mE * a[0] + b[0], mE * a[1] + b[1]], 1], [[mE * a[0] - b[0], mE * a[1] - b[1]], -1]].sort((p, q) => gapE(angleE(p[0])) - gapE(angleE(q[0])))[0][1]];
    })();
    const latXY = (u0, v0) => {
      let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
      for (let it = 0; it < 2; it++) { const uu = u0 + ph[0], vv = v0 + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
      return xy;
    };
    const dotCover = (L, p, q) => {
      const S = dotXY(p, q), rc = Math.max(1.5 * pixel, 0.12 * inRow), rp = Math.ceil(rc / pixel);
      const c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
      let tot = 0, cov = 0;
      for (let dy = -rp; dy <= rp; dy++) for (let dx = -rp; dx <= rp; dx++) {
        if ((dx * dx + dy * dy) * pixel * pixel > rc * rc) continue;
        const yy = r0 + dy, xx = c0 + dx;
        if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
        tot++;
        if (labels[yy * w + xx] === L) cov++;
      }
      return tot ? cov / tot : 0;
    };
    if (latticeInfo && opts.replaceByCentre !== false) {
      const Ir = inv2(a, b);
      const sx = new Float64Array(count + 1), sy = new Float64Array(count + 1), sn = new Float64Array(count + 1);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const l = labels[y * w + x]; if (l) { sx[l] += x; sy[l] += y; sn[l]++; } }
      const taken = new Set();
      for (let t = 0; t < count; t++) if (pos[t] && alive[t]) taken.add(pos[t][0] + "," + pos[t][1]);
      const moves = [];
      for (let t = 0; t < count; t++) {
        if (!pos[t] || !alive[t] || !sn[t + 1]) continue;
        const cxm = ((sx[t + 1] / sn[t + 1]) + 0.5) * pixel, cym = (h - sy[t + 1] / sn[t + 1] - 0.5) * pixel;
        const phC = phaseAt(cxm, cym);
        const fu = Ir[0][0] * cxm + Ir[0][1] * cym - phC[0], fv = Ir[1][0] * cxm + Ir[1][1] * cym - phC[1];
        const p = Math.round(fu), q = Math.round(fv);
        if (p === pos[t][0] && q === pos[t][1]) continue;
        // (only to a neighbouring place along the row, and only when the
        // middle is clearly there: more than 0.6 of a step from its own place;
        // from 0.5 when its top (over the trunk) stands on that place too)
        const phT = phaseAt(pts[t][0], pts[t][1]);
        const fuT = Ir[0][0] * pts[t][0] + Ir[0][1] * pts[t][1] - phT[0];
        const clear = Math.abs(fu - pos[t][0]) >= 0.6 || (Math.abs(fu - pos[t][0]) > 0.5 && Math.round(fuT) === p);
        if (opts.debugReplace) opts.debugReplace({ x: cxm, y: cym, own: pos[t], fu, fuT, p, q, clear, taken: taken.has(p + "," + q) });   // testing only
        if (q !== pos[t][1] || Math.abs(p - pos[t][0]) !== 1 || !clear) continue;
        // (a crown still over its own dot stays there: it covers two dots,
        // so it is two trees - the canopy of the other dot is cut off for
        // that dot's own tree by the spacing, below; the user: "each dot
        // means a pecan canopy")
        if (opts.dotSeeds !== false && phaseAt && dotCover(t + 1, pos[t][0], pos[t][1]) >= 0.5) { replaceKeptOnOwnDot++; continue; }
        moves.push({ t, p, q, err: Math.abs(fu - p) });
      }
      moves.sort((x, y) => x.err - y.err);
      for (const m of moves) {
        const key = m.p + "," + m.q;
        if (taken.has(key)) continue;
        taken.delete(pos[m.t][0] + "," + pos[m.t][1]);
        vacated.add(pos[m.t][0] + "," + pos[m.t][1]);
        taken.add(key);
        pos[m.t] = [m.p, m.q];
        replaced++;
      }
    }

    // Empty planting positions covered by canopy: the canopy closest to the
    // position becomes its crown (so touching crowns alternate EVEN / ODD).
    const knots = pts.map((p) => p.slice());
    const site = new Map();
    for (let t = 0; t < count; t++) if (pos[t] && alive[t]) site.set(siteOf(pos[t]), t);
    const extra = [];
    let overhangKept = 0, bareKept = 0, youngOwnTop = 0;
    const radius = Math.ceil(inRow / pixel);
    const minArea = 0.2 * percentile(Array.from({ length: count }, (_, t) => sizes[t + 1]).filter((s, t) => alive[t] && eligible[t]), 50);
    // A crown at the empty place (sr, sc), grown over the canopy (score: tree
    // height, else how deep inside the canopy) from its highest point near
    // the place, against the neighbouring crowns `donors` grown from their
    // own tops; highest pixels first, inside the neighbours' canopy within
    // 1.5 tree spacings of the place. Returns its pixels, or null.
    const growBetween = (sr, sc, donors) => {
      const Rw = Math.ceil(1.5 * radius);
      const x0 = Math.max(0, sc - Rw), x1 = Math.min(w - 1, sc + Rw), y0 = Math.max(0, sr - Rw), y1 = Math.min(h - 1, sr + Rw);
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      const own = new Set(donors.map((o) => o + 1));
      const inRegion = (x, y) => own.has(labels[y * w + x]);
      const lab = new Int8Array(bw * bh);  // 0 not reached, -1 outside, 1 new crown, 2.. neighbours
      const seeds = [];
      let best = -1, bestS = -Infinity;
      if (chm) {
        // With the tree height: its own treetop near the place (a peak, the
        // highest point within 1.25 m, not a neighbour's top). Without one
        // the canopy over the place is the neighbours' branches: no tree.
        // (the place is found from the neighbours' tops, which may lean: the
        // own top is searched up to 0.6 of a tree spacing away, and counts
        // when it is nearer to the place than to either neighbour's top)
        const rq = Math.max(1, Math.round((0.6 * inRow) / pixel)), rp = Math.max(1, Math.round(1.25 / pixel));
        const tops = donors.map((o) => [pts[o][0] / pixel - 0.5, h - pts[o][1] / pixel - 0.5]);
        for (let y = Math.max(y0 + 1, sr - rq); y <= Math.min(y1 - 1, sr + rq); y++) for (let x = Math.max(x0 + 1, sc - rq); x <= Math.min(x1 - 1, sc + rq); x++) {
          const d2 = (x - sc) ** 2 + (y - sr) ** 2;
          if (d2 > rq * rq || !inRegion(x, y)) continue;
          const i = y * w + x, v = score[i];
          if (v < peakMin || v <= bestS) continue;
          if (score[i - 1] > v || score[i + 1] > v || score[i - w] > v || score[i + w] > v) continue;
          if (tops.some(([tx, ty]) => (tx - x) ** 2 + (ty - y) ** 2 < Math.max((1.5 / pixel) ** 2, d2 / 0.72))) continue;
          let peak = true;
          for (let dy = -rp; dy <= rp && peak; dy++) for (let dx = -rp; dx <= rp; dx++) {
            const yy = y + dy, xx = x + dx;
            if (yy < 0 || xx < 0 || yy >= h || xx >= w || dx * dx + dy * dy > rp * rp) continue;
            if (score[yy * w + xx] > v) { peak = false; break; }
          }
          if (peak) { bestS = v; best = (y - y0) * bw + (x - x0); }
        }
      } else {
        const rq = Math.max(1, Math.round((0.25 * inRow) / pixel));
        for (let y = Math.max(y0, sr - rq); y <= Math.min(y1, sr + rq); y++) for (let x = Math.max(x0, sc - rq); x <= Math.min(x1, sc + rq); x++) {
          if ((x - sc) ** 2 + (y - sr) ** 2 > rq * rq || !inRegion(x, y)) continue;
          const sv = score[y * w + x];
          if (sv > bestS) { bestS = sv; best = (y - y0) * bw + (x - x0); }
        }
      }
      if (best < 0) return null;
      seeds.push([best, 1]);
      donors.forEach((o, k) => {
        const px = Math.floor(pts[o][0] / pixel), py = h - 1 - Math.floor(pts[o][1] / pixel);
        let bb = -1, bd = Infinity;
        if (px >= x0 && px <= x1 && py >= y0 && py <= y1 && labels[py * w + px] === o + 1) bb = (py - y0) * bw + (px - x0);
        else for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
          if (labels[y * w + x] !== o + 1) continue;
          const d = (x - px) ** 2 + (y - py) ** 2;
          if (d < bd) { bd = d; bb = (y - y0) * bw + (x - x0); }
        }
        if (bb >= 0) seeds.push([bb, k + 2]);
      });
      let mx = -Infinity, mn = Infinity;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (inRegion(x, y)) { const v = score[y * w + x]; if (v > mx) mx = v; if (v < mn) mn = v; }
      const levels = 256, spanS = mx - mn || 1;
      const lev = (k) => Math.min(levels - 1, Math.max(0, Math.floor(((mx - score[(y0 + ((k / bw) | 0)) * w + x0 + (k % bw)]) / spanS) * (levels - 1))));
      const buckets = Array.from({ length: levels }, () => []);
      for (const [k, s] of seeds) { if (lab[k]) continue; lab[k] = s; buckets[lev(k)].push(k); }
      for (let b = 0; b < levels; b++) {
        const bk = buckets[b];
        for (let i = 0; i < bk.length; i++) {
          const k = bk[i], kx = k % bw, ky = (k / bw) | 0, l = lab[k];
          for (const [nx, ny] of [[kx - 1, ky], [kx + 1, ky], [kx, ky - 1], [kx, ky + 1]]) {
            if (nx < 0 || ny < 0 || nx >= bw || ny >= bh) continue;
            const j = ny * bw + nx;
            if (lab[j]) continue;
            if (!inRegion(x0 + nx, y0 + ny)) { lab[j] = -1; continue; }
            lab[j] = l;
            buckets[Math.max(b, lev(j))].push(j);
          }
        }
        buckets[b] = null;
      }
      const out = new Set();
      for (let k = 0; k < bw * bh; k++) if (lab[k] === 1) out.add((y0 + ((k / bw) | 0)) * w + x0 + (k % bw));
      out.seed = (y0 + ((best / bw) | 0)) * w + x0 + (best % bw);   // its top (pixel)
      return out;
    };
    for (const t of [...site.values()]) {
      const [i, j] = pos[t];
      for (let gap = 1; gap <= 3; gap++) {
        if (!site.has((i + gap + 1) + "," + j)) continue;
        let empty = true;
        for (let q = 1; q <= gap; q++) if (site.has((i + q) + "," + j)) empty = false;
        if (!empty) continue;
        const right = site.get((i + gap + 1) + "," + j);
        for (let q = 1; q <= gap; q++) {
          const f = q / (gap + 1);
          let spot = [pts[t][0] + f * (pts[right][0] - pts[t][0]), pts[t][1] + f * (pts[right][1] - pts[t][1])];
          // (the planting place itself from the grid, row by row, where there
          // is one: the neighbours' tops may lean half a place)
          if (latticeInfo && phaseAt) {
            let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
            for (let it = 0; it < 2; it++) { const uu = i + q + ph[0], vv = j + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
            if (xy && Math.hypot(xy[0] - spot[0], xy[1] - spot[1]) < 0.6 * inRow) spot = xy;
          }
          const sc = Math.floor(spot[0] / pixel), sr = h - 1 - Math.floor(spot[1] / pixel);
          if (sc < 0 || sr < 0 || sc >= w || sr >= h) continue;
          const at = labels[sr * w + sc];
          const left = q === 1 ? t : null;
          const why = opts.debugFill ? (r) => opts.debugFill({ x: spot[0], y: spot[1], why: r }) : () => {};   // testing only
          if (vacated.has((i + q) + "," + j)) { why("vacated"); continue; }   // the tree moved off this place: no tree here
          const owners = [t + 1, right + 1].filter((l) => l === at);
          if (!owners.length) { why(at ? "canopy of another crown" : "bare"); continue; }  // bare: missing tree
          // The new crown is grown over the canopy (tree height, else how deep
          // inside the canopy) from its own highest point near the place,
          // against the neighbours grown from their tops: it meets them
          // along the valley between the trees, like a real crown edge (never
          // a straight cut). Where the canopy only slopes down from a
          // neighbour (its branches), the new crown stays small and is not a
          // tree.
          const seen = growBetween(sr, sc, [t, right]);
          let small = !!seen && seen.size < minArea;
          // A young tree of its own on this place (the elevation model shows
          // its own top, at least 0.8 m, within 0.35 of the spacing of the
          // place, and the canopy dips to under half of that top, at least
          // 0.5 m, toward each neighbour's top): a tree by the spacing and the
          // DSM, however small its crown (from 0.5 m²) and however little of
          // the place it covers.
          let ownDip = false, youngHere = false;
          if (seen && chm && seen.seed >= 0 && opts.youngOwnTop !== false && seen.size * area >= 0.5) {
            const sx = seen.seed % w, sy = (seen.seed / w) | 0, sh = score[seen.seed];
            if (sh >= 0.8 && Math.hypot(sx - sc, sy - sr) * pixel <= 0.35 * inRow) {
              ownDip = true;
              let nbTop = Infinity;
              for (const o of [t, right]) {
                const ox = pts[o][0] / pixel - 0.5, oy = h - pts[o][1] / pixel - 0.5;
                const steps = Math.max(1, Math.ceil(Math.hypot(ox - sx, oy - sy)));
                let lo = Infinity;
                for (let s2 = 0; s2 <= steps; s2++) {
                  const x = Math.round(sx + ((ox - sx) * s2) / steps), y = Math.round(sy + ((oy - sy) * s2) / steps);
                  if (x >= 0 && y >= 0 && x < w && y < h) lo = Math.min(lo, score[y * w + x]);
                }
                if (sh - lo < Math.max(0.5, 0.5 * sh)) ownDip = false;
                const oc = Math.floor(pts[o][0] / pixel), orr = h - 1 - Math.floor(pts[o][1] / pixel);
                if (oc >= 0 && orr >= 0 && oc < w && orr < h) nbTop = Math.min(nbTop, score[orr * w + oc]);
              }
              youngHere = ownDip && (seen.size * area < 2.0 || sh < 0.5 * nbTop);
            }
          }
          if (ownDip) small = false;
          // (a smaller tree of its own between big neighbours, e.g. a replant:
          // kept from 2 m² when its top stands at least 0.5 m above the dip
          // toward each neighbour's top)
          if (small && chm && seen.seed >= 0 && seen.size * area >= 2.0) {
            const sx = seen.seed % w, sy = (seen.seed / w) | 0, sh = score[seen.seed];
            let own = true;
            for (const o of [t, right]) {
              const ox = pts[o][0] / pixel - 0.5, oy = h - pts[o][1] / pixel - 0.5;
              const steps = Math.max(1, Math.ceil(Math.hypot(ox - sx, oy - sy)));
              let lo = Infinity;
              for (let s2 = 0; s2 <= steps; s2++) {
                const x = Math.round(sx + ((ox - sx) * s2) / steps), y = Math.round(sy + ((oy - sy) * s2) / steps);
                if (x >= 0 && y >= 0 && x < w && y < h) lo = Math.min(lo, score[y * w + x]);
              }
              if (sh - lo < 0.5) own = false;
            }
            if (own) small = false;
          }
          if (!seen || small) { why(!seen ? "no own treetop" : "too small " + (seen.size * area).toFixed(1)); continue; }
          // A tree stands in its canopy: the place itself must be well inside
          // canopy (a sliver of a neighbour's crown at the edge of a gap, the
          // place itself on bare ground, is no tree).
          if (opts.inferredCover !== false && !ownDip) {
            const rc = Math.max(1, Math.round((0.2 * inRow) / pixel));
            let cov = 0, tot = 0;
            for (let dy = -rc; dy <= rc; dy++) for (let dx = -rc; dx <= rc; dx++) {
              if (dx * dx + dy * dy > rc * rc) continue;
              const yy = sr + dy, xx = sc + dx;
              if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
              tot++;
              if (labels[yy * w + xx] > 0) cov++;
            }
            if (cov < 0.9 * tot) { bareKept++; why("place not covered " + (cov / tot).toFixed(2)); continue; }
          }
          // With the DSM: only a tree of its own. Its canopy rises to its own
          // top, with a dip between it and the neighbour's top; canopy that
          // keeps rising into the neighbour is the neighbour's branches
          // spreading over the empty place (no trunk there): it stays with
          // the neighbour and is not counted as a tree.
          // (off by default: in closed canopy the elevation model cannot tell
          // touching trees of one height apart from spreading branches, and
          // real trees would be lost)
          // (on the colour an earlier thinning took out, a place covered by
          // the neighbours' branches is usually a tree that was removed:
          // there it counts only with a top of its own)
          // (only in the rows where the earlier thinning is seen)
          const onThinned = !!(opts.inferredNeedsTop !== false && thinnedClass && classOf(thinnedClass.style, i + q, j) === thinnedClass.cls
            && (thinnedClass.whole || (j >= thinnedClass.qLo && j <= thinnedClass.qHi)));
          const needTop = opts.inferredNeedsTop === true || onThinned;
          if (chm && score && needTop) {
            let hp = -1;
            for (const u of seen) if (hp < 0 || score[u] > score[hp]) hp = u;
            const hx = hp % w, hy = (hp / w) | 0, hTop = score[hp];
            let ownTop = hTop > peakMin;
            for (const o of [t, right]) {
              let cnt = 0;
              for (const u of seen) if (labels[u] === o + 1) cnt++;
              if (cnt < 0.2 * seen.size) continue;
              const ox = pts[o][0] / pixel - 0.5, oy = h - pts[o][1] / pixel - 0.5;
              const steps = Math.max(1, Math.ceil(Math.hypot(ox - hx, oy - hy)));
              let lo = Infinity;
              for (let s = 0; s <= steps; s++) {
                const x = Math.round(hx + ((ox - hx) * s) / steps), y = Math.round(hy + ((oy - hy) * s) / steps);
                if (x >= 0 && y >= 0 && x < w && y < h) lo = Math.min(lo, score[y * w + x]);
              }
              if (hTop - lo >= Math.max(0.5, 0.1 * hTop)) continue;          // a dip: its own top
              // (on the family an earlier thinning took out, only a clear dip
              // shows a tree: the kept neighbours have grown over the gap)
              if (onThinned) { ownTop = false; continue; }
              // no clear dip (touching trees of one height often have none):
              // still its own tree when its highest point lies inside it,
              // away from the neighbour; only canopy whose highest point is
              // where it meets the neighbour (it rises into the neighbour) is
              // the neighbour's branches
              const rr = Math.ceil(1.0 / pixel);
              let near = false;
              for (let y = Math.max(0, hy - rr); y <= Math.min(h - 1, hy + rr) && !near; y++) for (let x = Math.max(0, hx - rr); x <= Math.min(w - 1, hx + rr); x++) {
                const k2 = y * w + x;
                if (labels[k2] === o + 1 && !seen.has(k2) && (x - hx) ** 2 + (y - hy) ** 2 <= rr * rr) { near = true; break; }
              }
              if (near) ownTop = false;
            }
            if (!ownTop) { overhangKept++; why("thinned family: no dip"); continue; }
          }
          const id = count + extra.length + 1;
          for (const u of seen) labels[u] = id;
          // A neighbour must stay in one piece: canopy of it cut off on the
          // far side of the new crown joins the new crown (never red, blue,
          // red for one tree along the row).
          const R0 = Math.max(0, sr - 2 * radius), R1 = Math.min(h - 1, sr + 2 * radius);
          const C0 = Math.max(0, sc - 2 * radius), C1 = Math.min(w - 1, sc + 2 * radius);
          for (const donor of [t, right]) {
            const L = donor + 1;
            const pieceOf = new Map();
            let parts = 0;
            const sizesOf = [];
            for (let y = R0; y <= R1; y++) for (let x = C0; x <= C1; x++) {
              const s0 = y * w + x;
              if (labels[s0] !== L || pieceOf.has(s0)) continue;
              parts++;
              let size = 0;
              const stack2 = [s0];
              pieceOf.set(s0, parts);
              while (stack2.length) {
                const u = stack2.pop(), ux = u % w, uy = (u / w) | 0;
                size++;
                for (const v of [ux > C0 ? u - 1 : -1, ux < C1 ? u + 1 : -1, uy > R0 ? u - w : -1, uy < R1 ? u + w : -1]) {
                  if (v >= 0 && labels[v] === L && !pieceOf.has(v)) { pieceOf.set(v, parts); stack2.push(v); }
                }
              }
              sizesOf[parts] = size;
            }
            if (parts < 2) continue;
            const rc = Math.floor(pts[donor][0] / pixel), rr = h - 1 - Math.floor(pts[donor][1] / pixel);
            let main = pieceOf.get(rr * w + rc) || 0;
            if (!main) for (let k = 1; k <= parts; k++) if (!main || sizesOf[k] > sizesOf[main]) main = k;
            const touches = new Uint8Array(parts + 1);
            for (const [u, k] of pieceOf) {
              if (k === main) continue;
              const ux = u % w;
              for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) if (v >= 0 && v < n && labels[v] === id) touches[k] = 1;
            }
            for (const [u, k] of pieceOf) if (k !== main && touches[k]) labels[u] = id;
          }
          extra.push(youngHere ? { pos: [i + q, j], spot, size: seen.size, young: true, standing: true } : { pos: [i + q, j], spot, size: seen.size });
          if (youngHere) youngOwnTop++;
          void left;
        }
      }
    }

    // Young trees (replants): a compact green canopy piece that the size or
    // height rules dropped, standing on an EMPTY planting position of a row,
    // is a young tree. It becomes a crown (flag YOUNG_TREE), so it is counted
    // and takes its place in the EVEN / ODD alternation.
    let gridSearch = null, fineSearch = null, rowWalk = null, darkSearch = null, darkWalk = null, midWalk = null, leafWalk = null, youngStrip = null, youngFlat = 0, youngSliver = 0, youngTiny = 0, youngOnPlace = 0, saplingsOnDots = 0, standingYoung = null;
    if (small) {
      await step("Young trees on empty planting positions …");
      const I = inv2(a, b);
      // A young tree's planting place comes from the planting grid of the
      // field (row by row), as every other tree's, not from its nearest tree:
      // that tree's crown may lean half a place, and the young tree would
      // take the colour of the wrong place.
      const youngPlace = (spot, o) => {
        if (latticeInfo && phaseAt) {
          const ph = phaseAt(spot[0], spot[1]);
          return [I[0][0] * spot[0] + I[0][1] * spot[1] - ph[0], I[1][0] * spot[0] + I[1][1] * spot[1] - ph[1], 0.45];
        }
        if (!o || !o.pos) return null;
        const ex = spot[0] - o.pt[0], ey = spot[1] - o.pt[1];
        return [o.pos[0] + I[0][0] * ex + I[0][1] * ey, o.pos[1] + I[1][0] * ex + I[1][1] * ey, 0.35];
      };
      const occupied = new Set();
      const rowRange = new Map();
      const refs = [];
      for (let t = 0; t < count; t++) {
        if (!pos[t] || !alive[t]) continue;
        occupied.add(siteOf(pos[t]));
        refs.push(t);
        const [i, j] = pos[t], r = rowRange.get(j);
        rowRange.set(j, r ? [Math.min(r[0], i), Math.max(r[1], i)] : [i, i]);
      }
      for (const e of extra) occupied.add(siteOf(e.pos));
      const cellM = 2 * Math.max(inRow, len(b));
      const buckets = new Map();
      for (const t of refs) {
        const k = Math.floor(pts[t][0] / cellM) + "," + Math.floor(pts[t][1] / cellM);
        if (!buckets.has(k)) buckets.set(k, []);
        buckets.get(k).push(t);
      }
      const exgAt = (i) => { const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2]; return (2 * G - R - B) / (R + G + B + 1); };
      const lumaAt = (i) => 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
      // Green of sunlit pecan leaves in this image (lower quartile).
      const leaves = [];
      // (from the canopy the colour step found: the sunlit leaves added for
      // their height do not move this yardstick)
      for (let i = 0; i < n; i += 7) if (mask[i] && !(tallPx && tallPx[i] && opts.leafGreenOwn !== false) && lumaAt(i) >= thresholds.darkY) leaves.push(exgAt(i));
      const leafGreen = leaves.length ? percentile(leaves, 25) : 0.1;
      const cand = new Uint8Array(n);
      for (let i = 0; i < n; i++) cand[i] = small[i] && valid[i] && !mask[i] && !labels[i] && !trimmedAway[i] ? 1 : 0;
      const comp = label(cand, w, h);
      const m = comp.count;
      const cnt = new Int32Array(m + 1), sumX = new Float64Array(m + 1), sumY = new Float64Array(m + 1), sumL = new Float64Array(m + 1);
      for (let i = 0; i < n; i++) {
        const l = comp.labels[i];
        if (!l) continue;
        cnt[l]++; sumX[l] += i % w; sumY[l] += (i / w) | 0; sumL[l] += lumaAt(i);
      }
      const crownAreas = refs.map((t) => sizes[t + 1] * area);
      const maxArea = Math.min(30, Math.max(4, 0.5 * percentile(crownAreas, 50)));
      // Tree-sized and sunlit (a piece in the cast shadow of a big tree is
      // shadow over grass, not a young tree).
      const keepComp = new Uint8Array(m + 1);
      for (let l = 1; l <= m; l++) keepComp[l] = cnt[l] * area >= 0.6 && cnt[l] * area <= maxArea && sumL[l] / cnt[l] >= thresholds.darkY ? 1 : 0;
      const toEdge = edt(valid, w, h);
      const reach = new Float64Array(m + 1), edgeMin = new Float64Array(m + 1).fill(Infinity);
      const border = new Int32Array(m + 1), touch = new Int32Array(m + 1);
      const greens = new Map(), pix = new Map();
      const ringSeen = new Set();
      for (let i = 0; i < n; i++) {
        const l = comp.labels[i];
        if (!l || !keepComp[l]) continue;
        const x = i % w, y = (i / w) | 0;
        const d2 = (x - sumX[l] / cnt[l]) ** 2 + (y - sumY[l] / cnt[l]) ** 2;
        if (d2 > reach[l]) reach[l] = d2;
        if (toEdge[i] < edgeMin[l]) edgeMin[l] = toEdge[i];
        if (!greens.has(l)) { greens.set(l, []); pix.set(l, []); }
        greens.get(l).push(exgAt(i));
        pix.get(l).push(i);
        for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) {
          if (j < 0 || comp.labels[j] === l || ringSeen.has(j)) continue;
          ringSeen.add(j);
          border[l]++;
          if (labels[j]) touch[l]++;
        }
      }
      // Green of the open ground (no crown) within rM metres around a piece.
      const ringGreens = (list, rM = 1.0) => {
        const r = Math.max(1, Math.round(rM / pixel));
        let x0 = w, y0 = h, x1 = 0, y1 = 0;
        for (const i of list) { const x = i % w, y = (i / w) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        x0 = Math.max(0, x0 - r - 1); y0 = Math.max(0, y0 - r - 1); x1 = Math.min(w - 1, x1 + r + 1); y1 = Math.min(h - 1, y1 + r + 1);
        const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
        const own = new Uint8Array(bw * bh);
        for (const i of list) own[(((i / w) | 0) - y0) * bw + (i % w) - x0] = 1;
        const grown = dilate(own, bw, bh, r);
        const out = [];
        out.luma = [];
        for (let k = 0; k < bw * bh; k++) {
          if (!grown[k] || own[k]) continue;
          const i = (((k / bw) | 0) + y0) * w + (k % bw) + x0;
          if (valid[i] && !labels[i]) { out.push(exgAt(i)); out.luma.push(lumaAt(i)); }
        }
        return out;
      };
      const best = new Map();
      for (let l = 1; l <= m; l++) {
        if (!keepComp[l]) continue;
        const A = cnt[l] * area;
        if (Math.sqrt(reach[l]) * pixel > 0.45 * inRow) continue;       // compact, not a strip
        if (cnt[l] / (Math.PI * Math.max(reach[l], 1)) < 0.35) continue; // round like a crown
        if (touch[l] > 0.15 * border[l]) continue;                      // free-standing, not the edge of a big crown
        if (edgeMin[l] * pixel < 0.5 * inRow) continue;                // not on the field edge
        if (percentile(greens.get(l), 75) < leafGreen) continue;       // as green as pecan leaves
        // A young tree stands out from the bare tree strip around it; a
        // greener spot inside grass does not (ground 1 m around it).
        const ring = ringGreens(pix.get(l));
        if (ring.length) {
          const own25 = percentile(greens.get(l), 25), own75 = percentile(greens.get(l), 75);
          const asGreen = ring.filter((v) => v >= own25).length / ring.length;
          if (asGreen > 0.12 || own75 - percentile(ring, 50) < 0.12) continue;
          // Never ground: a young tree stands on clean bare ground, or it
          // casts its own shadow beside it (a plant that stands up).
          const ownShadow = ring.luma.filter((v) => v < 0.6 * (sumL[l] / cnt[l])).length / ring.length;
          if (asGreen > 0.05 && ownShadow < 0.05) continue;
        } else continue;
        const spot = [(sumX[l] / cnt[l] + 0.5) * pixel, (h - sumY[l] / cnt[l] - 0.5) * pixel];
        const near = [];
        const bx = Math.floor(spot[0] / cellM), by = Math.floor(spot[1] / cellM);
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
          for (const t of buckets.get((bx + dx) + "," + (by + dy)) || []) {
            const d = Math.hypot(pts[t][0] - spot[0], pts[t][1] - spot[1]);
            if (d < 1.5 * cellM) near.push([d, t]);
          }
        }
        if (near.length < 2) continue;
        near.sort((p, q) => p[0] - q[0]);
        const us = [], vs = [];
        for (const [, t] of near.slice(0, 6)) {
          const ex = spot[0] - pts[t][0], ey = spot[1] - pts[t][1];
          us.push(pos[t][0] + I[0][0] * ex + I[0][1] * ey);
          vs.push(pos[t][1] + I[1][0] * ex + I[1][1] * ey);
        }
        const u = percentile(us, 50), v = percentile(vs, 50);
        const p = Math.round(u), q = Math.round(v);
        if (Math.abs(u - p) > 0.3 || Math.abs(v - q) > 0.25) continue;  // on a planting position
        const range = rowRange.get(q);
        if (!range || p < range[0] - 1 || p > range[1] + 1) continue;   // in a planted row
        const key = p + "," + q;
        if (occupied.has(key)) continue;                                // that position is empty
        const prev = best.get(key);
        if (!prev || A > prev.A) best.set(key, { l, A, pos: [p, q], spot });
      }
      const idOf = new Int32Array(m + 1);
      for (const c of best.values()) {
        idOf[c.l] = count + extra.length + 1;
        extra.push({ pos: c.pos, spot: c.spot, size: cnt[c.l], young: true });
      }
      for (let i = 0; i < n; i++) {
        const id = idOf[comp.labels[i]];
        if (id) { labels[i] = id; mask[i] = 1; }
      }

      // Every empty planting position of the 40 × 20 ft grid is searched for
      // a young tree (a sapling is often too small or too low for the steps
      // above). Where the tree should stand comes from its planted
      // neighbours. A young tree is a spot of leaves clearly greener than
      // the ground around it, with little green right beside it: an island
      // of leaves on the tree strip, never grass, soil or shadow.
      // The grid also checks the image: the same search is run halfway
      // between planting positions, where nothing was planted. Saplings are
      // found on the planting positions; weeds turn up just as often in
      // between, and then none of the spots is counted.
      for (const c of best.values()) occupied.add(siteOf(c.pos));
      const placed = new Map();
      for (const t of refs) placed.set(siteOf(pos[t]), pts[t]);
      for (const e of extra) placed.set(siteOf(e.pos), e.spot);
      const rowSp = len(b);
      // search radius: a quarter of the tree spacing; a third where the
      // trees stand irregularly along their rows (positions less exact)
      const fitErr = percentile(fitMs.filter(Number.isFinite), 50) || 0;
      const rIn = (fitErr > 0.12 * inRow ? 0.35 : 0.25) * inRow, rOut = rIn + 1.5, R = Math.ceil(rOut / pixel), bw = 2 * R + 1;
      const free = (k) => valid[k] && !labels[k] && !trimmedAway[k];
      const compOf = new Int32Array(bw * bw);
      // where a tree at grid position (p, q) stands (p may be fractional)
      // Rows searched for young trees: every row of the block, along its
      // whole length (as long as the rows beside it), also a row with few
      // or no big trees (a row of replants). Spots outside the field are
      // skipped by the search itself.
      const searchRows = new Map();
      {
        const qs = [...rowRange.keys()];
        const qLo = Math.min(...qs), qHi = Math.max(...qs);
        for (let q = qLo - 1; q <= qHi + 1; q++) {
          let lo = Infinity, hi = -Infinity;
          for (let dq = -2; dq <= 2; dq++) { const r = rowRange.get(q + dq); if (r) { lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]); } }
          if (lo <= hi) searchRows.set(q, [lo, hi]);
        }
      }
      const acr = [-a[1] / inRow, a[0] / inRow];   // unit vector across the rows
      const spotAt = (p, q) => {
        const est = [], p0 = Math.round(p);
        // nearest planted trees; further out where the row has few of them
        for (const [rq, rp] of [[1, 3], [2, 6]]) {
          for (let dq = -rq; dq <= rq; dq++) for (let dp = -rp; dp <= rp; dp++) {
            const s = placed.get((p0 + dp) + "," + (q + dq));
            if (!s) continue;
            const fp = p - (p0 + dp), fq = -dq;
            est.push([Math.abs(fp) * inRow + Math.abs(fq) * rowSp, s[0] + fp * a[0] + fq * b[0], s[1] + fp * a[1] + fq * b[1]]);
          }
          if (est.length >= 2) break;
          est.length = 0;
        }
        if (est.length < 2) return null;
        est.sort((e1, e2) => e1[0] - e2[0]);
        const use = est.slice(0, 6);
        let sx = percentile(use.map((e) => e[1]), 50), sy = percentile(use.map((e) => e[2]), 50);
        // Across the row the position follows the trees of its own row (the
        // rows beside it may not line up exactly with it).
        const own = [];
        for (let dp = 1; dp <= 8 && own.length < 4; dp++) {
          for (const pp of [p0 - dp, p0 + dp, dp === 1 ? p0 : null]) {
            if (pp === null) continue;
            const s = placed.get(pp + "," + q);
            if (s) own.push(s[0] * acr[0] + s[1] * acr[1]);
          }
        }
        if (own.length) {
          const shift = percentile(own, 50) - (sx * acr[0] + sy * acr[1]);
          if (Math.abs(shift) < 0.4 * rowSp) { sx += shift * acr[0]; sy += shift * acr[1]; }
        }
        return [sx, sy];
      };
      // Direction in which shadows fall in this image, from the big crowns:
      // the dark ground 2 m from their edges (null when shadows are not clear).
      const shadowDir = (() => {
        const ys = [];
        for (let i = 0; i < n; i += 13) if (valid[i] && !labels[i]) ys.push(lumaAt(i));
        if (ys.length < 100) return null;
        const groundY = percentile(ys, 50), s2 = 2.0 / pixel;
        const darkFrac = (ang) => {
          const dx = Math.cos(ang), dy = -Math.sin(ang);
          let hit = 0, all = 0;
          for (let y = 0; y < h; y += 3) for (let x = 0; x < w; x += 3) {
            const l = labels[y * w + x];
            if (!l || l > count) continue;
            const tx = Math.round(x + dx * s2), ty = Math.round(y + dy * s2);
            if (tx < 0 || ty < 0 || tx >= w || ty >= h) continue;
            const k = ty * w + tx;
            all++;
            if (valid[k] && !labels[k] && lumaAt(k) < 0.6 * groundY) hit++;
          }
          return all ? hit / all : 0;
        };
        let best = 0, bestAng = 0;
        for (let deg = 0; deg < 360; deg += 10) { const f = darkFrac((deg * Math.PI) / 180); if (f > best) { best = f; bestAng = deg; } }
        const opposite = darkFrac(((bestAng + 180) * Math.PI) / 180);
        if (best < 0.05 || best < 1.8 * opposite) return null;
        const ang = (bestAng * Math.PI) / 180;
        return [Math.cos(ang), -Math.sin(ang)];
      })();
      if (opts.debugFine) opts.debugFine("shadowDir", shadowDir, null, 0, false, null);   // testing only
      // A young tree stands up: right beside it, on the side shadows fall,
      // lies its own compact shadow (not part of a big tree's shadow).
      const ownShadow = (inList, mx2, my2, bgYmed) => {
        if (!shadowDir) return false;
        const rad = Math.sqrt(inList.size / Math.PI), reach = rad + 1.5 / pixel, box = Math.ceil(4.0 / pixel);
        const isDark = (k) => valid[k] && !labels[k] && !inList.has(k) && lumaAt(k) < 0.6 * bgYmed;
        const seeds = [];
        for (let y = Math.max(0, Math.floor(my2 - reach)); y <= Math.min(h - 1, Math.ceil(my2 + reach)); y++) {
          for (let x = Math.max(0, Math.floor(mx2 - reach)); x <= Math.min(w - 1, Math.ceil(mx2 + reach)); x++) {
            const ddx = x - mx2, ddy = y - my2, d = Math.hypot(ddx, ddy);
            if (d > reach || d < 0.5 * rad) continue;
            if ((ddx * shadowDir[0] + ddy * shadowDir[1]) / Math.max(d, 1e-6) < Math.cos((40 * Math.PI) / 180)) continue;
            if (isDark(y * w + x)) seeds.push(y * w + x);
          }
        }
        if (!seeds.length) return false;
        const seen = new Set(seeds), stack = seeds.slice();
        let touchesCrown = false;
        while (stack.length) {
          const u = stack.pop(), ux = u % w, uy = (u / w) | 0;
          if (Math.abs(ux - mx2) > box || Math.abs(uy - my2) > box) return false; // runs on: a big shadow
          for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) {
            if (v < 0 || v >= n || seen.has(v)) continue;
            if (labels[v]) { touchesCrown = true; continue; }
            if (isDark(v)) { seen.add(v); stack.push(v); }
          }
        }
        const A = seen.size * area;
        return !touchesCrown && A >= Math.max(0.15, 0.3 * inList.size * area) && A <= 12;
      };
      // the sapling searched within rIn of a spot (null: none, or not
      // searchable); L = the rules
      // Neighbours of a leaf pixel. On a sharp image (under 12 cm) the
      // leaves of one young tree are parted by bits of soil: leaves up to
      // 15 cm apart belong together.
      const hop = [];
      {
        if (pixel > 0.12) hop.push([-1, 0], [1, 0], [0, -1], [0, 1]);
        else for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (dx || dy) hop.push([dx, dy]);  // touching corners too
      }
      // distance (pixels) from every open pixel to the nearest crown
      const toCrown = (() => { const open = new Uint8Array(n); for (let i = 0; i < n; i++) open[i] = labels[i] ? 0 : 1; return edt(open, w, h); })();
      const findSapling = (sx, sy, L) => {
          const cc = Math.floor(sx / pixel), rr = h - 1 - Math.floor(sy / pixel);
          if (cc < R || rr < R || cc >= w - R || rr >= h - R) return null;
          if (!valid[rr * w + cc] || toEdge[rr * w + cc] * pixel < 2.0) return null;
          // the ground 1.5 m around the search circle
          const bg = [], bgY = [];
          let annulus = 0;
          for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
            const d = Math.hypot(x - cc, y - rr) * pixel;
            if (d <= rIn || d > rOut) continue;
            annulus++;
            const k = y * w + x;
            if (free(k)) { bg.push(exgAt(k)); bgY.push(lumaAt(k)); }
          }
          if (bg.length < 0.4 * annulus) return null;                     // mostly crowns around
          const bgYmed = percentile(bgY, 50);
          if (bgYmed < thresholds.darkY) return null;                     // in a big tree's shadow
          const bg50 = percentile(bg, 50);
          // leaf pixels: greener than most of the ground (capped, so that
          // lush grass beside a narrow tree strip does not set the bar)
          const thr = Math.max(Math.min(percentile(bg, 75) + L.above, bg50 + 0.1), L.leafMin * leafGreen);
          // (a young crown with its own shadow may also be pale: lighter
          // than the ground and at least as green)
          const isLeaf = L.needShadow
            ? (k) => free(k) && (exgAt(k) >= thr || (lumaAt(k) >= 1.12 * bgYmed && exgAt(k) >= bg50 + 0.02))
            : (k) => free(k) && exgAt(k) >= thr;
          compOf.fill(0);
          let id2 = 0, pick = null;
          for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
            const k0 = (y - rr + R) * bw + (x - cc + R);
            if (compOf[k0] || Math.hypot(x - cc, y - rr) * pixel > rIn || !isLeaf(y * w + x)) continue;
            compOf[k0] = ++id2;
            // leaves within 0.6 m of the search circle; green going on
            // beyond that is a band of grass or weeds, not a sapling
            const list = [], stack = [y * w + x];
            let leak = 0;
            while (stack.length) {
              const u = stack.pop(), ux = u % w, uy = (u / w) | 0;
              list.push(u);
              for (const [vx, vy] of hop.map(([dx, dy]) => [ux + dx, uy + dy])) {
                const v = vy * w + vx;
                if (vx < cc - R || vx > cc + R || vy < rr - R || vy > rr + R) { leak++; continue; }
                const kk = (vy - rr + R) * bw + (vx - cc + R);
                if (compOf[kk] || !isLeaf(v)) continue;
                if (Math.hypot(vx - cc, vy - rr) * pixel > rIn + 0.6) { leak++; continue; }
                compOf[kk] = id2;
                stack.push(v);
              }
            }
            const A = list.length * area;
            const why = opts.debugWhy && A >= 0.15 ? (reason) => opts.debugWhy(cc, rr, reason, A, list) : () => {};   // testing only
            if (A < Math.max(L.minArea, 2 * area) || A > maxArea) { why("size"); continue; } // sapling-sized
            const g = list.map(exgAt);
            const gmax = Math.max(...g);
            if (gmax - bg50 < L.contrast) { why("contrast"); continue; }   // much greener than the ground
            if (percentile(g, 75) < L.green * leafGreen) { why("green"); continue; } // as green as pecan leaves
            let mx2 = 0, my2 = 0;
            for (const u of list) { mx2 += u % w; my2 += (u / w) | 0; }
            mx2 /= list.length; my2 /= list.length;
            let reach2 = 0, edge2 = 0, touch2 = 0;
            const inList = new Set(list);
            for (const u of list) {
              const ux = u % w, uy = (u / w) | 0;
              reach2 = Math.max(reach2, (ux - mx2) ** 2 + (uy - my2) ** 2);
              for (const v of [u - 1, u + 1, u - w, u + w]) {
                if (inList.has(v)) continue;
                edge2++;
                if (labels[v]) touch2++;
              }
            }
            if (Math.sqrt(reach2) * pixel > 0.45 * inRow) { why("strip"); continue; } // compact, not a strip
            if (list.length / (Math.PI * Math.max(reach2, 1)) < (hop.length > 4 ? 0.15 : L.round)) { why("round"); continue; } // (leaves with soil between: less filled)
            if (touch2 > 0.15 * edge2) { why("touch"); continue; }        // not the edge of a big crown
            let gapC = Infinity, lum = 0;
            for (const u of list) { if (toCrown[u] < gapC) gapC = toCrown[u]; lum += lumaAt(u); }
            if (gapC * pixel < 0.4) { why("nearcrown"); continue; }       // stands apart from the big crowns
            lum /= list.length;
            if (lum < (L.darkMin ?? 1) * thresholds.darkY || lum < (L.sunlit ?? 0.7) * bgYmed) { why("dark " + Math.round(lum) + "/" + Math.round(bgYmed) + "/" + Math.round(thresholds.darkY)); continue; } // sunlit, not leaves in a shadow
            if (leak > (L.leak * edge2 * hop.length) / 4) { why("leak"); continue; } // not part of a band of grass
            const ring = ringGreens(list, 0.6);
            if (!ring.length) { why("noring"); continue; }
            // on mostly bare ground: a greener patch with grass all round is grass
            const own50 = percentile(g, 50);
            if (ring.filter((v) => v >= 0.6 * own50).length > 0.5 * ring.length) { why("grassring"); continue; }
            const own25 = percentile(g, 25);
            const asGreen = ring.filter((v) => v >= own25).length / ring.length;
            if (asGreen > L.asGreen) { why("asgreen " + asGreen.toFixed(2)); continue; } // an island of leaves
            if (L.needShadow && !ownShadow(inList, mx2, my2, bgYmed)) { why("noshadow"); continue; } // it stands: its own shadow
            why("OK");
            const score = gmax - bg50;
            if (!pick || score > pick.score) pick = { list, score, spot: [(mx2 + 0.5) * pixel, (h - my2 - 0.5) * pixel] };
          }
          return { pick, near: !!pick && Math.hypot(pick.spot[0] - sx, pick.spot[1] - sy) <= rIn };
      };
      // (Looser rules were tried on Barber and on Fine detail: the spots
      // they add turn up nearly as often between positions, i.e. weeds.)
      const L = { above: 0.04, leafMin: 0.5, minArea: 0.25, contrast: 0.14, green: 0.75, round: 0.3, leak: 0.15, asGreen: 0.15 };
      // second chance: a fainter or paler young crown that casts its own shadow
      const L2 = { above: 0.03, leafMin: 0.3, minArea: 0.2, contrast: 0.07, green: 0.4, round: 0.3, leak: 0.15, asGreen: 0.15, needShadow: true };
      const search = (sx, sy) => {
        const r = findSapling(sx, sy, L);
        if (!r || r.pick || !shadowDir) return r;
        const r2 = findSapling(sx, sy, L2);
        return r2 && r2.pick ? r2 : r;
      };
      const found = [];
      const check = { on: 0, onFound: 0, between: 0, betweenFound: 0 };
      const betweenPicks = new Map(), searchedBetween = [];
      // Only where the measured grid is the planting design (within 25 %):
      // otherwise the "planting positions" are not where trees were planted.
      const gridOk = !Array.isArray(design) || (Math.abs(inRow / (design[0] * 0.3048) - 1) <= 0.25 && Math.abs(rowSp / (design[1] * 0.3048) - 1) <= 0.4);
      for (const [q, [lo, hi]] of gridOk ? searchRows : []) {
        for (let p = lo - 1; p <= hi + 1; p++) {
          if (occupied.has(p + "," + q)) continue;
          const s = spotAt(p, q);
          const r = s && search(s[0], s[1]);
          if (!r) continue;
          check.on++;
          if (r.near) check.onFound++;
          if (r.pick) found.push({ pos: [p, q], pick: r.pick });
          if (opts.debugYoung) opts.debugYoung("spot", s, s, 0, !!r.pick);
        }
        for (let p = lo - 1; p <= hi; p++) {
          const s = spotAt(p + 0.5, q);
          const r = s && search(s[0], s[1]);
          if (!r) continue;
          searchedBetween.push([p, q]);
          if (r.near) betweenPicks.set(p + "," + q, { p, q, pick: r.pick });
          if (opts.debugYoung && r.pick) opts.debugYoung("between", s, r.pick.spot, r.pick.list.length * area, r.near);
        }
      }
      if (opts.debugYoung) for (const f of found) opts.debugYoung("on", spotAt(f.pos[0], f.pos[1]), f.pick.spot, f.pick.list.length * area, Math.hypot(f.pick.spot[0] - spotAt(f.pos[0], f.pos[1])[0], f.pick.spot[1] - spotAt(f.pos[0], f.pos[1])[1]) <= rIn);
      // Young trees one tree spacing apart halfway between the predicted
      // positions are a row planted half a spacing off the grid of the old
      // trees (a run of young trees), not weeds: weeds lie at random.
      const inRun = (b2) => betweenPicks.has((b2.p - 1) + "," + b2.q) || betweenPicks.has((b2.p + 1) + "," + b2.q);
      const runs = [...betweenPicks.values()].filter(inRun);
      // Weed evidence only between two positions that both have a tree: next
      // to an empty position, green there is that position's young tree
      // planted a little off its spot.
      const hasTree = (p, q) => occupied.has(p + "," + q);
      const closed = (p, q) => hasTree(p, q) && hasTree(p + 1, q);
      check.between = searchedBetween.filter(([p, q]) => closed(p, q)).length;
      check.betweenFound = [...betweenPicks.values()].filter((b2) => !inRun(b2) && closed(b2.p, b2.q)).length;
      const rateOn = check.onFound / Math.max(1, check.on), rateBetween = check.betweenFound / Math.max(1, check.between);
      // (a small field has few places between two trees to check: there one
      // weed between them, against many young trees on the places, does not
      // make the young trees weeds)
      const fewWeeds = check.betweenFound <= 1 && check.onFound >= 8 && check.betweenFound <= 0.1 * check.onFound;
      gridSearch = { ...check, gridOk, runs: runs.length, counted: gridOk && check.onFound >= 3 && ((check.between >= 10 && rateBetween <= 0.25 * rateOn) || fewWeeds), added: 0 };
      if (gridSearch.counted) {
        const taken = new Set(occupied);
        const commit = (pos2, pick) => {
          if (pick.list.some((u) => labels[u])) return;
          const id = count + extra.length + 1;
          for (const u of pick.list) { labels[u] = id; mask[u] = 1; }
          extra.push({ pos: pos2, spot: pick.spot, size: pick.list.length, young: true });
          taken.add(siteOf(pos2));
          gridSearch.added++;
        };
        for (const f of found) commit(f.pos, f.pick);
        // a run's young tree takes the nearer free planting position
        for (const b2 of runs.sort((x, y) => x.q - y.q || x.p - y.p)) {
          const p2 = [b2.p, b2.p + 1].find((pp) => !taken.has(pp + "," + b2.q));
          if (p2 !== undefined) commit([p2, b2.q], b2.pick);
        }
        // a young tree planted a little off its spot (sizeable, standing
        // apart) takes the nearer of the two planting positions beside it
        // when that one is still empty
        for (const b2 of betweenPicks.values()) {
          if (b2.pick.list.length * area < 0.6) continue;
          const sL = spotAt(b2.p, b2.q), sR = spotAt(b2.p + 1, b2.q);
          if (!sL || !sR) continue;
          const dL = Math.hypot(b2.pick.spot[0] - sL[0], b2.pick.spot[1] - sL[1]), dR = Math.hypot(b2.pick.spot[0] - sR[0], b2.pick.spot[1] - sR[1]);
          const p2 = dL <= dR ? b2.p : b2.p + 1;
          if (!taken.has(p2 + "," + b2.q)) commit([p2, b2.q], b2.pick);
        }
      }

      // Dark young trees: in green weeds a young pecan is no greener than
      // the weeds, but it is a dark, round, compact bush (its own shade and
      // shadow) standing alone on the strip. Looked for at every empty
      // planting position; the 40 × 20 ft spacing is the check: counted
      // only when such bushes stand on the planting positions far more
      // often than halfway between them (weeds and grass lie anywhere).
      let findDark = null;
      if (gridOk) {
        await step("Young trees: dark young crowns on the planting positions …");
        const occ2 = new Set(occupied);
        for (const e of extra) if (e.pos) occ2.add(siteOf(e.pos));
        const rD = (opts.darkRadius || 0.45) * inRow;   // search radius for dark crowns (checked halfway between with the same radius)
        findDark = (sx, sy) => {
          const cc = Math.floor(sx / pixel), rr = h - 1 - Math.floor(sy / pixel);
          if (cc < R || rr < R || cc >= w - R || rr >= h - R) return null;
          if (!valid[rr * w + cc] || toEdge[rr * w + cc] * pixel < 2.0) return null;
          const gYs = [];
          let ann = 0;
          for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
            const d = Math.hypot(x - cc, y - rr) * pixel;
            if (d <= rD || d > rOut) continue;
            ann++;
            const k = y * w + x;
            if (free(k)) gYs.push(lumaAt(k));
          }
          if (gYs.length < 0.4 * ann) return null;
          const gY = percentile(gYs, 50);
          if (gY < thresholds.darkY) return null;
          const isD = (k) => free(k) && lumaAt(k) < 0.7 * gY && exgAt(k) >= 0.03;
          compOf.fill(0);
          let id2 = 0, pick = null;
          for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
            const k0 = (y - rr + R) * bw + (x - cc + R);
            if (compOf[k0] || Math.hypot(x - cc, y - rr) * pixel > rD || !isD(y * w + x)) continue;
            compOf[k0] = ++id2;
            const list = [], stack = [y * w + x];
            let leak = 0;
            while (stack.length) {
              const u = stack.pop(), ux = u % w, uy = (u / w) | 0;
              list.push(u);
              for (const [vx, vy] of [[ux - 1, uy], [ux + 1, uy], [ux, uy - 1], [ux, uy + 1]]) {
                if (vx < cc - R || vx > cc + R || vy < rr - R || vy > rr + R) { leak++; continue; }
                const kk = (vy - rr + R) * bw + (vx - cc + R), v = vy * w + vx;
                if (compOf[kk] || !isD(v)) continue;
                if (Math.hypot(vx - cc, vy - rr) * pixel > rD + 0.6) { leak++; continue; }
                compOf[kk] = id2;
                stack.push(v);
              }
            }
            const A = list.length * area;
            if (A < 0.25 || A > 3.0) continue;                                   // bush-sized
            let mx2 = 0, my2 = 0, lum = 0, eg = 0, clear = Infinity;
            for (const u of list) { mx2 += u % w; my2 += (u / w) | 0; lum += lumaAt(u); eg += exgAt(u); if (toCrown[u] < clear) clear = toCrown[u]; }
            mx2 /= list.length; my2 /= list.length; lum /= list.length; eg /= list.length;
            if (clear * pixel < 2.0) continue;                                    // well away from big trees and their shadows
            if (lum > 0.6 * gY || eg < 0.04) continue;                            // clearly dark, green (not mud)
            {
              // its dark area (any colour) stays small and never reaches a big
              // tree: otherwise it is a piece of that tree's cast shadow
              const seenD = new Set(list), stD = list.slice();
              let partOfShadow = false;
              while (stD.length && !partOfShadow) {
                const u = stD.pop(), ux = u % w, uy = (u / w) | 0;
                for (const [vx, vy] of [[ux - 1, uy], [ux + 1, uy], [ux, uy - 1], [ux, uy + 1]]) {
                  if (vx < 0 || vy < 0 || vx >= w || vy >= h) continue;
                  const v = vy * w + vx;
                  if (seenD.has(v) || !valid[v]) continue;
                  if (labels[v]) { partOfShadow = true; break; }
                  if (lumaAt(v) >= 0.7 * gY) continue;
                  seenD.add(v);
                  if (seenD.size * area > 4.0) { partOfShadow = true; break; }
                  stD.push(v);
                }
              }
              if (partOfShadow) continue;
            }
            let reach2 = 0, edge2 = 0, touch2 = 0;
            const inList = new Set(list);
            for (const u of list) {
              const ux = u % w, uy = (u / w) | 0;
              reach2 = Math.max(reach2, (ux - mx2) ** 2 + (uy - my2) ** 2);
              for (const v of [u - 1, u + 1, u - w, u + w]) { if (inList.has(v)) continue; edge2++; if (labels[v]) touch2++; }
            }
            if (Math.sqrt(reach2) * pixel > 1.0) continue;                       // compact
            if (list.length / (Math.PI * Math.max(reach2, 1)) < 0.35) continue;   // round
            if (touch2 > 0.1 * edge2 || leak > 0.15 * edge2) continue;            // standing alone
            const ring = ringGreens(list, 0.5);
            if (!ring.length || ring.luma.filter((v) => v < 0.7 * gY).length > 0.25 * ring.length) continue; // not a dark patch in tall grass
            const spot = [(mx2 + 0.5) * pixel, (h - my2 - 0.5) * pixel];
            if (!pick || A > pick.A) pick = { list, spot, A };
          }
          return { pick, near: !!pick && Math.hypot(pick.spot[0] - sx, pick.spot[1] - sy) <= rD };
        };
        const foundD = [], chk = { on: 0, onFound: 0, between: 0, betweenFound: 0 };
        for (const [q, [lo, hi]] of searchRows) {
          for (let p = lo - 1; p <= hi + 1; p++) {
            if (occ2.has(p + "," + q)) continue;
            const s = spotAt(p, q);
            const r = s && findDark(s[0], s[1]);
            if (!r) continue;
            chk.on++;
            if (r.near) { chk.onFound++; foundD.push({ pos: [p, q], pick: r.pick }); }
            if (opts.debugYoung && r.pick) opts.debugYoung("don", s, r.pick.spot, r.pick.A, r.near);
          }
          for (let p = lo - 1; p <= hi; p++) {
            if (!(occ2.has(p + "," + q) && occ2.has((p + 1) + "," + q))) continue;   // between two trees
            const s = spotAt(p + 0.5, q);
            const r = s && findDark(s[0], s[1]);
            if (!r) continue;
            chk.between++;
            if (r.near) chk.betweenFound++;
            if (opts.debugYoung && r.pick) opts.debugYoung("dbetween", s, r.pick.spot, r.pick.A, r.near);
          }
        }
        const rOn = chk.onFound / Math.max(1, chk.on), rBe = chk.betweenFound / Math.max(1, chk.between);
        darkSearch = { ...chk, counted: chk.between >= 10 && chk.onFound >= 3 && rBe <= 0.25 * rOn, added: 0 };
        if (darkSearch.counted) {
          for (const f of foundD) {
            if (f.pick.list.some((u) => labels[u]) || occ2.has(siteOf(f.pos))) continue;
            const id = count + extra.length + 1;
            for (const u of f.pick.list) { labels[u] = id; mask[u] = 1; }
            extra.push({ pos: f.pos, spot: f.pick.spot, size: f.pick.list.length, young: true, dark: true });
            occ2.add(siteOf(f.pos));
            darkSearch.added++;
          }
        }
      }

      // Full-resolution look. A young crown is only a few pixels on the
      // analysis grid, so at every planting position still empty the
      // original image (about 5 cm) is read around the spot, and a young
      // crown is a cluster of leaf pixels standing alone on the ground (not
      // a band of grass, not shadow, not soil). Checked against the
      // positions in between like the search above, and added to it.
      const C = opts.chip;
      if (C && C.read && gridOk && shadowDir && C.width && C.height) {
        await step("Young trees: full-resolution look at the empty planting positions …");
        const sxI = C.width / w, syI = C.height / h;               // image pixels per grid pixel
        const native = pixel / Math.sqrt(sxI * syI);
        const kf = Math.max(1, Math.round(0.05 / native)), pf = native * kf;
        const half = rIn + 2.0;
        const done = new Set(occupied);
        for (const e of extra) if (e.pos) done.add(siteOf(e.pos));
        for (const e of extra) if (e.pos) placed.set(siteOf(e.pos), e.spot);
        const look = async (sx, sy) => {
          const gc = sx / pixel, gr = h - sy / pixel;
          const ci = Math.floor(gc), ri = Math.floor(gr);
          if (ci < 0 || ri < 0 || ci >= w || ri >= h || !valid[ri * w + ci] || toEdge[ri * w + ci] * pixel < 2.0) return null;
          const halfI = half / native;
          let x0 = Math.max(0, Math.floor(gc * sxI - halfI)), y0 = Math.max(0, Math.floor(gr * syI - halfI));
          let x1 = Math.min(C.width, Math.ceil(gc * sxI + halfI)), y1 = Math.min(C.height, Math.ceil(gr * syI + halfI));
          const fw = Math.floor((x1 - x0) / kf), fh = Math.floor((y1 - y0) / kf);
          if (fw < 8 || fh < 8) return null;
          x1 = x0 + fw * kf; y1 = y0 + fh * kf;
          const bands = await C.read(x0, y0, x1, y1);
          const fg = createGrid(x1 - x0, y1 - y0, fw, fh, { hasAlpha: !!C.hasAlpha, nodata: C.nodata, bits: 8 });
          fg.addRows(0, y1 - y0, bands);
          const F = fg.finish();
          const nf = fw * fh;
          const gIdx = new Int32Array(nf), mx = new Float64Array(nf), my = new Float64Array(nf);
          const free2 = new Uint8Array(nf), ex = new Float32Array(nf), lu = new Float32Array(nf);
          for (let fy = 0; fy < fh; fy++) for (let fx = 0; fx < fw; fx++) {
            const k = fy * fw + fx, ix = x0 + (fx + 0.5) * kf, iy = y0 + (fy + 0.5) * kf;
            const gx = Math.min(w - 1, Math.floor(ix / sxI)), gy = Math.min(h - 1, Math.floor(iy / syI)), g = gy * w + gx;
            gIdx[k] = g; mx[k] = (ix / sxI) * pixel; my[k] = (h - iy / syI) * pixel;
            const R = F[4 * k], G = F[4 * k + 1], B = F[4 * k + 2];
            ex[k] = (2 * G - R - B) / (R + G + B + 1); lu[k] = 0.299 * R + 0.587 * G + 0.114 * B;
            free2[k] = F[4 * k + 3] && valid[g] && !labels[g] && !trimmedAway[g] ? 1 : 0;
          }
          // leaf greenness smoothed over 3 x 3 pixels (single grass blades fade)
          const exS = new Float32Array(nf);
          for (let fy = 0; fy < fh; fy++) for (let fx = 0; fx < fw; fx++) {
            let s = 0, c = 0;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              const xx = fx + dx, yy = fy + dy;
              if (xx < 0 || yy < 0 || xx >= fw || yy >= fh) continue;
              s += ex[yy * fw + xx]; c++;
            }
            exS[fy * fw + fx] = s / c;
          }
          const dist = (k) => Math.hypot(mx[k] - sx, my[k] - sy);
          const bg = [], bgY = [];
          let ann = 0;
          for (let k = 0; k < nf; k++) {
            const d = dist(k);
            if (d <= rIn || d > rIn + 1.0) continue;
            ann++;
            if (free2[k]) { bg.push(exS[k]); bgY.push(lu[k]); }
          }
          if (bg.length < 0.4 * ann) return null;
          const bgYmed = percentile(bgY, 50);
          if (bgYmed < thresholds.darkY) return null;
          const bg50 = percentile(bg, 50);
          const thr = Math.max(Math.min(percentile(bg, 75) + 0.05, bg50 + 0.12), 0.5 * leafGreen);
          const leaf = (k) => free2[k] && exS[k] >= thr;
          const comp = new Int32Array(nf);
          let idc = 0, pick = null, pickB = null;
          const ringR = Math.max(1, Math.round(0.4 / pf));
          for (let k0 = 0; k0 < nf; k0++) {
            if (comp[k0] || !leaf(k0) || dist(k0) > rIn) continue;
            comp[k0] = ++idc;
            const list = [], stack = [k0];
            let leak = 0;
            while (stack.length) {
              const u = stack.pop(), ux = u % fw, uy = (u / fw) | 0;
              list.push(u);
              for (const [vx, vy] of [[ux - 1, uy], [ux + 1, uy], [ux, uy - 1], [ux, uy + 1]]) {
                if (vx < 0 || vy < 0 || vx >= fw || vy >= fh) { leak++; continue; }
                const v = vy * fw + vx;
                if (comp[v] || !leaf(v)) continue;
                if (dist(v) > rIn + 0.6) { leak++; continue; }
                comp[v] = idc;
                stack.push(v);
              }
            }
            const A = list.length * pf * pf;
            if (A < 0.15 || A > maxArea) continue;                              // young-crown sized
            const small = A < (opts.fineMinArea || 0.3);                        // (smaller: like a weed, unless it has a stem)
            const g = list.map((u) => exS[u]);
            const gmax = Math.max(...g);
            if (gmax - bg50 < 0.12) continue;                                   // much greener than the ground
            if (percentile(list.map((u) => ex[u]), 75) < 0.6 * leafGreen) continue; // leaf green
            let cx = 0, cy = 0;
            for (const u of list) { cx += u % fw; cy += (u / fw) | 0; }
            cx /= list.length; cy /= list.length;
            let reach2 = 0, edge = 0, touch = 0;
            const inL = new Set(list);
            let bx0 = fw, by0 = fh, bx1 = 0, by1 = 0;
            for (const u of list) {
              const ux = u % fw, uy = (u / fw) | 0;
              reach2 = Math.max(reach2, (ux - cx) ** 2 + (uy - cy) ** 2);
              if (ux < bx0) bx0 = ux; if (ux > bx1) bx1 = ux; if (uy < by0) by0 = uy; if (uy > by1) by1 = uy;
              for (const [vx, vy] of [[ux - 1, uy], [ux + 1, uy], [ux, uy - 1], [ux, uy + 1]]) {
                if (vx < 0 || vy < 0 || vx >= fw || vy >= fh) continue;
                const v = vy * fw + vx;
                if (inL.has(v)) continue;
                edge++;
                if (labels[gIdx[v]]) touch++;
              }
            }
            if (Math.sqrt(reach2) * pf > 0.45 * inRow) continue;               // compact, not a strip
            if (list.length / (Math.PI * Math.max(reach2, 1)) < 0.2) continue;
            if (touch > 0.15 * edge || leak > 0.15 * edge) continue;            // not a crown edge, not a band of grass
            // an island of leaves: little leaf-green ground within 0.4 m
            let ring = 0, ringGreen = 0, ringSoil = 0;
            for (let yy = Math.max(0, by0 - ringR); yy <= Math.min(fh - 1, by1 + ringR); yy++) {
              for (let xx = Math.max(0, bx0 - ringR); xx <= Math.min(fw - 1, bx1 + ringR); xx++) {
                const v = yy * fw + xx;
                if (inL.has(v) || !free2[v]) continue;
                let near2 = false;
                for (const u of list) { const ux = u % fw, uy = (u / fw) | 0; if ((ux - xx) ** 2 + (uy - yy) ** 2 <= ringR * ringR) { near2 = true; break; } }
                if (!near2) continue;
                ring++;
                if (exS[v] >= thr) ringGreen++;
                if (ex[v] < 0.05) ringSoil++;                                 // bare soil (sunlit or in its shadow), not green
              }
            }
            if (!ring || ringGreen > 0.2 * ring) continue;
            // On clean bare soil (a weeded tree strip): a lone green crown
            // there is a young tree (checked below against the positions in
            // between, separately from the rule with the shadow).
            const bare = ringSoil >= 0.6 * ring && list.length / (Math.PI * Math.max(reach2, 1)) >= 0.3;
            if (opts.debugFine) opts.debugFine("ring", [list.reduce((s, u) => s + mx[u], 0) / list.length, list.reduce((s, u) => s + my[u], 0) / list.length], null, A, bare, { soil: ringSoil / ring, round: list.length / (Math.PI * Math.max(reach2, 1)), green: ringGreen / ring });   // testing only
            // It stands up: its own compact shadow lies right beside it, on
            // the side the big trees' shadows fall (weeds and grass lie flat).
            const stands = (() => {
              const sdx = shadowDir[0], sdy = shadowDir[1];
              const rad = Math.sqrt(list.length / Math.PI), reachS = rad + 1.2 / pf;
              const isDark = (v) => free2[v] && !inL.has(v) && lu[v] < 0.55 * bgYmed;
              const seeds = [];
              for (let yy = Math.max(0, Math.floor(cy - reachS)); yy <= Math.min(fh - 1, Math.ceil(cy + reachS)); yy++) {
                for (let xx = Math.max(0, Math.floor(cx - reachS)); xx <= Math.min(fw - 1, Math.ceil(cx + reachS)); xx++) {
                  const ddx = xx - cx, ddy = yy - cy, d = Math.hypot(ddx, ddy);
                  if (d > reachS || d < 0.3 * rad) continue;
                  if ((ddx * sdx + ddy * sdy) / Math.max(d, 1e-6) < 0.7) continue;
                  const v = yy * fw + xx;
                  if (isDark(v)) seeds.push(v);
                }
              }
              if (!seeds.length) return false;
              const seen = new Set(seeds), st = seeds.slice();
              let bad = false;
              while (st.length && !bad) {
                const u = st.pop(), ux = u % fw, uy = (u / fw) | 0;
                for (const [vx, vy] of [[ux - 1, uy], [ux + 1, uy], [ux, uy - 1], [ux, uy + 1]]) {
                  if (vx < 0 || vy < 0 || vx >= fw || vy >= fh) { bad = true; break; }  // runs on: a big shadow
                  const v = vy * fw + vx;
                  if (seen.has(v) || inL.has(v)) continue;
                  if (labels[gIdx[v]]) { bad = true; break; }                          // a big tree's shadow
                  if (isDark(v)) { seen.add(v); st.push(v); }
                }
              }
              // a real tree shadow: dark, about the size of the crown (0.5 to
              // 2.5 times), and right next to it (measured on young pecans)
              const As = seen.size * pf * pf;
              if (bad) return false;
              const crownShadow = As >= 0.5 * A && As <= 2.5 * A && As <= 12 &&
                percentile([...seen].map((v) => lu[v]), 50) <= 0.45 * bgYmed &&
                [...seen].reduce((s, v) => s + ((v % fw) - cx) * sdx + (((v / fw) | 0) - cy) * sdy, 0) / seen.size / Math.max(rad, 1) <= 4;
              return crownShadow && !small;
            })();
            if (!stands && !bare) continue;
            const spot = [list.reduce((s, u) => s + mx[u], 0) / list.length, list.reduce((s, u) => s + my[u], 0) / list.length];
            const score = A * (gmax - bg50);
            const cand = { score, spot, cells: list.map((u) => gIdx[u]), A };
            if (stands && (!pick || score > pick.score)) pick = cand;
            if (bare && (!pickB || score > pickB.score)) pickB = cand;
          }
          const nearOf = (pk) => !!pk && Math.hypot(pk.spot[0] - sx, pk.spot[1] - sy) <= rIn;
          return { pick, near: nearOf(pick), pickB, nearB: nearOf(pickB) };
        };
        const found2 = [], picks2 = new Map(), found3 = [], picks3 = new Map();
        const check2 = { on: 0, onFound: 0, between: 0, betweenFound: 0 };
        const check3 = { on: 0, onFound: 0, between: 0, betweenFound: 0 };
        // The positions in between (where nothing was planted) only serve as
        // the weed check: a sample of whole rows (about 1200 places) is enough,
        // and it saves most of the reading of the full-resolution image.
        let betweenAll = 0;
        for (const [, [lo, hi]] of searchRows) betweenAll += hi - lo + 2;
        const betweenStride = Math.max(1, Math.ceil(betweenAll / (opts.fineBetweenMax ?? 1200)));
        let rowNo = 0;
        for (const [q, [lo, hi]] of searchRows) {
          const sampleRow = rowNo % betweenStride === 0;
          await tick("Young trees: full-resolution look at the empty planting positions", rowNo++, searchRows.size);
          for (let p = lo - 1; p <= hi + 1; p++) {
            if (done.has(p + "," + q)) continue;
            const s = spotAt(p, q);
            const r = s && await look(s[0], s[1]);
            if (!r) continue;
            check2.on++; check3.on++;
            if (r.near) check2.onFound++;
            if (r.nearB) check3.onFound++;
            if (r.pick) found2.push({ pos: [p, q], pick: r.pick });
            if (r.pickB) found3.push({ pos: [p, q], pick: r.pickB });
          }
          for (let p = lo - 1; p <= hi && sampleRow; p++) {
            if (betweenPicks.has(p + "," + q)) continue;     // green already found there by the search above
            const s = spotAt(p + 0.5, q);
            const r = s && await look(s[0], s[1]);
            if (!r) continue;
            check2.between++; check3.between++;
            if (r.near) picks2.set(p + "," + q, { p, q, pick: r.pick });
            if (r.nearB) picks3.set(p + "," + q, { p, q, pick: r.pickB });
          }
        }
        const inRun2 = (b2) => picks2.has((b2.p - 1) + "," + b2.q) || picks2.has((b2.p + 1) + "," + b2.q);
        const runs2 = [...picks2.values()].filter(inRun2);
        check2.betweenFound = picks2.size - runs2.length;
        // (from a sample of the in-between places the weed rate is uncertain:
        // counted one weed more, so a lucky sample never lets weeds in)
        const extraWeed = betweenStride > 1 ? 1 : 0;
        const rate2On = check2.onFound / Math.max(1, check2.on), rate2Between = (check2.betweenFound + extraWeed) / Math.max(1, check2.between);
        fineSearch = { ...check2, runs: runs2.length, counted: check2.between >= 20 && check2.onFound >= 3 && rate2Between <= 0.25 * rate2On, added: 0, between_rows_sampled: `1 in ${betweenStride}` };
        // the lone green crowns on clean bare soil: their own check
        const inRun3 = (b3) => picks3.has((b3.p - 1) + "," + b3.q) || picks3.has((b3.p + 1) + "," + b3.q);
        const runs3 = [...picks3.values()].filter(inRun3);
        check3.betweenFound = picks3.size - runs3.length;
        const rate3On = check3.onFound / Math.max(1, check3.on), rate3Between = (check3.betweenFound + extraWeed) / Math.max(1, check3.between);
        fineSearch.bare_soil = { found_on_positions: check3.onFound, found_between: check3.betweenFound, counted: check3.between >= 20 && check3.onFound >= 3 && rate3Between <= 0.25 * rate3On, added: 0 };
        {
          const commit2 = (pos2, pick) => {
            if (done.has(siteOf(pos2))) return;
            const cover = new Map();
            for (const g of pick.cells) cover.set(g, (cover.get(g) || 0) + 1);
            const cells = [...cover.entries()].filter(([g, c]) => !labels[g] && c * pf * pf >= 0.3 * area).map(([g]) => g);
            if (!cells.length) {
              const gc = Math.floor(pick.spot[0] / pixel), gr = h - 1 - Math.floor(pick.spot[1] / pixel), g = gr * w + gc;
              if (gc < 0 || gr < 0 || gc >= w || gr >= h || labels[g]) return;
              cells.push(g);
            }
            const id = count + extra.length + 1;
            for (const g of cells) { labels[g] = id; mask[g] = 1; }
            extra.push({ pos: pos2, spot: pick.spot, size: cells.length, young: true });
            done.add(siteOf(pos2));
            fineSearch.added++;
            return true;
          };
          if (fineSearch.counted) {
            for (const f of found2) commit2(f.pos, f.pick);
            for (const b2 of runs2.sort((x, y) => x.q - y.q || x.p - y.p)) {
              const p2 = [b2.p, b2.p + 1].find((pp) => !done.has(pp + "," + b2.q));
              if (p2 !== undefined) commit2([p2, b2.q], b2.pick);
            }
          }
          if (fineSearch.bare_soil.counted) {
            for (const f of found3) if (commit2(f.pos, f.pick)) fineSearch.bare_soil.added++;
            for (const b3 of runs3.sort((x, y) => x.q - y.q || x.p - y.p)) {
              const p3 = [b3.p, b3.p + 1].find((pp) => !done.has(pp + "," + b3.q));
              if (p3 !== undefined && commit2([p3, b3.q], b3.pick)) fineSearch.bare_soil.added++;
            }
          }
        }
      }

      // Row walk: along every row of trees (its own line, on to the end of
      // its tree strip) young trees are looked for between and beyond the
      // trees, also where the trees stand at another spacing than the grid
      // (a block planted differently; young trees replanted at their own
      // spacing). Only where the grid is the planting design, only young
      // crowns of at least 0.3 m², each at least about a tree spacing from
      // every tree of its row (so never a weed beside a tree), and only when
      // the same walk along the grass alleys finds almost nothing (below).
      if (gridSearch && (gridSearch.gridOk || opts.forceRowWalk)) {
        await step("Young trees: walking along every row …");
        const ah = [a[0] / inRow, a[1] / inRow];
        const Uf = (p2) => p2[0] * ah[0] + p2[1] * ah[1], Vf = (p2) => p2[0] * acr[0] + p2[1] * acr[1];
        const rows2 = new Map(), occ = new Set();
        const addPt = (q, pt, ps) => { if (!rows2.has(q)) rows2.set(q, []); rows2.get(q).push({ u: Uf(pt), v: Vf(pt), pos: ps, pt }); };
        for (let t = 0; t < count; t++) if (pos[t] && alive[t]) { addPt(pos[t][1], pts[t], pos[t]); occ.add(siteOf(pos[t])); }
        for (const e of extra) if (e.pos) { addPt(e.pos[1], e.spot, e.pos); occ.add(siteOf(e.pos)); }
        const minGap = 0.55 * inRow;
        rowWalk = { rows: 0, onRows: 0, inAlleys: 0, counted: false, added: 0 };
        const cands = [];
        // walk one line (the row, or the alley beside it: lineShift = 0 or
        // half a row spacing); young crowns found, at least minGap apart
        const walk = (list, lineShift, keep, finder = (x, y) => findSapling(x, y, L), minA = 0.45, tag = null, cfg = {}) => {
          const clearMin = cfg.clear ?? 1.0, gapMin = cfg.minGap ?? minGap;
          const nearOwn = (u, k) => list.map((o) => [Math.abs(o.u - u), o]).sort((x, y) => x[0] - y[0]).slice(0, k).map((x) => x[1]);
          const vAt = (u) => percentile(nearOwn(u, 3).map((o) => o.v), 50) + lineShift;
          const picks = [];
          // three lanes along the line (a big tree's top may sit off the strip centre)
          for (let u = list[0].u - 3 * inRow; u <= list[list.length - 1].u + 3 * inRow; u += rIn) for (const lane of [0, -0.8, 0.8]) {
            const v = vAt(u) + lane * rIn;
            const r = finder(u * ah[0] + v * acr[0], u * ah[1] + v * acr[1]);
            if (!r || !r.pick || r.pick.list.length * area < minA || r.pick.list.length * area > 3.5) continue;  // young-crown sized
            const pk = r.pick, pu = Uf(pk.spot);
            if (Math.abs(Vf(pk.spot) - vAt(pu)) > 1.6 * rIn) continue;                    // on the line
            let clear = Infinity;
            for (const u2 of pk.list) if (toCrown[u2] < clear) clear = toCrown[u2];
            if (clear * pixel < clearMin) continue;                                        // standing clear of big crowns
            if (picks.some((o) => Math.hypot(o.spot[0] - pk.spot[0], o.spot[1] - pk.spot[1]) < 0.5)) continue;
            picks.push(pk);
          }
          picks.sort((x, y) => y.list.length - x.list.length);
          const taken = lineShift ? [] : list.map((o) => o.u), out = [];
          for (const pk of picks) {
            const pu = Uf(pk.spot);
            if (taken.some((tu) => Math.abs(tu - pu) < gapMin)) continue;
            taken.push(pu);
            out.push(pk);
          }
          if (keep) for (const pk of out) keep.push({ pk, list, nearOwn });
          if (opts.debugYoung && tag) for (const pk of out) opts.debugYoung(tag + (keep ? "_row" : "_alley"), pk.spot, pk.spot, pk.list.length * area, pk.info || true);   // testing only
          return out.length;
        };
        let walkNo = 0;
        for (const list of rows2.values()) {
          await tick("Young trees: walking along every row (1 of 4)", walkNo++, rows2.size);
          if (list.length < 2) continue;
          rowWalk.rows++;
          list.sort((p1, p2) => p1.u - p2.u);
          rowWalk.onRows += walk(list, 0, cands);
          // the alley beside the row, where nothing was planted: the check
          // (the weed check along the alleys: every second alley, counted twice)
          if (walkNo % 2) rowWalk.inAlleys += 2 * walk(list, 0.5 * rowSp, null);
        }
        // (a third of the rate on the rows: one weed more or less in the
        // alleys must not decide; weedy fields find many times more there)
        rowWalk.counted = rowWalk.onRows >= 3 && rowWalk.inAlleys <= 0.35 * rowWalk.onRows + 1;
        // (where the alleys show a few weeds too, but not more than the rows:
        // only finds right on an empty planting place count, since weeds lie
        // anywhere and young trees stand on the places. Weedy fields, with
        // many times more in the alleys, count none.)
        const onPlacesOnly = !rowWalk.counted && rowWalk.onRows >= 3 && rowWalk.inAlleys <= rowWalk.onRows + 1;
        rowWalk.on_places_only = onPlacesOnly;
        for (const { pk, nearOwn } of rowWalk.counted || onPlacesOnly ? cands : []) {
          const pu = Uf(pk.spot);
          {
            if (pk.list.some((u2) => labels[u2])) continue;
            // its planting position when that is free and close, else off the grid
            let ps = null;
            const o = nearOwn(pu, 1)[0];
            const yp = youngPlace(pk.spot, o);
            if (yp) {
              const [uu, vv, tolU] = yp;
              const pp = Math.round(uu), qq = Math.round(vv);
              if (Math.abs(uu - pp) <= (onPlacesOnly ? 0.3 : tolU) && Math.abs(vv - qq) <= (onPlacesOnly ? 0.2 : 0.3) && !occ.has(pp + "," + qq)) ps = [pp, qq];
            }
            if (!ps && onPlacesOnly) continue;
            if (ps) occ.add(siteOf(ps));
            const id = count + extra.length + 1;
            for (const u2 of pk.list) { labels[u2] = id; mask[u2] = 1; }
            extra.push({ pos: ps, spot: pk.spot, size: pk.list.length, young: true });
            rowWalk.added++;
            const lst = cands.find((c) => c.pk === pk).list;
            lst.push({ u: pu, v: Vf(pk.spot), pos: ps, pt: pk.spot });
          }
        }

        // The same walk for dark young crowns (young pecans in weeds that
        // stand a little off the exact spacing), with the same alley check.
        if (findDark) {
          for (const e of extra) if (e.young && e.pos) {
            const lst = rows2.get(e.pos[1]);
            if (lst && !lst.some((o) => Math.abs(o.u - Uf(e.spot)) < 0.1)) lst.push({ u: Uf(e.spot), v: Vf(e.spot), pos: e.pos, pt: e.spot });
          }
          const cands3 = [];
          darkWalk = { onRows: 0, inAlleys: 0, counted: false, added: 0 };
          walkNo = 0;
          for (const list of rows2.values()) {
            await tick("Young trees: walking along every row (2 of 4)", walkNo++, rows2.size);
            if (list.length < 2) continue;
            list.sort((p1, p2) => p1.u - p2.u);
            darkWalk.onRows += walk(list, 0, cands3, findDark, 0.25);
            if (walkNo % 2) darkWalk.inAlleys += 2 * walk(list, 0.5 * rowSp, null, findDark, 0.25);
          }
          darkWalk.counted = darkWalk.onRows >= 3 && darkWalk.inAlleys <= 0.15 * darkWalk.onRows + 1;
          for (const { pk, nearOwn } of darkWalk.counted ? cands3 : []) {
            if (pk.list.some((u2) => labels[u2])) continue;
            const pu = Uf(pk.spot);
            let ps = null;
            const o = nearOwn(pu, 1)[0];
            const yp = youngPlace(pk.spot, o);
            if (yp) {
              const [uu, vv, tolU] = yp;
              const pp = Math.round(uu), qq = Math.round(vv);
              if (Math.abs(uu - pp) <= tolU && Math.abs(vv - qq) <= 0.3 && !occ.has(pp + "," + qq)) ps = [pp, qq];
            }
            if (ps) occ.add(siteOf(ps));
            const id = count + extra.length + 1;
            for (const u2 of pk.list) { labels[u2] = id; mask[u2] = 1; }
            extra.push({ pos: ps, spot: pk.spot, size: pk.list.length, young: true, dark: true });
            darkWalk.added++;
          }
        }

        // Young crowns in half shade or with darker leaves (between the
        // sunlit and the dark rules: 55 to 70 % as bright as the ground
        // around them, a little less green than the ground's best): one
        // more walk along the rows, with its own check along the alleys.
        if (opts.midWalk !== false) {
          const Lm = { ...L, sunlit: 0.55, darkMin: 0.85, contrast: 0.08 };
          for (const e of extra) if (e.young && e.pos) {
            const lst = rows2.get(e.pos[1]);
            if (lst && !lst.some((o) => Math.abs(o.u - Uf(e.spot)) < 0.1)) lst.push({ u: Uf(e.spot), v: Vf(e.spot), pos: e.pos, pt: e.spot });
          }
          const candsM = [];
          midWalk = { onRows: 0, inAlleys: 0, counted: false, added: 0 };
          const finderM = (x, y) => findSapling(x, y, Lm);
          walkNo = 0;
          for (const list of rows2.values()) {
            await tick("Young trees: walking along every row (3 of 4)", walkNo++, rows2.size);
            if (list.length < 2) continue;
            list.sort((p1, p2) => p1.u - p2.u);
            midWalk.onRows += walk(list, 0, candsM, finderM);
            if (walkNo % 2) midWalk.inAlleys += 2 * walk(list, 0.5 * rowSp, null, finderM);
          }
          midWalk.counted = midWalk.onRows >= 3 && midWalk.inAlleys <= 0.15 * midWalk.onRows + 1;
          for (const { pk, nearOwn } of midWalk.counted ? candsM : []) {
            if (pk.list.some((u2) => labels[u2])) continue;
            const pu = Uf(pk.spot);
            let ps = null;
            const o = nearOwn(pu, 1)[0];
            const yp = youngPlace(pk.spot, o);
            if (yp) {
              const [uu, vv, tolU] = yp;
              const pp = Math.round(uu), qq = Math.round(vv);
              if (Math.abs(uu - pp) <= tolU && Math.abs(vv - qq) <= 0.3 && !occ.has(pp + "," + qq)) ps = [pp, qq];
            }
            if (ps) occ.add(siteOf(ps));
            const id = count + extra.length + 1;
            for (const u2 of pk.list) { labels[u2] = id; mask[u2] = 1; }
            extra.push({ pos: ps, spot: pk.spot, size: pk.list.length, young: true });
            midWalk.added++;
          }
        }

        // Young pecans the colour rules above miss (smaller, darker, at the
        // strip edge): any plant on the row whose leaves the pecan-canopy
        // classifier of this image recognises (grass and weeds it does not),
        // outlined from those leaves out to the plant's edge. Walked along
        // every row (young trees at 20 ft or closer, at least about 10 ft
        // apart), checked along the grass alleys like the walks above.
        if (opts.leafWalk !== false && small) {
          const rowOf = (pt) => {
            let best = null, bd = Infinity;
            for (const [q, lst] of rows2) {
              if (!lst.length) continue;
              const vv = percentile(lst.map((o) => o.v), 50), d = Math.abs(vv - Vf(pt));
              if (d < bd) { bd = d; best = q; }
            }
            return bd < 0.5 * rowSp ? best : null;
          };
          for (const e of extra) if (e.young) {
            const q = e.pos ? e.pos[1] : rowOf(e.spot), lst = q !== null ? rows2.get(q) : null;
            if (lst && !lst.some((o) => Math.abs(o.u - Uf(e.spot)) < 0.1)) lst.push({ u: Uf(e.spot), v: Vf(e.spot), pos: e.pos, pt: e.spot });
          }
          const grow = Math.max(1, Math.round(0.6 / pixel));
          const findLeafy = (sx, sy) => {
            const cc = Math.floor(sx / pixel), rr = h - 1 - Math.floor(sy / pixel);
            if (cc < R || rr < R || cc >= w - R || rr >= h - R) return null;
            if (!valid[rr * w + cc] || toEdge[rr * w + cc] * pixel < 2.0) return null;
            const soil = [];
            for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
              const d = Math.hypot(x - cc, y - rr) * pixel, k = y * w + x;
              if (d > rIn && d <= rOut && free(k) && !small[k]) soil.push(exgAt(k));
            }
            if (soil.length < 20) return null;
            const thrG = percentile(soil, 50) + 0.04;
            const seen = new Set();
            let pick = null;
            for (let y = rr - R; y <= rr + R; y++) for (let x = cc - R; x <= cc + R; x++) {
              const k0 = y * w + x;
              if (seen.has(k0) || !small[k0] || !free(k0) || Math.hypot(x - cc, y - rr) * pixel > rIn) continue;
              // the leaves the classifier recognises ...
              const core = [], st = [k0];
              seen.add(k0);
              while (st.length) {
                const u = st.pop(), ux = u % w, uy = (u / w) | 0;
                core.push(u);
                for (const [dx, dy] of hop) {
                  const vx = ux + dx, vy = uy + dy, v = vy * w + vx;
                  if (vx < cc - R || vx > cc + R || vy < rr - R || vy > rr + R || seen.has(v)) continue;
                  if (!small[v] || !free(v)) continue;
                  seen.add(v); st.push(v);
                }
              }
              const whyL = (reason, lst) => { if (opts.debugYoung) { let a2 = 0, b2 = 0; for (const u of lst) { a2 += u % w; b2 += (u / w) | 0; } opts.debugYoung("leafwhy", [(a2 / lst.length + 0.5) * pixel, (h - b2 / lst.length - 0.5) * pixel], [sx, sy], lst.length * area, reason); } };   // testing only
              if (core.length * area < (opts.leafCore ?? 0.05)) { whyL("core", core); continue; }
              // ... and the rest of the plant: green pixels joined to them, up to 0.6 m out
              const inP = new Map(core.map((u) => [u, 0]));
              const q2 = core.slice();
              for (let qi = 0; qi < q2.length; qi++) {
                const u = q2[qi], ux = u % w, uy = (u / w) | 0, du = inP.get(u);
                if (du >= grow) continue;
                for (const [dx, dy] of hop) {
                  const vx = ux + dx, vy = uy + dy, v = vy * w + vx;
                  if (vx < 0 || vy < 0 || vx >= w || vy >= h || inP.has(v) || !free(v) || exgAt(v) < thrG) continue;
                  inP.set(v, du + 1); q2.push(v);
                }
              }
              const list = [...inP.keys()];
              const A = list.length * area;
              if (A < 0.15 || A > 4) { whyL("size", list); continue; }
              let mx2 = 0, my2 = 0;
              for (const u of list) { mx2 += u % w; my2 += (u / w) | 0; }
              mx2 /= list.length; my2 /= list.length;
              let reach2 = 0, edgeOut = 0;
              for (const u of list) {
                reach2 = Math.max(reach2, ((u % w) - mx2) ** 2 + (((u / w) | 0) - my2) ** 2);
                if (inP.get(u) >= grow) edgeOut++;
              }
              if (Math.sqrt(reach2) * pixel > 0.3 * inRow) { whyL("band", list); continue; } // a plant, not a band
              if (edgeOut > 0.25 * list.length) { whyL("grass", list); continue; }     // green going on: grass
              // it stands on the bare tree strip: at least 40 % of the ground
              // right around it (0.4 m) is bare soil, not grass
              {
                const rg = Math.max(1, Math.round(0.4 / pixel)), ringSeen = new Set();
                let ringN = 0, ringBare = 0;
                for (const u of list) {
                  const ux = u % w, uy = (u / w) | 0;
                  for (let dy = -rg; dy <= rg; dy++) for (let dx = -rg; dx <= rg; dx++) {
                    const vx = ux + dx, vy = uy + dy, v = vy * w + vx;
                    if (vx < 0 || vy < 0 || vx >= w || vy >= h || inP.has(v) || ringSeen.has(v) || dx * dx + dy * dy > rg * rg) continue;
                    ringSeen.add(v);
                    if (!free(v)) continue;
                    ringN++;
                    if (exgAt(v) < 0.06) ringBare++;
                  }
                }
                if (!ringN || ringBare < (opts.leafRing ?? 0.4) * ringN) { whyL("ring " + (ringBare / Math.max(1, ringN)).toFixed(2), list); continue; }
              }
              whyL("OK", list);
              const score = core.length;
              let gSum = 0, yS = 0;
              for (const u of core) { gSum += exgAt(u); yS += lumaAt(u); }
              if (!pick || score > pick.score) pick = { list, score, spot: [(mx2 + 0.5) * pixel, (h - my2 - 0.5) * pixel], info: { coreA: core.length * area, coreFrac: core.length / list.length, coreExg: gSum / core.length, coreY: yS / core.length, soil: thrG - 0.04 } };
            }
            return { pick, near: !!pick && Math.hypot(pick.spot[0] - sx, pick.spot[1] - sy) <= rIn };
          };
          const candsL = [];
          leafWalk = { onRows: 0, inAlleys: 0, counted: false, added: 0 };
          walkNo = 0;
          for (const list of rows2.values()) {
            await tick("Young trees: walking along every row (4 of 4)", walkNo++, rows2.size);
            if (list.length < 2) continue;
            list.sort((p1, p2) => p1.u - p2.u);
            // young trees at 20 ft or closer: down to 0.4 of the spacing apart
            const cfgL = { minGap: 0.4 * inRow, clear: 0.6 };
            leafWalk.onRows += walk(list, 0, candsL, findLeafy, 0.15, "leaf", cfgL);
            if (walkNo % 2) leafWalk.inAlleys += 2 * walk(list, 0.5 * rowSp, null, findLeafy, 0.15, "leaf", cfgL);
          }
          // (a small field: two finds on the rows and none at all in the alleys)
          leafWalk.counted = (leafWalk.onRows >= 3 && leafWalk.inAlleys <= 0.15 * leafWalk.onRows + 1) || (leafWalk.onRows >= 2 && leafWalk.inAlleys === 0);
          // With the DSM: a young pecan stands up (0.4 to 4 m), weeds lie low,
          // and over 4 m it is the edge of a big tree. Where many of the finds
          // stand up (30 %), the walk is trusted (small young trees the DSM
          // cannot see count too); elsewhere only the finds that stand up.
          // (Without a DSM the alley check alone decides.)
          const heightAt = (pt) => {
            if (!chm) return NaN;
            const c0 = Math.floor(pt[0] / pixel), r0 = h - 1 - Math.floor(pt[1] / pixel), rr2 = Math.max(1, Math.round(0.5 / pixel));
            let mx = -Infinity;
            for (let y = Math.max(0, r0 - rr2); y <= Math.min(h - 1, r0 + rr2); y++) for (let x = Math.max(0, c0 - rr2); x <= Math.min(w - 1, c0 + rr2); x++) {
              const v = chm[y * w + x];
              if (Number.isFinite(v) && v > mx) mx = v;
            }
            return mx;
          };
          for (const c of candsL) c.height = heightAt(c.pk.spot);
          const measured = candsL.filter((c) => Number.isFinite(c.height));
          const standing = measured.filter((c) => c.height >= 0.4 && c.height <= 4).length;
          leafWalk.standing_up = standing;
          // (on a coarse analysis grid, over 20 cm, such small plants cannot
          // be judged by their colour: there only the finds that stand up)
          leafWalk.trusted = pixel <= 0.2 && (!measured.length || standing >= 0.3 * measured.length);
          leafWalk.flat_on_their_place = 0;
          for (const { pk, nearOwn, height } of leafWalk.counted ? candsL : []) {
            if (Number.isFinite(height) && height > 4) continue;
            if (pk.list.some((u2) => labels[u2])) continue;
            const pu = Uf(pk.spot);
            let ps = null, onPlace = false;
            const o = nearOwn(pu, 1)[0];
            const yp = youngPlace(pk.spot, o);
            if (yp) {
              const [uu, vv, tolU] = yp;
              const pp = Math.round(uu), qq = Math.round(vv);
              if (Math.abs(uu - pp) <= tolU && Math.abs(vv - qq) <= 0.3 && !occ.has(pp + "," + qq)) ps = [pp, qq];
              onPlace = !!ps && Math.abs(uu - pp) <= (opts.flatPlaceU ?? 0.3) && Math.abs(vv - qq) <= (opts.flatPlaceV ?? 0.2);
            }
            // (a find the elevation model shows flat counts only on its own
            // planting place: a sapling is too thin for the DSM, a weed
            // between the places is not a pecan)
            if (Number.isFinite(height) && !leafWalk.trusted && height < 0.4) {
              if (!onPlace || opts.flatOnPlace === false) continue;
              leafWalk.flat_on_their_place++;
            }
            if (ps) occ.add(siteOf(ps));
            const id = count + extra.length + 1;
            for (const u2 of pk.list) { labels[u2] = id; mask[u2] = 1; }
            extra.push({ pos: ps, spot: pk.spot, size: pk.list.length, young: true });
            leafWalk.added++;
          }
        }
      }

      // The whole young tree, not only its core: each young crown's outline
      // grows over the leaves joined to it (pixels the pecan classifier
      // calls canopy, or clearly greener than the soil around), up to 0.5 m
      // out. Where that would spread into grass (much more than the crown
      // itself), only the classifier's leaves are added.
      if (opts.youngOutline !== false && extra.length) {
        const own = new Map();
        for (let i = 0; i < n; i++) {
          const l = labels[i];
          if (l > count && extra[l - count - 1] && extra[l - count - 1].young) {
            if (!own.has(l)) own.set(l, []);
            own.get(l).push(i);
          }
        }
        const reachG = Math.max(1, Math.round(0.5 / pixel)), r1 = Math.round(1.0 / pixel), r2 = Math.round(2.0 / pixel);
        const isFree = (k) => valid[k] && !labels[k] && !trimmedAway[k];
        for (const [l, pix] of own) {
          let cx = 0, cy = 0;
          for (const u of pix) { cx += u % w; cy += (u / w) | 0; }
          cx = Math.round(cx / pix.length); cy = Math.round(cy / pix.length);
          const soil = [];
          for (let y = Math.max(0, cy - r2); y <= Math.min(h - 1, cy + r2); y += 2) for (let x = Math.max(0, cx - r2); x <= Math.min(w - 1, cx + r2); x += 2) {
            const d = Math.hypot(x - cx, y - cy), k = y * w + x;
            if (d >= r1 && d <= r2 && isFree(k) && !(small && small[k])) soil.push(exgAt(k));
          }
          if (soil.length < 10) continue;
          const thr = percentile(soil, 50) + 0.05;
          const growBy = (leafOnly) => {
            const dist = new Map(pix.map((u) => [u, 0])), q = pix.slice(), added = [];
            let atEdge = 0;
            for (let qi = 0; qi < q.length; qi++) {
              const u = q[qi], ux = u % w, uy = (u / w) | 0, du = dist.get(u);
              if (du >= reachG) continue;
              for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
                const vx = ux + dx, vy = uy + dy, v = vy * w + vx;
                if (vx < 0 || vy < 0 || vx >= w || vy >= h || dist.has(v) || !isFree(v)) continue;
                const leaf = small && small[v];
                if (!leaf && (leafOnly || exgAt(v) < thr)) continue;
                dist.set(v, du + 1); q.push(v); added.push(v);
                if (du + 1 >= reachG) atEdge++;
              }
            }
            return { added, atEdge };
          };
          let g = growBy(false);
          if (g.added.length > Math.max(0.6 / area, 1.5 * pix.length) || g.atEdge > 0.3 * Math.max(1, g.added.length)) g = growBy(true);
          if (g.added.length > Math.max(0.6 / area, 1.5 * pix.length)) continue;
          for (const v of g.added) { labels[v] = l; mask[v] = 1; }
          extra[l - count - 1].size += g.added.length;
        }
      }

      // Young trees stand on the planted strip. Where they do so in this
      // field (most young crowns have bare soil around them), a "young
      // crown" with grass all around (under 40 % bare soil within 1 m) is
      // a tuft of grass at the strip edge: not counted.
      if (opts.youngOnStrip !== false && extra.some((e) => e.young)) {
        const ownPix = new Map();
        for (let i = 0; i < n; i++) {
          const l = labels[i];
          if (l > count && extra[l - count - 1] && extra[l - count - 1].young) {
            if (!ownPix.has(l)) ownPix.set(l, []);
            ownPix.get(l).push(i);
          }
        }
        const rIn2 = Math.max(1, Math.round(0.3 / pixel)), rOut2 = Math.max(rIn2 + 1, Math.round(1.0 / pixel));
        const bareOf = new Map();
        for (const [l, pix] of ownPix) {
          const dist = new Map(pix.map((u) => [u, 0])), q = pix.slice();
          let ring = 0, bare = 0;
          for (let qi = 0; qi < q.length; qi++) {
            const u = q[qi], du = dist.get(u), ux = u % w, uy = (u / w) | 0;
            if (du >= rOut2) continue;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              const vx = ux + dx, vy = uy + dy, v = vy * w + vx;
              if (vx < 0 || vy < 0 || vx >= w || vy >= h || dist.has(v)) continue;
              dist.set(v, du + 1); q.push(v);
              if (du + 1 > rIn2 && valid[v] && !labels[v]) { ring++; if (exgAt(v) < 0.06) bare++; }
            }
          }
          if (ring) bareOf.set(l, bare / ring);
        }
        const fr = [...bareOf.values()];
        youngStrip = { median_bare_soil_around: fr.length ? percentile(fr, 50) : null, applied: false, removed: 0 };
        // (not for young trees found as dark bushes in weeds, nor for those the
        // elevation model shows standing 0.4 to 4 m tall: grass lies flat)
        const standsUp = (pix) => {
          if (!chm) return false;
          let mx = -Infinity;
          for (const u of pix) { const v = chm[u]; if (Number.isFinite(v) && v > mx) mx = v; }
          return mx >= 0.4 && mx <= 4;
        };
        // (in weedy strips (Register, Harpe South: about 0.6 bare) real young
        // trees have weeds around them too: there only a small one, under
        // 2 m², is taken for a tuft of grass)
        const weedy = fr.length && percentile(fr, 50) < 0.8;
        if (fr.length >= 10 && percentile(fr, 50) >= 0.6) {
          youngStrip.applied = true;
          for (const [l, f] of bareOf) {
            if (f >= 0.4 || extra[l - count - 1].dark || standsUp(ownPix.get(l))) continue;
            if (weedy && ownPix.get(l).length * area >= 2.0) continue;
            for (const u of ownPix.get(l)) { labels[u] = 0; mask[u] = 0; }
            extra[l - count - 1].drop = true;
            youngStrip.removed++;
          }
        }
      }

      // With the tree height: a young tree stands up from the ground on its
      // own (its own top at least 0.8 m high, measured away from the edge of
      // any other crown, so a big neighbour's height does not count). A flat
      // green patch (weeds, grass, stump sprouts, a green mark on the soil)
      // is no pecan, however green it is. A tiny piece (under 1 m²) that is
      // over 3 m high next to a crown over 4.5 m is a sliver of that big
      // crown, not a young tree. (Checked by eye on Register and Barber: the
      // flat ones are low weed patches on the strip, the real replants show
      // a top 1 to 5 m high.)
      if (chm && opts.youngMustStand !== false && extra.some((e) => e.young && !e.drop)) {
        const rE = Math.max(1, Math.round(0.4 / pixel)), rD = Math.round(1.5 / pixel);
        const top = new Map(), npx = new Map(), sx = new Map(), sy = new Map();
        for (let i = 0; i < n; i++) {
          const l = labels[i];
          if (l <= count) continue;
          const e = extra[l - count - 1];
          if (!e || !e.young || e.drop) continue;
          const x = i % w, y = (i / w) | 0;
          npx.set(l, (npx.get(l) || 0) + 1);
          sx.set(l, (sx.get(l) || 0) + x); sy.set(l, (sy.get(l) || 0) + y);
          let edge = false;
          for (let dy = -rE; dy <= rE && !edge; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -rE; dx <= rE; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= w) continue;
              const m = labels[yy * w + xx];
              if (m && m !== l) { edge = true; break; }
            }
          }
          if (edge || !Number.isFinite(chm[i])) continue;
          if (!top.has(l) || chm[i] > top.get(l)) top.set(l, chm[i]);
        }
        youngFlat = 0; youngSliver = 0; youngOnPlace = 0;
        // A young sapling (one or two years) is too thin for the drone's
        // elevation model: it shows 0.2 to 0.5 m however tall it is. So a flat
        // young tree still counts when it is a pecan by the farmer's spacing:
        // it sits ON its planting place, on the row line (within 0.3 of the
        // spacing along the row and 0.2 of a row across), and it stands on
        // the bare tree strip (at least half of the ground within 1 m around
        // it is bare, not grass). A flat green patch between the planting
        // places, off the row line or in grass is a weed: not counted.
        const ownPixF = new Map();
        for (let i = 0; i < n; i++) {
          const l = labels[i];
          if (l > count && extra[l - count - 1] && extra[l - count - 1].young && !extra[l - count - 1].drop) {
            if (!ownPixF.has(l)) ownPixF.set(l, []);
            ownPixF.get(l).push(i);
          }
        }
        const onItsPlace = (e, l) => {
          if (!e.pos || !npx.get(l)) return null;
          const cx = (sx.get(l) / npx.get(l) + 0.5) * pixel, cy = (h - sy.get(l) / npx.get(l) - 0.5) * pixel;
          const yp = youngPlace([cx, cy], null);
          if (!yp) return null;
          return [yp[0] - e.pos[0], yp[1] - e.pos[1], cx, cy];
        };
        const bareAround = (l) => {
          const pixL = ownPixF.get(l);
          if (!pixL) return 0;
          const ring = ringGreens(pixL, 1.0);
          return ring.length >= 8 ? ring.filter((v) => v < 0.06).length / ring.length : 0;
        };
        extra.forEach((e, k) => {
          if (!e.young || e.drop || e.standing) return;
          const l = count + k + 1, hmax = top.has(l) ? top.get(l) : 0;
          const m2 = (npx.get(l) || 0) * area;
          if (hmax < 0.8) {
            const off = onItsPlace(e, l), bare = bareAround(l);
            // (on the bare strip: within 0.35 of the spacing of its place and
            // 0.2 of a row of the row line; in a grassy strip (a quarter of
            // the ground around it bare at least) only right on the place:
            // within 0.2 of the spacing and 0.1 of a row. Grass tufts at the
            // strip edges lie 0.15 to 0.25 of a row off the row line.)
            const placed = off && Math.abs(off[0]) <= (opts.flatPlaceU ?? 0.35) && Math.abs(off[1]) <= (opts.flatPlaceV ?? 0.2);
            const right = off && Math.abs(off[0]) <= 0.2 && Math.abs(off[1]) <= 0.1;
            // (young trees replanted at their own spacing stand off the old
            // places but exactly on the row line: there on a clearly bare
            // strip, at least 60 % bare, within 0.08 of a row of the line)
            const onLine = off && Math.abs(off[1]) <= 0.08;
            const keep = opts.flatOnPlace !== false && m2 >= 0.15 && ((placed && bare >= (opts.flatBare ?? 0.5)) || (right && bare >= 0.25) || (onLine && bare >= 0.6));
            if (opts.debugYoung) opts.debugYoung("flat", off ? [off[2], off[3]] : null, off ? [off[0], off[1]] : null, m2, { hmax, bare, keep, pos: e.pos, dark: !!e.dark });   // testing only
            if (keep) {
              youngOnPlace++;
              // (in a grassy strip its outline keeps only the leaves the
              // image's pecan-canopy classifier recognises, joined to the
              // plant's middle: never the grass or weeds around it)
              if (bare < 0.5 && small && ownPixF.get(l)) {
                const pixL = ownPixF.get(l), inL = new Set(pixL.filter((u) => small[u]));
                if (inL.size * area >= 0.15) {
                  const cx = sx.get(l) / npx.get(l), cy = sy.get(l) / npx.get(l);
                  let s0 = -1, bd = Infinity;
                  for (const u of inL) { const d = (u % w - cx) ** 2 + (((u / w) | 0) - cy) ** 2; if (d < bd) { bd = d; s0 = u; } }
                  const keepSet = new Set([s0]), st = [s0];
                  while (st.length) {
                    const u = st.pop(), ux = u % w;
                    for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w, ux > 0 ? u - w - 1 : -1, ux < w - 1 ? u - w + 1 : -1, ux > 0 ? u + w - 1 : -1, ux < w - 1 ? u + w + 1 : -1]) {
                      if (v >= 0 && v < n && inL.has(v) && !keepSet.has(v)) { keepSet.add(v); st.push(v); }
                    }
                  }
                  if (keepSet.size * area >= 0.15) {
                    for (const u of pixL) if (!keepSet.has(u)) { labels[u] = 0; mask[u] = 0; }
                    e.size = keepSet.size;
                  }
                }
              }
              return;
            }
            e.drop = true; youngFlat++; return;
          }
          if (m2 < 1 && hmax > 3 && npx.get(l)) {
            const cx = Math.round(sx.get(l) / npx.get(l)), cy = Math.round(sy.get(l) / npx.get(l));
            let near = 0;
            for (let dy = -rD; dy <= rD; dy++) for (let dx = -rD; dx <= rD; dx++) {
              if (dx * dx + dy * dy > rD * rD) continue;
              const xx = cx + dx, yy = cy + dy;
              if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
              const v = chm[yy * w + xx];
              if (Number.isFinite(v) && v > near) near = v;
            }
            if (near > 4.5) { e.drop = true; youngSliver++; }
          }
        });
        if (youngFlat || youngSliver) for (let i = 0; i < n; i++) { const l = labels[i]; if (l > count && extra[l - count - 1] && extra[l - count - 1].drop) { labels[i] = 0; mask[i] = 0; } }
      } else if (!chm && opts.youngMustStand !== false && extra.some((e) => e.young && !e.drop)) {
        // Without an elevation model nothing tells a green dot under 1 m²
        // from a weed: it is not counted as a young tree.
        const npx = new Map();
        for (let i = 0; i < n; i++) {
          const l = labels[i];
          if (l > count && extra[l - count - 1] && extra[l - count - 1].young) npx.set(l, (npx.get(l) || 0) + 1);
        }
        extra.forEach((e, k) => {
          if (!e.young || e.drop) return;
          if ((npx.get(count + k + 1) || 0) * area < 1) { e.drop = true; youngTiny++; }
        });
        if (youngTiny) for (let i = 0; i < n; i++) { const l = labels[i]; if (l > count && extra[l - count - 1] && extra[l - count - 1].drop) { labels[i] = 0; mask[i] = 0; } }
      }

      // Last search, right at the planting place drawn on the map (the
      // grower: "some pecan planted in row, even if it is small, need to be
      // counted, no mistake" - Folkert South R6 P8, R7 P13: small saplings
      // on the bare strip, flat in the elevation model, that the searches
      // above missed). At every empty place of a planted row: the biggest
      // spot of leaves greener than the soil (0.15 to 4 m², within 1.2 m of
      // its middle, not a thin strand) standing ON the row line (its middle
      // within 1 m of the line and a quarter of the spacing, at most 2 m, of
      // the place), ending there (not a band of grass running on), clear of
      // every crown (1.5 m), with most of the ground 1 m around it bare soil,
      // and ALONE on its stretch of the row (no other spot half its size or
      // more within half a spacing along the line: a strip with weeds says
      // nothing). The same search halfway between the places is the check:
      // where it finds as many spots between the places as on them (weeds,
      // soil, clods), none of them is counted.
      if (opts.saplingOnDot !== false && latticeInfo && phaseAt) {
        const occ = new Set();
        for (let t = 0; t < count; t++) if (alive[t] && pos[t]) occ.add(siteOf(pos[t]));
        for (const e of extra) if (!e.drop && e.pos) occ.add(siteOf(e.pos));
        const rS = Math.min(2.0, 0.25 * inRow), cMax = opts.saplingAcross ?? 1.0, halfStep = 0.5 * inRow;
        const nb8 = opts.saplingConn4 ? [[1, 0], [-1, 0], [0, 1], [0, -1]] : [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
        const thrG = Math.max(0.08, 0.45 * leafGreen), minA = Math.max(0.15, 5 * area);
        const rCl = Math.max(1, Math.round((opts.saplingClear ?? 1.5) / pixel)), r05 = Math.max(1, Math.round(0.5 / pixel));
        const isPlant = (k) => free(k) && exgAt(k) >= thrG;
        const labelWithin = (x, y, r) => {
          for (let dy = -r; dy <= r; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -r; dx <= r; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= w || dx * dx + dy * dy > r * r) continue;
              if (labels[yy * w + xx]) return true;
            }
          }
          return false;
        };
        // (s along the row, c across it, from the point S)
        const frameAt = (p, q) => {
          const S = dotXY(p, q), Sa = dotXY(p + 0.5, q), Sb = dotXY(p - 0.5, q);
          const L = Math.hypot(Sa[0] - Sb[0], Sa[1] - Sb[1]) || 1;
          return { S, ax: (Sa[0] - Sb[0]) / L, ay: (Sa[1] - Sb[1]) / L };
        };
        const scOf = (F, i) => {
          const X = (i % w + 0.5) * pixel - F.S[0], Y = (h - ((i / w) | 0) - 0.5) * pixel - F.S[1];
          return [X * F.ax + Y * F.ay, -X * F.ay + Y * F.ax];
        };
        // plant spots (8-connected) in the strip within `along` m along the
        // row and `across` m across it; leak = the spot runs on past it
        const spotsAt = (F, along, across) => {
          const R = Math.ceil(Math.hypot(along, across) / pixel) + 1;
          const cc = Math.floor(F.S[0] / pixel), rr = Math.floor(h - F.S[1] / pixel);
          const inside = (i) => { const [s, c] = scOf(F, i); return Math.abs(s) <= along && Math.abs(c) <= across; };
          const seen = new Set(), out = [];
          for (let y = Math.max(0, rr - R); y <= Math.min(h - 1, rr + R); y++) for (let x = Math.max(0, cc - R); x <= Math.min(w - 1, cc + R); x++) {
            const i0 = y * w + x;
            if (seen.has(i0) || !isPlant(i0) || !inside(i0)) continue;
            seen.add(i0);
            const list = [], st = [i0];
            let leak = 0;
            while (st.length) {
              const u = st.pop(), ux = u % w, uy = (u / w) | 0;
              list.push(u);
              for (const [dx, dy] of nb8) {
                const vx = ux + dx, vy = uy + dy;
                if (vx < 0 || vy < 0 || vx >= w || vy >= h) continue;
                const v = vy * w + vx;
                if (seen.has(v) || !isPlant(v)) continue;
                if (!inside(v)) { leak++; continue; }
                seen.add(v);
                st.push(v);
              }
            }
            out.push({ list, leak });
          }
          return out;
        };
        const saplingAt = (p, q) => {
          const F = frameAt(p, q);
          const cc = Math.floor(F.S[0] / pixel), rr = Math.floor(h - F.S[1] / pixel);
          if (cc < 0 || rr < 0 || cc >= w || rr >= h || !valid[rr * w + cc]) return null;
          // (searched only where no crown stands within 1.5 m of the point)
          if (labelWithin(cc, rr, rCl)) return null;
          let pick = null, why = "nothing green";
          const seenWhy = opts.debugYoung ? [] : null;   // testing only
          for (const sp of spotsAt(F, rS + 1.0, cMax + 1.0)) {
            const list = sp.list, A = list.length * area;
            if (A < minA) continue;
            if (seenWhy) { let s0 = 0, c0 = 0; for (const u of list) { const [s, c] = scOf(F, u); s0 += s; c0 += c; } seenWhy.push([+A.toFixed(2), +(s0 / list.length).toFixed(2), +(c0 / list.length).toFixed(2), sp.leak]); }   // testing only
            if (sp.leak) { why = "runs on"; continue; }
            if (A > 4) { why = "too big"; continue; }
            const sc = list.map((u) => scOf(F, u));
            let sM = 0, cM = 0;
            for (const [s, c] of sc) { sM += s; cM += c; }
            sM /= list.length; cM /= list.length;
            if (Math.abs(sM) > rS || Math.abs(cM) > cMax) { why = "off the line"; continue; }
            let reach = 0;
            for (const [s, c] of sc) reach = Math.max(reach, Math.hypot(s - sM, c - cM));
            reach += 0.5 * pixel;
            if (reach > 1.2 || A < 0.3 * Math.PI * reach * reach) { why = "a strand"; continue; }
            let near = false;
            for (const u of list) if (labelWithin(u % w, (u / w) | 0, rCl)) { near = true; break; }
            if (near) { why = "beside a crown"; continue; }
            if (percentile(list.map(exgAt), 75) < 0.5 * leafGreen) { why = "pale"; continue; }
            const ring = ringGreens(list, 1.0);
            if (ring.length < 8 || ring.filter((v) => v < 0.06).length < 0.6 * ring.length) { why = "in grass"; continue; }
            const dC = Math.hypot(sM, cM);
            // (the biggest plant there)
            if (!pick || A > pick.A) pick = { list, A, dC, spot: [F.S[0] + sM * F.ax - cM * F.ay, F.S[1] + sM * F.ay + cM * F.ax] };
          }
          if (!pick) return { pick: null, why, S: F.S, seenWhy };
          // alone on its stretch of the row
          const own = new Set(pick.list);
          for (const sp of spotsAt(F, halfStep, cMax + 0.3)) {
            if (sp.list.some((u) => own.has(u))) continue;
            if (sp.list.length * area < Math.max(minA, 0.5 * pick.A)) continue;
            // (grass at the foot of a crown does not count)
            if (sp.list.some((u) => labelWithin(u % w, (u / w) | 0, r05))) continue;
            return { pick: null, why: "weeds along the strip", S: F.S, other: pick };
          }
          return { pick, why: "found", S: F.S };
        };
        const onDot = { searched: 0, found: 0, between_searched: 0, found_between: 0, counted: false, added: 0 };
        const picks = [];
        for (const [q, [lo, hi]] of searchRows) {
          if (!rowRange.has(q)) continue;   // (only the planted rows)
          for (let p = lo; p <= hi; p++) {
            if (occ.has(p + "," + q)) continue;
            const r = saplingAt(p, q);
            if (!r) continue;
            onDot.searched++;
            if (opts.debugYoung) opts.debugYoung("ondot", r.S, r.pick ? r.pick.spot : r.other ? r.other.spot : null, r.pick ? r.pick.A : r.other ? r.other.A : 0, r.why, p, q, r.seenWhy);   // testing only
            if (r.pick) { onDot.found++; picks.push({ p, q, pick: r.pick }); }
          }
          for (let p = lo; p < hi; p++) {
            const r = saplingAt(p + 0.5, q);
            if (!r) continue;
            onDot.between_searched++;
            if (opts.debugYoung) opts.debugYoung("btwdot", r.S, r.pick ? r.pick.spot : null, r.pick ? r.pick.A : 0, r.why, p + 0.5, q);   // testing only
            if (r.pick) onDot.found_between++;
          }
        }
        // (spots found between the places at no more than a quarter of the
        // rate on them, checked at 10 places between them or more)
        const onRate = onDot.searched ? onDot.found / onDot.searched : 0;
        onDot.counted = onDot.found > 0 && onDot.between_searched >= 10 && onDot.found_between <= (opts.saplingBetweenShare ?? 0.25) * onRate * onDot.between_searched;
        if (onDot.counted) for (const { p, q, pick } of picks) {
          const id = count + extra.length + 1;
          extra.push({ pos: [p, q], spot: pick.spot, size: pick.list.length, young: true, standing: true, onDot: true });
          for (const u of pick.list) { labels[u] = id; mask[u] = 1; }
          occ.add(p + "," + q);
          onDot.added++;
        }
        saplingsOnDots = onDot;
      }

      // Young pecans STANDING on their planting place (the grower: "young
      // pecan which is in row must be counted, no mistake"). A young tree of
      // a few years, 1 to 6 m² and 1.5 to 5 m tall in the height model,
      // right on its place, that every search above passed by: too big for a
      // sapling, too small for the crown step, or taken for a sliver of the
      // big neighbour (Barber R20 P98 and R4 P77, Bennett R9 P13, Harpe South
      // R30 P143). At every empty place of a planted row: the plant standing
      // in the height model (1 m or more, its top 1.5 m or more), green,
      // compact (not a band of weeds or a hedge running on), its middle on
      // the place (within a quarter of the spacing along the row and 0.12 of
      // a row across), clear of every crown (0.6 m). The same look halfway
      // between the places is the check: tall weeds stand between the places
      // as often as on them, young pecans only on them.
      if (chm && opts.standingYoung !== false && latticeInfo && phaseAt) {
        const occS = new Set();
        for (let t = 0; t < count; t++) if (alive[t] && pos[t]) occS.add(siteOf(pos[t]));
        for (const e of extra) if (!e.drop && e.pos) occS.add(siteOf(e.pos));
        const rowSpS = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
        const hLow = opts.standingLow ?? 1.0, hTop = opts.standingTop ?? 1.5;
        const sMax = (opts.standingAlong ?? 0.25) * inRow, cMaxS = (opts.standingAcross ?? 0.12) * rowSpS;
        const reachMax = opts.standingReach ?? 2.2, clearS = Math.max(1, Math.round((opts.standingClear ?? 0.6) / pixel));
        const thrS = Math.max(0.04, 0.3 * leafGreen);
        const nb8S = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
        // (also canopy the dark-gap step took off: beside tall trees a young
        // one, at a third of their height, reads as dark ground there - Barber
        // R20 P98)
        const freeS = opts.standingTrimmed === false ? free : (k) => valid[k] && !labels[k];
        const isStand = (k) => freeS(k) && Number.isFinite(chm[k]) && chm[k] >= hLow && (exgAt(k) >= thrS || !!(small && small[k]));
        const labelNear = (x, y, r) => {
          for (let dy = -r; dy <= r; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= h) continue;
            for (let dx = -r; dx <= r; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= w || dx * dx + dy * dy > r * r) continue;
              if (labels[yy * w + xx]) return true;
            }
          }
          return false;
        };
        const standingAt = (p, q) => {
          const S = dotXY(p, q), Sa = dotXY(p + 0.5, q), Sb = dotXY(p - 0.5, q);
          const Ls = Math.hypot(Sa[0] - Sb[0], Sa[1] - Sb[1]) || 1, ax = (Sa[0] - Sb[0]) / Ls, ay = (Sa[1] - Sb[1]) / Ls;
          const cc = Math.floor(S[0] / pixel), rr = Math.floor(h - S[1] / pixel);
          if (cc < 0 || rr < 0 || cc >= w || rr >= h || !valid[rr * w + cc]) return null;
          const scS = (i) => { const X = (i % w + 0.5) * pixel - S[0], Y = (h - ((i / w) | 0) - 0.5) * pixel - S[1]; return [X * ax + Y * ay, -X * ay + Y * ax]; };
          const R = Math.ceil(Math.hypot(sMax, cMaxS) / pixel) + 1;
          const seen = new Set();
          let pick = null, why = "nothing standing";
          if (opts.debugYoung) {   // testing only
            let nT = 0, nL = 0, nTr = 0, nG = 0;
            for (let y = Math.max(0, rr - R); y <= Math.min(h - 1, rr + R); y++) for (let x = Math.max(0, cc - R); x <= Math.min(w - 1, cc + R); x++) {
              const k = y * w + x;
              if (!(chm[k] >= hLow)) continue;
              nT++; if (labels[k]) nL++; else if (trimmedAway[k]) nTr++; else if (exgAt(k) >= thrS || (small && small[k])) nG++;
            }
            why = `nothing standing (tall ${nT}, labelled ${nL}, trimmed ${nTr}, free green ${nG})`;
          }
          for (let y = Math.max(0, rr - R); y <= Math.min(h - 1, rr + R); y++) for (let x = Math.max(0, cc - R); x <= Math.min(w - 1, cc + R); x++) {
            const i0 = y * w + x;
            if (seen.has(i0) || !isStand(i0)) continue;
            const [s0, c0] = scS(i0);
            if (Math.abs(s0) > sMax || Math.abs(c0) > cMaxS) continue;
            seen.add(i0);
            const list = [], st = [i0];
            let leak = false;
            while (st.length) {
              const u = st.pop(), ux = u % w, uy = (u / w) | 0;
              list.push(u);
              for (const [dx, dy] of nb8S) {
                const vx = ux + dx, vy = uy + dy;
                if (vx < 0 || vy < 0 || vx >= w || vy >= h) continue;
                const v = vy * w + vx;
                if (seen.has(v) || !isStand(v)) continue;
                const [s2, c2] = scS(v);
                if (Math.hypot(s2, c2) > reachMax + 1.0) { leak = true; continue; }
                seen.add(v);
                st.push(v);
              }
            }
            const A = list.length * area;
            if (A < 0.4) { why = "tiny"; continue; }
            if (leak) { why = "runs on"; continue; }
            if (A > 12) { why = "too big"; continue; }
            let sM = 0, cM = 0, top = 0;
            const scl = list.map(scS);
            for (const [s, c] of scl) { sM += s; cM += c; }
            sM /= list.length; cM /= list.length;
            for (const u of list) if (chm[u] > top) top = chm[u];
            if (Math.abs(sM) > sMax || Math.abs(cM) > cMaxS) { why = "off the place"; continue; }
            let reach = 0;
            for (const [s, c] of scl) reach = Math.max(reach, Math.hypot(s - sM, c - cM));
            reach += 0.5 * pixel;
            if (reach > reachMax || A < 0.25 * Math.PI * reach * reach) { why = "a strand"; continue; }
            if (top < hTop) { why = "low"; continue; }
            let near = false;
            for (const u of list) if (labelNear(u % w, (u / w) | 0, clearS)) { near = true; break; }
            if (near) { why = "beside a crown"; continue; }
            if (percentile(list.map(exgAt), 75) < 0.5 * leafGreen) { why = "pale"; continue; }
            if (!pick || A > pick.A) pick = { list, A, top, spot: [S[0] + sM * ax - cM * ay, S[1] + sM * ay + cM * ax] };
          }
          return { pick, why: pick ? "found" : why, S };
        };
        standingYoung = { searched: 0, found: 0, between_searched: 0, found_between: 0, counted: false, added: 0 };
        const picksS = [];
        for (const [q, [lo, hi]] of searchRows) {
          if (!rowRange.has(q)) continue;   // (only the planted rows)
          for (let p = lo; p <= hi; p++) {
            if (occS.has(p + "," + q)) continue;
            const r = standingAt(p, q);
            if (!r) continue;
            standingYoung.searched++;
            if (opts.debugYoung) opts.debugYoung("stand", r.S, r.pick ? r.pick.spot : null, r.pick ? r.pick.A : 0, r.why, p, q);   // testing only
            if (r.pick) { standingYoung.found++; picksS.push({ p, q, pick: r.pick }); }
          }
          for (let p = lo; p < hi; p++) {
            const r = standingAt(p + 0.5, q);
            if (!r) continue;
            standingYoung.between_searched++;
            if (opts.debugYoung) opts.debugYoung("standbtw", r.S, r.pick ? r.pick.spot : null, r.pick ? r.pick.A : 0, r.why, p + 0.5, q);   // testing only
            if (r.pick) standingYoung.found_between++;
          }
        }
        const onRateS = standingYoung.searched ? standingYoung.found / standingYoung.searched : 0;
        standingYoung.counted = standingYoung.found > 0 && standingYoung.between_searched >= 10 && standingYoung.found_between <= (opts.standingBetweenShare ?? 0.25) * onRateS * standingYoung.between_searched;
        if (standingYoung.counted) for (const { p, q, pick } of picksS) {
          const id = count + extra.length + 1;
          extra.push({ pos: [p, q], spot: pick.spot, size: pick.list.length, young: true, standing: true, stoodUp: true });
          for (const u of pick.list) { labels[u] = id; mask[u] = 1; trimmedAway[u] = 0; }
          occS.add(p + "," + q);
          standingYoung.added++;
        }
      }
    }

    // Hidden pecans (the grower: "a pecan overlaps and hides another pecan:
    // cut the overlap and estimate the canopy of the hidden pecan, by the
    // spacing - one pecan goes from here to here"). A crown that reaches over
    // the EMPTY planting place next to it in its row, where its outline
    // narrows (a neck) and widens again around that place, holds a second
    // tree there (a young tree grown into the big crown). That part is cut
    // off straight across the row at the neck and becomes the crown of the
    // place. Only a part standing on the place (its middle within 0.4 of a
    // step along the row and a quarter of a row across) and made of pecan
    // leaves (the image's own pecan-canopy classifier) counts: grass or a
    // weed joined to a crown is never taken for a tree.
    let hiddenSplit = null;
    if (latticeInfo && phaseAt && opts.hiddenSplit !== false) {
      hiddenSplit = { crowns_checked: 0, hidden_trees_cut_out: 0, of_them_young: 0, canopy_m2: 0 };
      const rowSp = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
      const placeXYh = (p, q) => {
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        return xy;
      };
      const occH = new Set();
      for (let t = 0; t < count; t++) if (pos[t] && alive[t]) occH.add(siteOf(pos[t]));
      for (const e of extra) if (!e.drop && e.pos) occH.add(siteOf(e.pos));
      const cntH = new Int32Array(count + 2);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= count) cntH[l + 1]++; }
      for (let l = 1; l <= count + 1; l++) cntH[l] += cntH[l - 1];
      const atH = new Int32Array(cntH[count + 1]), fillH = cntH.slice();
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= count) atH[fillH[l]++] = i; }
      const areasH = [];
      for (let t = 0; t < count; t++) if (pos[t] && alive[t]) areasH.push((cntH[t + 2] - cntH[t + 1]) * area);
      const medA = areasH.length ? percentile(areasH, 50) : 10;
      const bs = Math.max(pixel, 0.2);
      const sc = (i, S, ah, bh) => {
        const X = (i % w + 0.5) * pixel - S[0], Y = (h - ((i / w) | 0) - 0.5) * pixel - S[1];
        return [X * ah[0] + Y * ah[1], X * bh[0] + Y * bh[1]];
      };
      for (let t = 0; t < count; t++) {
        if (!pos[t] || !alive[t]) continue;
        const L = t + 1, s0 = cntH[L], s1 = cntH[L + 1];
        if ((s1 - s0) * area < 4) continue;
        const [p, q] = pos[t];
        const Sp = placeXYh(p, q);
        for (const dir of [-1, 1]) {
          const key = (p + dir) + "," + q;
          if (occH.has(key) || vacated.has(key)) continue;
          const Sn = placeXYh(p + dir, q);
          const d = Math.hypot(Sn[0] - Sp[0], Sn[1] - Sp[1]);
          if (!(d > 0.6 * inRow && d < 1.4 * inRow)) continue;
          const ah = [(Sn[0] - Sp[0]) / d, (Sn[1] - Sp[1]) / d], bh = [-ah[1], ah[0]];
          // the width of the crown across the row, step by step along it
          const nb = Math.ceil((1.6 * d) / bs) + 1;
          const wid = new Float64Array(nb);
          let beyond = 0;
          for (let k = s0; k < s1; k++) {
            const i = atH[k];
            if (labels[i] !== L) continue;
            const [s, c] = sc(i, Sp, ah, bh);
            if (s < 0 || s >= 1.6 * d || Math.abs(c) > 0.5 * rowSp) continue;
            wid[Math.floor(s / bs)] += area / bs;
            if (s > 0.5 * d) beyond++;
          }
          if (beyond * area < 0.4) continue;
          hiddenSplit.crowns_checked++;
          const sm = (k) => (wid[Math.max(0, k - 1)] + wid[k] + wid[Math.min(nb - 1, k + 1)]) / 3;
          // the neck: the narrowest place between 0.35 and 0.9 of the way
          let kn = -1, wn = Infinity;
          for (let k = Math.ceil((0.35 * d) / bs); k <= Math.floor((0.9 * d) / bs); k++) if (sm(k) < wn) { wn = sm(k); kn = k; }
          if (kn < 0) continue;
          let wBefore = 0, wAfter = 0;
          for (let k = 0; k < kn; k++) wBefore = Math.max(wBefore, sm(k));
          for (let k = kn + 1; k < nb; k++) wAfter = Math.max(wAfter, sm(k));
          const why = opts.debugHidden ? (r, extraInfo) => opts.debugHidden({ x: Sn[0], y: Sn[1], t, why: r, wn, wBefore, wAfter, ...(extraInfo || {}) }) : () => {};   // testing only
          // (a neck: the outline narrows and widens again around the place;
          // or a tail: it narrows to under 40 % of the big crown's width and
          // runs on as a body of its own to the place - checked below)
          const widens = wAfter >= Math.max((opts.hiddenNeck ?? 1.5) * wn, wn + 0.5) && wBefore >= 1.5 * wn;
          const tail = wn <= 0.4 * wBefore && wAfter >= 0.8 * wn;
          if (!widens && !tail) { why("no neck"); continue; }
          const sCut = (kn + 0.5) * bs;
          if (sc(Math.max(0, Math.min(n - 1, (h - 1 - Math.floor(pts[t][1] / pixel)) * w + Math.floor(pts[t][0] / pixel))), Sp, ah, bh)[0] >= sCut) { why("own top beyond the neck"); continue; }
          // the part beyond the neck that is joined to the place
          const candH = new Set();
          let start = -1, bd = Infinity;
          for (let k = s0; k < s1; k++) {
            const i = atH[k];
            if (labels[i] !== L) continue;
            const [s, c] = sc(i, Sp, ah, bh);
            if (s <= sCut || Math.abs(c) > 0.75 * rowSp) continue;
            candH.add(i);
            const dd = (s - d) ** 2 + c * c;
            if (dd < bd) { bd = dd; start = i; }
          }
          if (start < 0 || Math.sqrt(bd) > 0.45 * d) { why("nothing at the place"); continue; }
          const part = new Set([start]), stH = [start];
          while (stH.length) {
            const u = stH.pop(), ux = u % w;
            for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) if (v >= 0 && v < n && candH.has(v) && !part.has(v)) { part.add(v); stH.push(v); }
          }
          let sS = 0, cS = 0, sMax = 0, leaf = 0;
          for (const u of part) { const [s, c] = sc(u, Sp, ah, bh); sS += s; cS += c; if (s > sMax) sMax = s; if (small && small[u]) leaf++; }
          const A = part.size * area, sC = sS / part.size, cC = cS / part.size;
          const info = { A, sC: sC / d, cC: cC / rowSp, leaf: leaf / part.size, len: sMax - sCut, widens, tail };
          if (A < 0.4 || A > 0.6 * (s1 - s0) * area) { why("size", info); continue; }
          // (a tail: a body at least 1 m long past the neck, and not a thin
          // strand; the rounded end of a big crown is shorter)
          if (!widens && (sMax - sCut < Math.max(1.0, 0.8 * wn) || A / Math.max(1e-6, sMax - sCut) < 0.6 * wn)) { why("short tail", info); continue; }
          if (Math.abs(sC - d) > 0.4 * d || Math.abs(cC) > 0.25 * rowSp || sMax > 1.6 * d) { why("not on the place", info); continue; }
          if (small && leaf < 0.5 * part.size) { why("not pecan leaves", info); continue; }
          const id = count + extra.length + 1;
          for (const u of part) labels[u] = id;
          const yg = A < 0.5 * medA;
          extra.push(yg ? { pos: [p + dir, q], spot: Sn, size: part.size, young: true, standing: true, hidden: true } : { pos: [p + dir, q], spot: Sn, size: part.size, hidden: true });
          occH.add(key);
          hiddenSplit.hidden_trees_cut_out++;
          if (yg) hiddenSplit.of_them_young++;
          hiddenSplit.canopy_m2 += A;
          why("cut", info);
        }
      }
      // (2) By the spacing (the grower: "on a row it should be red, blue,
      // red, blue; where the red diagonal passes through blue canopy there is
      // a hidden red pecan: cut the blue, insert the red one, estimate its
      // canopy and show it"). An EMPTY planting place whose ground is covered
      // by the canopy of the trees beside it in the row holds a hidden tree:
      // the neighbours' canopy inside the place's own share of the row - from
      // halfway to the place before to halfway to the place after, and half a
      // row to each side - is cut off straight at those halfway lines and
      // becomes the crown of the place, in the colour of its own diagonal. A
      // neighbour whose own treetop stands in that share keeps its crown (it
      // is the tree there, a little off its place).
      // The user (2026-12-11): "each dot means a pecan canopy, make a canopy
      // for each dot". So EVERY planting place whose ground is under canopy
      // gets its own crown - also a place a leaning crown was moved off
      // (`vacated`), and also out of a crown made here or by the spacing
      // before (an inferred or hidden crown): passes until nothing more is
      // cut, so two empty places side by side under one big crown both get
      // their tree.
      if (opts.spacingCut !== false) {
        hiddenSplit.cut_by_the_spacing = 0;
        hiddenSplit.cut_where_a_leaning_crown_moved_off = 0;
        hiddenSplit.cut_from_a_crown_found_by_the_spacing = 0;
        const baseN = new Map(), lostS = new Map();
        const posOfL = (L) => (L <= count ? pos[L - 1] : extra[L - count - 1].pos);
        const topOfL = (L) => (L <= count ? pts[L - 1] : extra[L - count - 1].spot);
        for (let pass = 0; pass < 4; pass++) {
        const nL = count + extra.length;
        const cntS = new Int32Array(nL + 2);
        for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= nL) cntS[l + 1]++; }
        for (let l = 1; l <= nL + 1; l++) cntS[l] += cntS[l - 1];
        const atS = new Int32Array(cntS[nL + 1]), fillS = cntS.slice();
        for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= nL) atS[fillS[l]++] = i; }
        for (let L = 1; L <= nL; L++) if (!baseN.has(L)) baseN.set(L, cntS[L + 1] - cntS[L]);
        const siteH = new Map();   // planting place -> the label of its crown
        for (let t = 0; t < count; t++) if (pos[t] && alive[t]) siteH.set(siteOf(pos[t]), t + 1);
        extra.forEach((e, k) => { if (!e.drop && e.pos) siteH.set(siteOf(e.pos), count + k + 1); });
        const candS = new Map();
        for (const L of siteH.values()) {
          const [p, q] = posOfL(L);
          for (const dir of [-1, 1]) {
            const key = (p + dir) + "," + q;
            if (!occH.has(key) && !siteH.has(key)) candS.set(key, [p + dir, q]);
            else if (opts.debugSpacing && !siteH.has(key)) { const S0 = placeXYh(p + dir, q); opts.debugSpacing({ P: p + dir, q, x: S0[0], y: S0[1], why: "taken but no crown", pass }); }   // testing only
          }
        }
        let cutNow = 0;
        const movesS = [];
        // (also every other empty dot of a row that lies under canopy: of a
        // crown of the same row standing further away - a piece of it, or a
        // crown over three dots - whose canopy there is cut off for the dot;
        // or of a crown on no planting place, which is then the tree of the
        // dot)
        const farDonor = new Map(), diagHits = new Map();
        const diagLenD = Math.hypot(diagM * a[0] + diagS * b[0], diagM * a[1] + diagS * b[1]);
        if (opts.dotSeeds !== false) {
          const spanS = new Map();
          for (const L of siteH.values()) { const [p, q] = posOfL(L), r0 = spanS.get(q); spanS.set(q, r0 ? [Math.min(r0[0], p), Math.max(r0[1], p)] : [p, p]); }
          const rcD = Math.max(1.5 * pixel, 0.12 * inRow), rpD = Math.ceil(rcD / pixel);
          const ahD = [a[0] / inRow, a[1] / inRow];
          for (const [q, [lo, hi]] of spanS) for (let p = lo + 1; p < hi; p++) {
            const key = p + "," + q;
            if (occH.has(key) || siteH.has(key)) continue;
            const S = placeXYh(p, q), c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
            const cntD = new Map();
            let tot = 0;
            for (let dy = -rpD; dy <= rpD; dy++) for (let dx = -rpD; dx <= rpD; dx++) {
              if ((dx * dx + dy * dy) * pixel * pixel > rcD * rcD) continue;
              const yy = r0 + dy, xx = c0 + dx;
              if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
              tot++;
              const l = labels[yy * w + xx];
              if (l > 0) cntD.set(l, (cntD.get(l) || 0) + 1);
            }
            let bestL = 0, bestK = 0;
            for (const [l, k] of cntD) if (k > bestK) { bestK = k; bestL = l; }
            if (!bestL || bestK < 0.5 * tot) {
              // (the dot is bare, but its own diagonal runs through canopy of
              // its row for over 2 m within the row's band - the grower:
              // "where the red diagonal passes through blue canopy there is a
              // hidden red pecan" - then that canopy is the pecan of the dot)
              // (off by default: at a bare dot this made fake trees out of the
              // edges of the neighbours' crowns)
              if (opts.diagonalSeeds !== true) continue;
              // (canopy on the line or within half a metre of it - a line may
              // be nudged that far)
              const nSmp = Math.max(8, Math.ceil(diagLenD / (0.5 * pixel)));
              const dv = [diagM * a[0] + diagS * b[0], diagM * a[1] + diagS * b[1]];
              const nv = [-dv[1] / diagLenD, dv[0] / diagLenD];
              const hitsL = new Map(), hitPx = [];
              let onLine = 0;
              for (let k = 0; k <= nSmp; k++) {
                const tt = -0.45 + (0.9 * k) / nSmp;
                const xy = latXY(p + diagM * tt, q + diagS * tt);
                let hit = false;
                for (const o of [0, -0.25, 0.25, -0.5, 0.5]) {
                  const xx = Math.floor((xy[0] + o * nv[0]) / pixel), yy = h - 1 - Math.floor((xy[1] + o * nv[1]) / pixel);
                  if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                  const ii = yy * w + xx, l = labels[ii];
                  if (!l || l > count + extra.length) continue;
                  const pl = posOfL(l);
                  if (!pl || pl[1] !== q || siteH.get(siteOf(pl)) !== l) continue;
                  hitsL.set(l, (hitsL.get(l) || 0) + 1);
                  hitPx.push(ii);
                  hit = true;
                }
                if (hit) onLine++;
              }
              const lenOn = (onLine / (nSmp + 1)) * 0.9 * diagLenD;
              if (lenOn < Math.max(2.0, 0.2 * rowSp)) continue;
              if (!candS.has(key)) candS.set(key, [p, q]);
              farDonor.set(key, [...hitsL.keys()]);
              diagHits.set(key, hitPx);
              continue;
            }
            if (bestL > count + extra.length) continue;
            const pL = posOfL(bestL);
            if (pL && pL[1] === q && siteH.get(siteOf(pL)) === bestL) { if (!candS.has(key)) candS.set(key, [p, q]); farDonor.set(key, [bestL]); continue; }
            if (pL || bestL > count || !alive[bestL - 1] || !eligible[bestL - 1]) continue;
            const tp = pts[bestL - 1], X = tp[0] - S[0], Y = tp[1] - S[1];
            if (Math.abs(X * ahD[0] + Y * ahD[1]) <= inRow && Math.abs(-X * ahD[1] + Y * ahD[0]) <= 0.3 * rowSp) {
              movesS.push({ L: bestL, P: p, q, key, offGrid: true });
              if (opts.debugSpacing) opts.debugSpacing({ P: p, q, x: S[0], y: S[1], why: "a crown on no place is its tree", L: bestL });   // testing only
            }
          }
        }
        for (const [key, [P, q]] of candS) {
          if (occH.has(key)) continue;
          const Sn = placeXYh(P, q), Sm = placeXYh(P - 1, q), Sq = placeXYh(P + 1, q);
          const dm = Math.hypot(Sn[0] - Sm[0], Sn[1] - Sm[1]), dq = Math.hypot(Sq[0] - Sn[0], Sq[1] - Sn[1]);
          const whyS = opts.debugSpacing ? (r, x) => opts.debugSpacing({ P, q, x: Sn[0], y: Sn[1], why: r, ...(x || {}) }) : () => {};   // testing only
          if (!(dm > 0.6 * inRow && dm < 1.4 * inRow && dq > 0.6 * inRow && dq < 1.4 * inRow)) { whyS("spacing", { dm, dq }); continue; }
          const ah = [(Sq[0] - Sm[0]) / (dm + dq), (Sq[1] - Sm[1]) / (dm + dq)], bh = [-ah[1], ah[0]];
          // (share of the ground within a small circle around a place that is
          // under the canopy of the given crowns)
          const rc = Math.max(1.5 * pixel, 0.12 * Math.min(dm, dq)), rp = Math.ceil(rc / pixel);
          const coverAt = (S, Ls, excl) => {
            const c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
            let tot = 0, cov = 0;
            for (let dy = -rp; dy <= rp; dy++) for (let dx = -rp; dx <= rp; dx++) {
              if ((dx * dx + dy * dy) * pixel * pixel > rc * rc) continue;
              const yy = r0 + dy, xx = c0 + dx;
              if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
              tot++;
              const ii = yy * w + xx;
              if (Ls.has(labels[ii]) && !(excl && excl.has(ii))) cov++;
            }
            return tot ? cov / tot : 0;
          };
          const donorL = new Set();
          let moveHere = 0;
          const donorCand = [];
          for (const PP of [P - 1, P + 1]) { const L = siteH.get(PP + "," + q); if (L !== undefined) donorCand.push(L); }
          for (const L of farDonor.get(key) || []) if (!donorCand.includes(L)) donorCand.push(L);
          for (const L of donorCand) {
            const PP = posOfL(L)[0];
            // (its own top in this place's share: it is the tree of this
            // place, a little off - unless its canopy also covers its own
            // place: then it is TWO trees grown into one crown, and it is cut
            // between the two places like the others)
            const tp = topOfL(L), X = tp[0] - Sn[0], Y = tp[1] - Sn[1];
            const sT = X * ah[0] + Y * ah[1], cT = X * bh[0] + Y * bh[1];
            if (sT > -0.5 * dm && sT < 0.5 * dq && Math.abs(cT) <= 0.5 * rowSp && coverAt(placeXYh(PP, q), new Set([L])) < 0.5) {
              // (its top and its canopy are on this dot, not on its own: it is
              // the tree of this dot - it moves here, and its old dot gets
              // its canopy cut from the trees beside it in the next pass)
              if (opts.dotSeeds !== false && L <= count && coverAt(Sn, new Set([L])) >= 0.5) moveHere = L;
              continue;
            }
            donorL.add(L);
          }
          if (moveHere) { movesS.push({ L: moveHere, P, q, key }); whyS("its tree moves here", { L: moveHere }); continue; }
          if (!donorL.size) { whyS("no neighbour"); continue; }
          // the ground of the place itself under the neighbours' canopy
          const covP = coverAt(Sn, donorL);
          if (covP < 0.5 && !diagHits.has(key)) { whyS("not covered", { cov: covP }); continue; }
          // the neighbours' canopy in the place's share of the row, cut at
          // the halfway lines - along the low valley between the crowns
          // within a fifth of a step of each halfway line, as real crown
          // edges run, smoothed across the row: not a ruler-straight line
          const mgS = 0.2 * Math.min(dm, dq), bsz = Math.max(pixel, 0.2);
          const band = new Map();
          for (const L of donorL) for (let k = cntS[L]; k < cntS[L + 1]; k++) {
            const i = atS[k];
            if (labels[i] !== L) continue;
            const sc2 = sc(i, Sn, ah, bh);
            if (sc2[0] <= -0.5 * dm - mgS || sc2[0] >= 0.5 * dq + mgS || Math.abs(sc2[1]) > 0.5 * rowSp) continue;
            band.set(i, sc2);
          }
          const cutLine = (s0) => {
            const acc = new Map();
            let lo = Infinity, hi = -Infinity;
            for (const [i, [s, c]] of band) {
              if (Math.abs(s - s0) > mgS) continue;
              const cb = Math.round(c / bsz), sb = Math.round((s - s0) / bsz);
              let m = acc.get(cb);
              if (!m) acc.set(cb, (m = new Map()));
              const e = m.get(sb);
              if (e) { e[0] += score[i]; e[1]++; } else m.set(sb, [score[i], 1]);
              if (score[i] < lo) lo = score[i];
              if (score[i] > hi) hi = score[i];
            }
            const tie = 0.01 * Math.max(1e-6, hi - lo), raw = new Map();
            for (const [cb, m] of acc) {
              let bsb = 0, bv = Infinity;
              for (const [sb, [sum, k]] of m) { const v = sum / k + tie * Math.abs(sb); if (v < bv) { bv = v; bsb = sb; } }
              raw.set(cb, s0 + bsb * bsz);
            }
            const sm2 = new Map();
            for (const cb of raw.keys()) {
              const win = [];
              for (let d2 = -3; d2 <= 3; d2++) if (raw.has(cb + d2)) win.push(raw.get(cb + d2));
              win.sort((x, y) => x - y);
              sm2.set(cb, win[win.length >> 1]);
            }
            return (c) => { const v = sm2.get(Math.round(c / bsz)); return v === undefined ? s0 : v; };
          };
          const cellS = new Set();
          let start = -1, bd = Infinity;
          if (diagHits.has(key)) {
            // (a bare dot found by its diagonal: the neighbours' canopy on its
            // own diagonal strip in its row - between the midlines to the
            // diagonals beside it; the borders follow the valleys later)
            const IrD = inv2(a, b), phN = phaseAt(Sn[0], Sn[1]);
            for (const L of donorL) for (let k = cntS[L]; k < cntS[L + 1]; k++) {
              const i = atS[k];
              if (labels[i] !== L) continue;
              const xm = (i % w + 0.5) * pixel, ym = (h - ((i / w) | 0) - 0.5) * pixel;
              const fu = IrD[0][0] * xm + IrD[0][1] * ym - phN[0], fv = IrD[1][0] * xm + IrD[1][1] * ym - phN[1];
              if (Math.abs(fv - q) > 0.5 || Math.abs(fu - diagM * diagS * (fv - q) - P) >= 0.5) continue;
              cellS.add(i);
            }
          } else {
            const lowCut = opts.valleyCut === false ? () => -0.5 * dm : cutLine(-0.5 * dm);
            const highCut = opts.valleyCut === false ? () => 0.5 * dq : cutLine(0.5 * dq);
            for (const [i, [s, c]] of band) {
              if (s <= lowCut(c) || s >= highCut(c)) continue;
              cellS.add(i);
              const dd = s * s + c * c;
              if (dd < bd) { bd = dd; start = i; }
            }
          }
          // (a bare dot whose diagonal runs through canopy: the pieces of
          // canopy in its share that its diagonal crosses)
          const seedsS = diagHits.has(key) ? diagHits.get(key).filter((i) => cellS.has(i)) : (start >= 0 ? [start] : []);
          if (!seedsS.length) { whyS("nothing"); continue; }
          const part = new Set(seedsS), stS = seedsS.slice();
          while (stS.length) {
            const u = stS.pop(), ux = u % w;
            for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) if (v >= 0 && v < n && cellS.has(v) && !part.has(v)) { part.add(v); stS.push(v); }
          }
          const A = part.size * area;
          if (A < 1.0) { whyS("small", { A }); continue; }
          let leaf = 0;
          const fromL = new Map();
          for (const u of part) { if (small && small[u]) leaf++; fromL.set(labels[u], (fromL.get(labels[u]) || 0) + 1); }
          if (small && leaf < 0.5 * part.size) { whyS("leaves", { A, leaf: leaf / part.size }); continue; }
          // (a neighbour keeps at least 40 % of its crown)
          // (a neighbour keeps at least a quarter of its crown - one crown
          // over three dots gives a third to each - and keeps the canopy over
          // its own dot)
          if ([...fromL].some(([L, k]) => (lostS.get(L) || 0) + k > (opts.dotSeeds === false ? 0.6 : 0.75) * baseN.get(L))) { whyS("neighbour too small", { A, from: [...fromL].map(([L, k]) => [L, k, lostS.get(L) || 0, baseN.get(L)]) }); continue; }
          if (opts.dotSeeds !== false && [...fromL.keys()].some((L) => {
            const pL = posOfL(L);
            if (!pL) return false;
            const SL = placeXYh(pL[0], pL[1]), LS = new Set([L]);
            return coverAt(SL, LS) >= 0.5 && coverAt(SL, LS, part) < 0.5;
          })) { whyS("would take the neighbour's own dot", { A }); continue; }
          for (const [L, k] of fromL) {
            lostS.set(L, (lostS.get(L) || 0) + k);
            if (L > count) extra[L - count - 1].size = Math.max(1, extra[L - count - 1].size - k);
          }
          if (vacated.has(key)) hiddenSplit.cut_where_a_leaning_crown_moved_off++;
          if (diagHits.has(key)) hiddenSplit.bare_dot_whose_diagonal_runs_through_canopy = (hiddenSplit.bare_dot_whose_diagonal_runs_through_canopy || 0) + 1;
          if ([...fromL.keys()].some((L) => L > count)) hiddenSplit.cut_from_a_crown_found_by_the_spacing++;
          const id = count + extra.length + 1;
          for (const u of part) labels[u] = id;
          // (a bit of a neighbour left cut off from the rest of it by the cut
          // goes with the new crown it touches: no crown in two pieces)
          for (const L of fromL.keys()) {
            const rest = [];
            for (const i of band.keys()) if (labels[i] === L) rest.push(i);
            if (!rest.length) continue;
            const restS = new Set(rest), seen = new Set(), st2 = [];
            const nb4 = (i) => { const x = i % w; return [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]; };
            for (const i of rest) if (nb4(i).some((j) => j >= 0 && j < n && labels[j] === L && !band.has(j))) { seen.add(i); st2.push(i); }
            while (st2.length) { const u = st2.pop(); for (const v of nb4(u)) if (v >= 0 && v < n && restS.has(v) && !seen.has(v)) { seen.add(v); st2.push(v); } }
            for (const i0 of rest) {
              if (seen.has(i0)) continue;
              const comp = [i0], st3 = [i0];
              seen.add(i0);
              let touches = false;
              while (st3.length) {
                const u = st3.pop();
                for (const v of nb4(u)) {
                  if (v < 0 || v >= n) continue;
                  if (labels[v] === id) touches = true;
                  if (restS.has(v) && !seen.has(v)) { seen.add(v); comp.push(v); st3.push(v); }
                }
              }
              if (touches) for (const u of comp) { labels[u] = id; part.add(u); }
            }
          }
          // (a neighbour whose top went with the cut gets its top back on the
          // highest canopy it keeps)
          for (const L of fromL.keys()) {
            if (L > count) continue;   // (a crown found by the spacing keeps its place as its mark)
            const t = L - 1, ti = (h - 1 - Math.floor(pts[t][1] / pixel)) * w + Math.floor(pts[t][0] / pixel);
            if (ti >= 0 && ti < n && labels[ti] === L) continue;
            let bi = -1;
            for (let k = cntS[L]; k < cntS[L + 1]; k++) { const i = atS[k]; if (labels[i] === L && (bi < 0 || score[i] > score[bi])) bi = i; }
            if (bi >= 0) { const xy = [(bi % w + 0.5) * pixel, (h - ((bi / w) | 0) - 0.5) * pixel]; pts[t] = xy; knots[t] = xy; }
          }
          // (young: small, and - with the elevation model - clearly lower
          // than the trees it was cut from; a hidden tree as tall as its
          // neighbours is a grown tree)
          let yg = A < 0.5 * medA;
          if (yg && chm) {
            const hp = [];
            for (const u of part) { const v = chm[u]; if (Number.isFinite(v)) hp.push(v); }
            let donorTop = 0;
            for (const L of fromL.keys()) for (let k = cntS[L]; k < cntS[L + 1]; k++) { const v = chm[atS[k]]; if (labels[atS[k]] === L && Number.isFinite(v) && v > donorTop) donorTop = v; }
            if (hp.length && donorTop > 0 && percentile(hp, 95) >= 0.7 * donorTop) yg = false;
          }
          extra.push(yg ? { pos: [P, q], spot: Sn, size: part.size, young: true, standing: true, hidden: true } : { pos: [P, q], spot: Sn, size: part.size, hidden: true });
          occH.add(key);
          cutNow++;
          hiddenSplit.hidden_trees_cut_out++;
          hiddenSplit.cut_by_the_spacing++;
          whyS("cut", { A, pass });
          if (yg) hiddenSplit.of_them_young++;
          hiddenSplit.canopy_m2 += A;
        }
        for (const m of movesS) {
          const t = m.L - 1;
          if (occH.has(m.key) || (!pos[t]) !== !!m.offGrid) continue;
          if (pos[t]) occH.delete(siteOf(pos[t]));
          pos[t] = [m.P, m.q];
          occH.add(m.key);
          if (m.offGrid) hiddenSplit.crowns_on_no_place_given_the_dot_they_cover = (hiddenSplit.crowns_on_no_place_given_the_dot_they_cover || 0) + 1;
          else hiddenSplit.crowns_moved_onto_the_dot_of_their_top = (hiddenSplit.crowns_moved_onto_the_dot_of_their_top || 0) + 1;
          cutNow++;
        }
        if (!cutNow) break;
        }
      }
    }
    if (opts.debugSites) {   // testing only: who holds the given places now
      const keys = new Set(opts.debugSites.keys || []), cnt = new Map();
      for (let i = 0; i < n; i++) if (labels[i]) cnt.set(labels[i], (cnt.get(labels[i]) || 0) + 1);
      const nearPt = (p) => (opts.debugSites.near || []).some(([x, y]) => Math.hypot(p[0] - x, p[1] - y) < 8);
      for (let t = 0; t < count; t++) if ((pos[t] && keys.has(siteOf(pos[t]))) || (alive[t] && nearPt(pts[t]))) opts.debugSites.rec({ stage: "after hidden/spacing", L: t + 1, pos: pos[t], alive: alive[t], px: cnt.get(t + 1) || 0, top: pts[t] });
      extra.forEach((e, k) => { if (e.pos && keys.has(siteOf(e.pos))) opts.debugSites.rec({ stage: "after hidden/spacing", L: count + k + 1, pos: e.pos, extra: { young: !!e.young, hidden: !!e.hidden, drop: !!e.drop }, px: cnt.get(count + k + 1) || 0, top: e.spot }); });
    }
    const total = count + extra.length;
    extra.forEach((e, k) => {
      pts.push(e.spot); knots.push(e.spot); scores.push(0); pos.push(e.pos); eligible.push(true);
      pieces[count + k] = 1;
    });
    const aliveAll = new Uint8Array(total);
    for (let t = 0; t < count; t++) aliveAll[t] = alive[t];
    for (let t = count; t < total; t++) aliveAll[t] = extra[t - count].drop ? 0 : 1;
    const inferred = new Uint8Array(total), young = new Uint8Array(total);
    for (let t = count; t < total; t++) { if (extra[t - count].young) young[t] = 1; else inferred[t] = 1; }

    // Crowns from the planting grid (dense rows, touching crowns): every
    // planting place with a tree gets ONE seed, at its tree top (the highest
    // canopy within a quarter step of the place), and the canopy of these
    // trees is shared out from the seeds along the height valleys between
    // them (watershed); no crown reaches further than 1.5 steps along its row
    // or 0.75 of a row across from its own place. So two touching trees are
    // never one crown (one colour), and a place without a tree gets no seed:
    // its canopy stays with the trees around it (a big tree is never cut into
    // two colours). Young trees and crowns off the grid keep their outlines.
    let regrown = 0;
    // (tested 2026-12-04: lower trees beside big ones lost their crowns, so
    // it is OFF unless opts.placeCrowns is true)
    if (opts.alternateRows !== true && latticeInfo && phaseAt && opts.placeCrowns === true) {
      const placeXY = (p, q) => {
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        return xy;
      };
      const big = new Uint8Array(total);
      for (let t = 0; t < total; t++) big[t] = aliveAll[t] && !young[t] && pos[t] ? 1 : 0;
      const seeds = new Int32Array(n), seeded = new Uint8Array(total);
      const rS = Math.max(1, Math.round((0.25 * inRow) / pixel));
      for (let t = 0; t < total; t++) {
        if (!big[t]) continue;
        const [x, y] = placeXY(pos[t][0], pos[t][1]);
        const c0 = Math.floor(x / pixel), r0 = h - 1 - Math.floor(y / pixel);
        let best = -1;
        for (let dy = -rS; dy <= rS; dy++) for (let dx = -rS; dx <= rS; dx++) {
          if (dx * dx + dy * dy > rS * rS) continue;
          const yy = r0 + dy, xx = c0 + dx;
          if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
          const i = yy * w + xx, l = labels[i];
          if (!l || !big[l - 1] || seeds[i]) continue;
          if (best < 0 || score[i] > score[best]) best = i;
        }
        // (no canopy at its place: the crown keeps its own outline)
        if (best < 0) continue;
        seeds[best] = t + 1;
        seeded[t] = 1;
      }
      const region = new Uint8Array(n);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l && seeded[l - 1]) region[i] = 1; }
      const grown = watershed(score, seeds, region, w, h);
      const Ip = inv2(a, b);
      const fuv = (x, y) => {
        const ph = phaseAt(x, y);
        return [Ip[0][0] * x + Ip[0][1] * y - ph[0], Ip[1][0] * x + Ip[1][1] * y - ph[1]];
      };
      // (the phase varies slowly: looked up once per 8 x 8 pixel block)
      const blk = 8, bw = Math.ceil(w / blk), phB = new Map();
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!region[i]) continue;
        const L = grown[i];
        if (!L || L === labels[i]) continue;
        const kB = Math.floor(y / blk) * bw + Math.floor(x / blk);
        let ph = phB.get(kB);
        if (!ph) { ph = phaseAt((x + 0.5) * pixel, (h - y - 0.5) * pixel); phB.set(kB, ph); }
        const px = (x + 0.5) * pixel, py = (h - y - 0.5) * pixel;
        const fu = Ip[0][0] * px + Ip[0][1] * py - ph[0], fv = Ip[1][0] * px + Ip[1][1] * py - ph[1];
        const [p, q] = pos[L - 1];
        if (Math.abs(fu - p) > 1.5 || Math.abs(fv - q) > 0.75) continue;   // too far from its own place
        labels[i] = L;
        regrown++;
      }
      void fuv;
    }

    // A crown stays on its own side of the alley: its canopy beyond the
    // middle of the alley, where the next row has a tree of its own touching
    // it, belongs to that tree (a crown sending an arm into the next row
    // looks cut wrong). Where the next row has no tree there, the crown may
    // spread over, as real trees do.
    // (tested 2026-12-07: in closed canopy (Harpe) the cut along the middle of
    // the alley made rectangular crowns, so it is OFF unless opts.rowSides)
    let alleyFixed = 0;
    if (latticeInfo && phaseAt && opts.rowSides === true) {
      const Ip = inv2(a, b);
      const blk = 8, bwB = Math.ceil(w / blk), phB = new Map();
      const bandOf = new Map();
      const foreign = [];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, l = labels[i];
        if (!l) continue;
        const t = l - 1;
        if (t >= total || !pos[t] || young[t] || !aliveAll[t]) continue;
        const kB = ((y / blk) | 0) * bwB + ((x / blk) | 0);
        let ph = phB.get(kB);
        if (!ph) { ph = phaseAt((x + 0.5) * pixel, (h - y - 0.5) * pixel); phB.set(kB, ph); }
        const px = (x + 0.5) * pixel, py = (h - y - 0.5) * pixel;
        const q = Math.round(Ip[1][0] * px + Ip[1][1] * py - ph[1]);
        if (q !== pos[t][1]) { bandOf.set(i, q); foreign.push(i); }
      }
      let frontier = [];
      for (const i of foreign) {
        const x = i % w, q = bandOf.get(i);
        for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) {
          if (j < 0 || j >= n || bandOf.has(j)) continue;
          const lj = labels[j];
          if (!lj) continue;
          const s = lj - 1;
          if (s < total && pos[s] && !young[s] && aliveAll[s] && pos[s][1] === q) { frontier.push([i, lj]); break; }
        }
      }
      const done = new Set();
      while (frontier.length) {
        const next = [];
        for (const [i, lj] of frontier) {
          if (done.has(i)) continue;
          done.add(i); labels[i] = lj; alleyFixed++;
          const x = i % w, q = bandOf.get(i);
          for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) {
            if (j < 0 || j >= n || done.has(j) || bandOf.get(j) !== q) continue;
            next.push([j, lj]);
          }
        }
        frontier = next;
      }
    }

    // Grass taken in at the edge of a crown (the grower: "you are including
    // the vegetation, grass near the canopy"). Beside a tall tree the
    // elevation model is smooth, so the grass next to it reads 1 to 5 m
    // high. A pixel is grass, not this tree, when it is BOTH low for this
    // tree (under 35 % of its top) AND lighter than the tree's own leaves
    // (above the 90 % brightest of its high part). Only such ground joined
    // to the crown's outer edge is taken off, from the outside in: a light
    // patch inside a crown (sunlit leaves) is never cut.
    let grassTrim = null;
    if (chm && opts.grassTrim !== false) {
      const cnt = new Int32Array(total + 2);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= total) cnt[l + 1]++; }
      for (let l = 1; l <= total + 1; l++) cnt[l] += cnt[l - 1];
      const at = new Int32Array(cnt[total + 1]), fillAt = cnt.slice();
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l > 0 && l <= total) at[fillAt[l]++] = i; }
      const lumaAt2 = (i) => 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
      let cutPx = 0, crownsCut = 0;
      for (let l = 1; l <= total; l++) {
        const s0 = cnt[l], s1 = cnt[l + 1];
        if (s1 - s0 < 20) continue;
        const hv = new Float32Array(s1 - s0);
        for (let k = s0; k < s1; k++) { const v = chm[at[k]]; hv[k - s0] = Number.isFinite(v) ? v : 0; }
        const top = percentile(Array.from(hv), 99);
        if (!(top >= 4)) continue;
        const coreL = [];
        for (let k = s0; k < s1; k++) if (hv[k - s0] >= 0.6 * top) coreL.push(lumaAt2(at[k]));
        if (coreL.length < 10) continue;
        const lim = percentile(coreL, 90);
        const cand = new Set();
        for (let k = s0; k < s1; k++) if (hv[k - s0] < 0.35 * top && lumaAt2(at[k]) > lim) cand.add(at[k]);
        if (!cand.size) continue;
        // from the outside in
        const stack = [];
        for (const i of cand) {
          const x = i % w, y = (i / w) | 0;
          if (x === 0 || y === 0 || x === w - 1 || y === h - 1 || labels[i - 1] !== l || labels[i + 1] !== l || labels[i - w] !== l || labels[i + w] !== l) stack.push(i);
        }
        const take = new Set(stack);
        while (stack.length) {
          const i = stack.pop(), x = i % w;
          for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) {
            if (j < 0 || j >= n || take.has(j) || !cand.has(j)) continue;
            take.add(j); stack.push(j);
          }
        }
        // (never more than a third of a crown: then it is no grass edge)
        if (!take.size || take.size > (s1 - s0) / 3) continue;
        for (const i of take) { labels[i] = 0; mask[i] = 0; }
        cutPx += take.size; crownsCut++;
      }
      grassTrim = { crowns: crownsCut, grass_removed_m2: cutPx * area };
    }

    // A crown stays in its own row (the grower: "look spacing and row by
    // row, the pecan from one row should not be crossed to another row").
    // The middle of the alley is the border between two rows: canopy of a
    // crown lying past it, in the band of the next row, is that row's: it
    // goes to the tree of that row whose planting place is nearest (within
    // 1.5 steps along the row); with no tree of that row near, it is left out.
    let rowBand = null;
    if (latticeInfo && phaseAt && opts.rowBands !== false) {
      const Ib = inv2(a, b);
      const placeL = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) placeL.set(pos[t][0] + "," + pos[t][1], t + 1);
      // (the local phase of the grid changes slowly: one value per 3 m block)
      const blk = Math.max(4, Math.round(3 / pixel)), bwB = Math.ceil(w / blk), phB = new Map();
      let movedPx = 0, outPx = 0;
      const touchedL = new Set();
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, l = labels[i];
        if (!l || l > total) continue;
        const t = l - 1;
        if (!pos[t] || !aliveAll[t]) continue;
        const kB = ((y / blk) | 0) * bwB + ((x / blk) | 0);
        const pxm = (x + 0.5) * pixel, pym = (h - y - 0.5) * pixel;
        let ph = phB.get(kB);
        if (!ph) { ph = phaseAt(pxm, pym); phB.set(kB, ph); }
        const fv = Ib[1][0] * pxm + Ib[1][1] * pym - ph[1], q = Math.round(fv);
        if (q === pos[t][1]) continue;
        const fu = Ib[0][0] * pxm + Ib[0][1] * pym - ph[0], p0 = Math.round(fu);
        let best = 0, bd = Infinity;
        for (let dp = -2; dp <= 2; dp++) {
          const L = placeL.get((p0 + dp) + "," + q);
          if (!L) continue;
          const d = Math.abs(fu - (p0 + dp));
          if (d <= 1.5 && d < bd) { bd = d; best = L; }
        }
        touchedL.add(l);
        if (best) { labels[i] = best; movedPx++; }
        else { labels[i] = 0; mask[i] = 0; outPx++; }
      }
      rowBand = { crowns_reaching_into_the_next_row: touchedL.size, given_to_that_rows_tree_m2: Math.round(movedPx * area), left_out_m2: Math.round(outPx * area) };
    }

    // A crown is crossed by no diagonal but its own (the grower: "the canopy
    // they pass through 3 diagonals, that means 3 canopies there"; "an EVEN
    // line never crosses ODD canopy"). Along a row the border between two
    // neighbouring trees runs midway between their two diagonals (parallel
    // to them), along the low valley between the crowns within a fifth of a
    // step of that midline: canopy of a crown lying past it, on the
    // neighbour's diagonal, is the neighbour's. A crown keeps at least a
    // quarter of its canopy and the canopy over its own dot; only canopy
    // touching the neighbour's crown goes over (no crown in two pieces).
    let diagCells = null;
    if (opts.debugSnap) opts.debugSnap("1 before diagonal cells", labels, w, h, pixel);   // testing only
    if (latticeInfo && phaseAt && opts.diagonalCells !== false) {
      const mE = diagM, sE = diagS;
      const Id = inv2(a, b), rowSpD = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
      const placeD = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) placeD.set(pos[t][0] + "," + pos[t][1], t + 1);
      const blk = Math.max(4, Math.round(3 / pixel)), bwD = Math.ceil(w / blk), phD = new Map();
      const sizeD = new Int32Array(total + 1), pairs = new Map();
      // (measured against the lines as drawn: each runs straight through its
      // planting place. The grower, Folkert North R5 P10 / P11: a tree
      // standing 3 m beside its row line, where the planting places are
      // closer than the design, had the blue line through the red crown -
      // the local grid there lay up to 2 m off the drawn lines.)
      const dirD = [mE * a[0] + sE * b[0], mE * a[1] + sE * b[1]], lD = Math.hypot(dirD[0], dirD[1]);
      const nD = [-dirD[1] / lD, dirD[0] / lD], cellG = new Map();
      const cellOf = (t) => {
        let gq = cellG.get(t);
        if (gq) return gq;
        const [P, q] = pos[t], S0 = dotXY(P, q), Sp = dotXY(P + 1, q), Sm = dotXY(P - 1, q);
        gq = { S0, cp: (Sp[0] - S0[0]) * nD[0] + (Sp[1] - S0[1]) * nD[1], cm: (Sm[0] - S0[0]) * nD[0] + (Sm[1] - S0[1]) * nD[1] };
        cellG.set(t, gq);
        return gq;
      };
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, l = labels[i];
        if (!l || l > total) continue;
        sizeD[l]++;
        const t = l - 1;
        if (!pos[t] || !aliveAll[t]) continue;
        const kB = ((y / blk) | 0) * bwD + ((x / blk) | 0);
        const pxm = (x + 0.5) * pixel, pym = (h - y - 0.5) * pixel;
        let ph = phD.get(kB);
        if (!ph) { ph = phaseAt(pxm, pym); phD.set(kB, ph); }
        const fu = Id[0][0] * pxm + Id[0][1] * pym - ph[0], fv = Id[1][0] * pxm + Id[1][1] * pym - ph[1];
        const [P, q] = pos[t];
        // (where along its row the diagonal through this point meets the row line)
        let off = fu - mE * sE * (fv - q) - P;
        if (opts.cellsByLines !== false) {
          const G = cellOf(t), c0 = (pxm - G.S0[0]) * nD[0] + (pym - G.S0[1]) * nD[1];
          off = c0 * G.cp > 0 ? (G.cp ? c0 / G.cp : 0) : (G.cm ? -c0 / G.cm : 0);
        }
        if (Math.abs(off) < 0.3 || Math.abs(off) > 1.5) continue;
        const nb = off > 0 ? P + 1 : P - 1;
        if (!placeD.has(nb + "," + q)) continue;
        const lo = Math.min(P, nb), key = lo + "," + q;
        let pr = pairs.get(key);
        if (!pr) { pr = { lo, q, Llo: placeD.get(lo + "," + q), Lhi: placeD.get((lo + 1) + "," + q), px: [], s: [], c: [] }; pairs.set(key, pr); }
        pr.px.push(i);
        pr.s.push((P + off - (lo + 0.5)) * inRow);   // metres past the midline toward the higher place
        pr.c.push((fv - q) * rowSpD);
      }
      const mgD = 0.2 * inRow, bszD = Math.max(pixel, 0.2);
      const lostD = new Int32Array(total + 1), retop = new Set();
      const rcD = Math.max(1.5 * pixel, 0.12 * inRow), rpD = Math.ceil(rcD / pixel);
      const dotCoverEx = (L, p, q, excl) => {
        const S = dotXY(p, q), c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
        let tot = 0, cov = 0;
        for (let dy = -rpD; dy <= rpD; dy++) for (let dx = -rpD; dx <= rpD; dx++) {
          if ((dx * dx + dy * dy) * pixel * pixel > rcD * rcD) continue;
          const yy = r0 + dy, xx = c0 + dx;
          if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
          tot++;
          const ii = yy * w + xx;
          if (labels[ii] === L && !(excl && excl.has(ii))) cov++;
        }
        return tot ? cov / tot : 0;
      };
      let pairsMoved = 0, movedD = 0, keptBack = 0, strictCut = 0, notTreeD = 0;
      const goneD = new Set();
      const sizesD = [];
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && sizeD[t + 1]) sizesD.push(sizeD[t + 1]);
      const medSizeD = sizesD.length ? percentile(sizesD, 50) : 0;
      // (share of the ground around a planting place under any crown)
      const dotCoverAny = (p, q) => {
        const S = dotXY(p, q), c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
        let tot = 0, cov = 0;
        for (let dy = -rpD; dy <= rpD; dy++) for (let dx = -rpD; dx <= rpD; dx++) {
          if ((dx * dx + dy * dy) * pixel * pixel > rcD * rcD) continue;
          const yy = r0 + dy, xx = c0 + dx;
          if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
          tot++;
          const l = labels[yy * w + xx];
          if (l && l <= total) cov++;
        }
        return tot ? cov / tot : 0;
      };
      for (const pr of pairs.values()) {
        // (a tree standing off its own planting place - its canopy not over
        // its own dot - with most of it on the neighbour's diagonal is cut
        // exactly at the middle between the two lines: each keeps the canopy
        // on its own side, around its own line)
        if (opts.strictCells !== false) {
          if (goneD.has(pr.Llo) || goneD.has(pr.Lhi)) continue;
          let loPast = 0, hiPast = 0;
          for (let k = 0; k < pr.px.length; k++) {
            const L = labels[pr.px[k]];
            if (L === pr.Llo && pr.s[k] > 0) loPast++;
            else if (L === pr.Lhi && pr.s[k] < 0) hiPast++;
          }
          const offOwn = (Z) => dotCoverEx(Z, pos[Z - 1][0], pos[Z - 1][1]) < 0.5;
          const hiOff = hiPast > 0.75 * sizeD[pr.Lhi] && offOwn(pr.Lhi), loOff = loPast > 0.75 * sizeD[pr.Llo] && offOwn(pr.Llo);
          if (hiOff || loOff) {
            for (let k = 0; k < pr.px.length; k++) {
              const u = pr.px[k], L = labels[u];
              if (L === pr.Llo && pr.s[k] > 0) { labels[u] = pr.Lhi; lostD[pr.Llo]++; movedD++; }
              else if (L === pr.Lhi && pr.s[k] < 0) { labels[u] = pr.Llo; lostD[pr.Lhi]++; movedD++; }
            }
            if (pr.Llo <= count) retop.add(pr.Llo);
            if (pr.Lhi <= count) retop.add(pr.Lhi);
            strictCut++;
            pairsMoved++;
            // (still not over its own planting place: it was no tree there,
            // only a second top in the neighbour's crown - the grower, Folkert
            // North R5 P11. Its canopy is the neighbour's; the place is empty.)
            // (only a small piece - under half a usual crown - whose planting
            // place is bare ground, under no canopy at all: a full-size
            // crown whose dot falls in a gap of its leaves is a tree there)
            for (const [X, Y, off] of [[pr.Lhi, pr.Llo, hiOff], [pr.Llo, pr.Lhi, loOff]]) {
              if (!off || !offOwn(X) || sizeD[X] >= 0.5 * medSizeD || dotCoverAny(pos[X - 1][0], pos[X - 1][1]) >= 0.25) continue;
              for (let i = 0; i < n; i++) if (labels[i] === X) labels[i] = Y;
              aliveAll[X - 1] = 0;
              if (X <= count) alive[X - 1] = 0;
              goneD.add(X);
              retop.delete(X);
              notTreeD++;
            }
            continue;
          }
        }
        // the valley: in each strip across the row, the place within a fifth
        // of a step of the midline where the canopy is lowest; smoothed
        const acc = new Map();
        let lo = Infinity, hi = -Infinity;
        for (let k = 0; k < pr.px.length; k++) {
          const s = pr.s[k];
          if (Math.abs(s) > mgD) continue;
          const v = score[pr.px[k]], cb = Math.round(pr.c[k] / bszD), sb = Math.round(s / bszD);
          let m = acc.get(cb);
          if (!m) acc.set(cb, (m = new Map()));
          const e = m.get(sb);
          if (e) { e[0] += v; e[1]++; } else m.set(sb, [v, 1]);
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        const tie = 0.01 * Math.max(1e-6, hi - lo), raw = new Map();
        for (const [cb, m] of acc) {
          let bsb = 0, bv = Infinity;
          for (const [sb, [sum, k]] of m) { const v = sum / k + tie * Math.abs(sb); if (v < bv) { bv = v; bsb = sb; } }
          raw.set(cb, bsb * bszD);
        }
        const bnd = new Map();
        for (const cb of raw.keys()) {
          const win = [];
          for (let d2 = -3; d2 <= 3; d2++) if (raw.has(cb + d2)) win.push(raw.get(cb + d2));
          win.sort((x, y) => x - y);
          bnd.set(cb, win[win.length >> 1]);
        }
        const border = (c) => { const v = bnd.get(Math.round(c / bszD)); return v === undefined ? 0 : v; };
        const toHi = [], toLo = [];
        for (let k = 0; k < pr.px.length; k++) {
          const L = labels[pr.px[k]], bb = border(pr.c[k]);
          if (L === pr.Llo && pr.s[k] > bb) toHi.push(pr.px[k]);
          else if (L === pr.Lhi && pr.s[k] < bb) toLo.push(pr.px[k]);
        }
        let moved = false;
        for (const [list, X, Y] of [[toHi, pr.Llo, pr.Lhi], [toLo, pr.Lhi, pr.Llo]]) {
          if (!list.length) continue;
          // (only the canopy touching the neighbour's crown goes over)
          const S = new Set(list), seen = new Set(), take = [];
          for (const i0 of list) {
            if (seen.has(i0)) continue;
            const comp = [i0], st = [i0];
            seen.add(i0);
            let touches = false;
            while (st.length) {
              const u = st.pop(), ux = u % w;
              for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) {
                if (v < 0 || v >= n) continue;
                if (labels[v] === Y && !S.has(v)) touches = true;
                if (S.has(v) && !seen.has(v)) { seen.add(v); comp.push(v); st.push(v); }
              }
            }
            if (touches) for (const u of comp) take.push(u);
          }
          if (take.length * area < 0.3) continue;
          const tk = new Set(take), pX = pos[X - 1];
          if (opts.debugCells) opts.debugCells({ X, Y, pos: pX, take_m2: take.length * area, lost_m2: lostD[X] * area, size_m2: sizeD[X] * area, list_m2: list.length * area, dot: dotCoverEx(X, pX[0], pX[1]), dotAfter: dotCoverEx(X, pX[0], pX[1], tk) });   // testing only
          if (lostD[X] + take.length > 0.75 * sizeD[X] || (dotCoverEx(X, pX[0], pX[1]) >= 0.5 && dotCoverEx(X, pX[0], pX[1], tk) < 0.5)) { keptBack++; continue; }
          for (const u of take) labels[u] = Y;
          lostD[X] += take.length;
          movedD += take.length;
          moved = true;
          if (X <= count) retop.add(X);
        }
        if (moved) pairsMoved++;
      }
      // (canopy two or more diagonals away from its own tree - one crown over
      // three dots - goes to the tree of the diagonal it lies on, where it
      // touches that tree)
      let farMoved = 0;
      {
        const far = new Map();
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const i = y * w + x, l = labels[i];
          if (!l || l > total) continue;
          const t = l - 1;
          if (!pos[t] || !aliveAll[t]) continue;
          const kB = ((y / blk) | 0) * bwD + ((x / blk) | 0);
          const pxm = (x + 0.5) * pixel, pym = (h - y - 0.5) * pixel;
          let ph = phD.get(kB);
          if (!ph) { ph = phaseAt(pxm, pym); phD.set(kB, ph); }
          const fu = Id[0][0] * pxm + Id[0][1] * pym - ph[0], fv = Id[1][0] * pxm + Id[1][1] * pym - ph[1];
          const [P, q] = pos[t], k = Math.round(fu - mE * sE * (fv - q) - P);
          if (Math.abs(k) < 2) continue;
          const Y = placeD.get((P + k) + "," + q);
          if (!Y || Y === l) continue;
          const key = l + ">" + Y;
          if (!far.has(key)) far.set(key, [l, Y, []]);
          far.get(key)[2].push(i);
        }
        for (const [X, Y, list] of far.values()) {
          const S = new Set(list), seen = new Set(), take = [];
          for (const i0 of list) {
            if (seen.has(i0)) continue;
            const comp = [i0], st = [i0];
            seen.add(i0);
            let touches = false;
            while (st.length) {
              const u = st.pop(), ux = u % w;
              for (const v of [ux > 0 ? u - 1 : -1, ux < w - 1 ? u + 1 : -1, u - w, u + w]) {
                if (v < 0 || v >= n) continue;
                if (labels[v] === Y && !S.has(v)) touches = true;
                if (S.has(v) && !seen.has(v)) { seen.add(v); comp.push(v); st.push(v); }
              }
            }
            if (touches) for (const u of comp) take.push(u);
          }
          if (!take.length) continue;
          const tk = new Set(take), pX = pos[X - 1];
          if (lostD[X] + take.length > 0.75 * sizeD[X] || (dotCoverEx(X, pX[0], pX[1]) >= 0.5 && dotCoverEx(X, pX[0], pX[1], tk) < 0.5)) { keptBack++; continue; }
          for (const u of take) labels[u] = Y;
          lostD[X] += take.length;
          movedD += take.length;
          farMoved += take.length;
          if (X <= count) retop.add(X);
        }
      }
      // (a piece of a crown lying apart from it, off its own diagonal strip -
      // its line does not pass through it - is canopy of the tree it grows
      // from: it goes to the crown of its row it touches most)
      let piecesMoved = 0;
      if (opts.detachedToTouching !== false) {
        const compD = new Int32Array(n).fill(-1), qD = new Int32Array(n);
        const cSize = [], cL = [], bigD = new Map(), cFirst = [];
        for (let i0 = 0; i0 < n; i0++) {
          const L = labels[i0];
          if (!L || L > total || compD[i0] >= 0) continue;
          const k = cSize.length;
          let qh = 0, qt = 0;
          qD[qt++] = i0; compD[i0] = k;
          while (qh < qt) {
            const u = qD[qh++], x = u % w;
            if (x > 0 && labels[u - 1] === L && compD[u - 1] < 0) { compD[u - 1] = k; qD[qt++] = u - 1; }
            if (x < w - 1 && labels[u + 1] === L && compD[u + 1] < 0) { compD[u + 1] = k; qD[qt++] = u + 1; }
            if (u >= w && labels[u - w] === L && compD[u - w] < 0) { compD[u - w] = k; qD[qt++] = u - w; }
            if (u + w < n && labels[u + w] === L && compD[u + w] < 0) { compD[u + w] = k; qD[qt++] = u + w; }
          }
          cSize.push(qt); cL.push(L); cFirst.push(i0);
          const bb = bigD.get(L);
          if (bb === undefined || cSize[bb] < qt) bigD.set(L, k);
        }
        const pieceK = [];
        for (let k = 0; k < cSize.length; k++) if (bigD.get(cL[k]) !== k && pos[cL[k] - 1] && aliveAll[cL[k] - 1]) pieceK.push(k);
        if (pieceK.length) {
          const want = new Set(pieceK), pxK = new Map();
          for (let i = 0; i < n; i++) { const k = compD[i]; if (k >= 0 && want.has(k)) { if (!pxK.has(k)) pxK.set(k, []); pxK.get(k).push(i); } }
          for (const k of pieceK) {
            const X = cL[k], [P, q] = pos[X - 1], list = pxK.get(k) || [];
            // (on its own strip: it stays)
            let onOwn = 0;
            for (const i of list) {
              const x = i % w, y = (i / w) | 0, kB = ((y / blk) | 0) * bwD + ((x / blk) | 0);
              const pxm = (x + 0.5) * pixel, pym = (h - y - 0.5) * pixel;
              let ph = phD.get(kB);
              if (!ph) { ph = phaseAt(pxm, pym); phD.set(kB, ph); }
              const fu = Id[0][0] * pxm + Id[0][1] * pym - ph[0], fv = Id[1][0] * pxm + Id[1][1] * pym - ph[1];
              if (Math.abs(fu - mE * sE * (fv - q) - P) < 0.5) onOwn++;
            }
            if (onOwn >= 0.5 * list.length) continue;
            const touch = new Map();
            for (const u of list) {
              const x = u % w;
              for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, u - w, u + w]) {
                if (v < 0 || v >= n) continue;
                const l2 = labels[v];
                if (!l2 || l2 === X || l2 > total || !pos[l2 - 1] || pos[l2 - 1][1] !== q) continue;
                touch.set(l2, (touch.get(l2) || 0) + 1);
              }
            }
            let to = 0, tb = 0;
            for (const [l2, c2] of touch) if (c2 > tb) { tb = c2; to = l2; }
            if (!to) continue;
            for (const u of list) labels[u] = to;
            piecesMoved++;
            movedD += list.length;
            if (X <= count) retop.add(X);
          }
        }
      }
      // (a tree whose top went over gets its top back on the highest canopy it keeps)
      if (retop.size) {
        const need = [], bestI = new Map();
        for (const L of retop) { const t = L - 1, ti = (h - 1 - Math.floor(pts[t][1] / pixel)) * w + Math.floor(pts[t][0] / pixel); if (!(ti >= 0 && ti < n && labels[ti] === L)) need.push(L); }
        if (need.length) {
          const needS = new Set(need);
          for (let i = 0; i < n; i++) { const l = labels[i]; if (needS.has(l)) { const bi = bestI.get(l); if (bi === undefined || score[i] > score[bi]) bestI.set(l, i); } }
          for (const [L, bi] of bestI) { const xy = [(bi % w + 0.5) * pixel, (h - ((bi / w) | 0) - 0.5) * pixel]; pts[L - 1] = xy; knots[L - 1] = xy; }
        }
      }
      diagCells = { neighbour_borders_moved: pairsMoved, canopy_given_to_the_tree_of_its_diagonal_m2: Math.round(movedD * area), of_it_two_or_more_diagonals_away_m2: Math.round(farMoved * area), pieces_apart_off_their_diagonal_given_to_the_tree_they_touch: piecesMoved, left_where_a_crown_would_lose_too_much: keptBack, off_its_place_cut_at_the_middle_between_lines: strictCut, second_tops_joined_to_their_tree: notTreeD };
    }
    if (opts.debugSnap) opts.debugSnap("2 after diagonal cells", labels, w, h, pixel);   // testing only

    // Grass at the foot of a grown pecan (the grower: "proper segmentation,
    // no grass", "you have the DSM and the ortho"). Beside a crown the
    // elevation model is smeared over the grass and weeds at its foot: they
    // read 1 to 2.5 m and the colour step takes them for the crown's lower
    // leaves, so light grass strips hung on the crowns. On a grown tree (its
    // own top at least 5 m) canopy lower than a third of its own top (and
    // under 1.5 m) is not its crown and is left out; young trees and smaller
    // trees keep all their leaves, and so does the middle of every crown
    // (within a fifth of a step of its top).
    const footGrass = { crowns: 0, removed_m2: 0 };
    if (chm && opts.footTrim !== false) {
      const frac = opts.footShare ?? 0.35, minTop = opts.footMinTop ?? 5;
      const cntH = new Int32Array(total + 1);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) cntH[l]++; }
      const offH = new Int32Array(total + 2);
      for (let l = 1; l <= total; l++) offH[l + 1] = offH[l] + cntH[l];
      const valsH = new Float32Array(offH[total + 1]), fillH = offH.slice();
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) valsH[fillH[l]++] = chm[i]; }
      const topH = new Float32Array(total + 1);
      for (let l = 1; l <= total; l++) {
        if (!cntH[l]) continue;
        const v = valsH.subarray(offH[l], offH[l + 1]).sort();
        topH[l] = v[Math.floor(0.95 * (v.length - 1))];
      }
      // (the ground around each crown, 0.4 to 1.2 m outside it: its median
      // height in the elevation model)
      const ringMedian = () => {
        const r0 = Math.max(1, Math.round(0.4 / pixel)), r1 = Math.max(r0 + 1, Math.round(1.2 / pixel));
        const src = new Int32Array(n), dist = new Uint16Array(n).fill(65535), qq = new Int32Array(n);
        let qh = 0, qt = 0;
        for (let i = 0; i < n; i++) if (labels[i] && labels[i] <= total) { src[i] = labels[i]; dist[i] = 0; qq[qt++] = i; }
        while (qh < qt) {
          const u = qq[qh++], d = dist[u] + 1;
          if (d > r1) continue;
          const x = u % w;
          for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, u - w, u + w]) {
            if (v < 0 || v >= n || dist[v] <= d || labels[v] || !valid[v]) continue;
            dist[v] = d; src[v] = src[u]; qq[qt++] = v;
          }
        }
        const ringN = new Int32Array(total + 1);
        for (let i = 0; i < n; i++) if (!labels[i] && dist[i] >= r0 && dist[i] <= r1 && src[i] && Number.isFinite(chm[i])) ringN[src[i]]++;
        const ringOff = new Int32Array(total + 2);
        for (let l = 1; l <= total; l++) ringOff[l + 1] = ringOff[l] + ringN[l];
        const ringV = new Float32Array(ringOff[total + 1]), ringF = ringOff.slice();
        for (let i = 0; i < n; i++) if (!labels[i] && dist[i] >= r0 && dist[i] <= r1 && src[i] && Number.isFinite(chm[i])) ringV[ringF[src[i]]++] = chm[i];
        const at = new Float32Array(total + 1).fill(NaN);
        for (let l = 1; l <= total; l++) {
          if (ringN[l] < 8) continue;
          const v = ringV.subarray(ringOff[l], ringOff[l + 1]).sort();
          at[l] = v[Math.floor(0.5 * (v.length - 1))];
        }
        return at;
      };
      const keepR = 0.2 * inRow, hitL = new Uint8Array(total + 1);
      let removedF = 0;
      const cutIdx = [];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, l = labels[i];
        if (!l || l > total) continue;
        const tp = topH[l];
        if (!(tp >= minTop)) continue;
        const v = chm[i];
        if (!Number.isFinite(v) || v >= Math.max(1.5, frac * tp)) continue;
        const tt = pts[l - 1];
        if (tt && Math.hypot((x + 0.5) * pixel - tt[0], (h - y - 0.5) * pixel - tt[1]) < keepR) continue;
        labels[i] = 0; mask[i] = 0; removedF++; hitL[l] = 1; cutIdx.push(i, l);
      }
      // (low branches on mowed ground: in a field mowed under the trees
      // (the ground 0.4 to 1.2 m outside the trimmed crowns reads 0.5 m or
      // more at no more than one tree in ten) the elevation model is not
      // smeared over grass beside the crowns, so a crown on mowed ground
      // (under 0.3 m) gets back its low branches - the canopy taken off
      // above that ground + 0.8 m; only canopy at ground level stays out.
      // In a grassy field (Harpe North and South, Peters) the cut stays.)
      footGrass.field_trees_in_grass_share = null;
      footGrass.low_branches_on_mowed_ground_kept_m2 = 0;
      if (opts.footRing !== false && cutIdx.length) {
        const groundAt = ringMedian();
        let nG = 0, nGrass = 0;
        for (let l = 1; l <= total; l++) if (topH[l] >= minTop && Number.isFinite(groundAt[l])) { nG++; if (groundAt[l] >= 0.5) nGrass++; }
        const share = nG ? nGrass / nG : 1;
        footGrass.field_trees_in_grass_share = Math.round(share * 1000) / 1000;
        if (nG >= 20 && share <= (opts.footMowedShare ?? 0.10)) {
          let back = 0;
          for (let k = 0; k < cutIdx.length; k += 2) {
            const i = cutIdx[k], l = cutIdx[k + 1], g = groundAt[l];
            if (!(g < (opts.footMowed ?? 0.3)) || !(chm[i] >= Math.max(0, g) + 0.8) || labels[i]) continue;
            labels[i] = l; mask[i] = 1; back++;
          }
          removedF -= back;
          footGrass.low_branches_on_mowed_ground_kept_m2 = Math.round(back * area);
        }
      }
      footGrass.removed_m2 = Math.round(removedF * area);
      for (let l = 1; l <= total; l++) footGrass.crowns += hitL[l];

      // Tall grass and weeds (the grower: "pecan is planted on lines, its
      // canopy is not like grass", "keep the pecan only"). Where the ground
      // around a crown is tall grass (it reads 0.8 m or more in the
      // elevation model, measured 0.4 to 1.2 m outside the crown), the
      // crown's canopy no higher than that grass + 0.8 m is grass too and is
      // left out (the crown's own middle above it stays); a crown that does
      // not stand above the grass at all is no pecan. Young trees on bare
      // strips (low ground around) are not touched.
      if (opts.tallGrass !== false) {
        const r0 = Math.max(1, Math.round(0.4 / pixel)), r1 = Math.max(r0 + 1, Math.round(1.2 / pixel));
        const src = new Int32Array(n), dist = new Uint16Array(n).fill(65535), qq = new Int32Array(n);
        let qh = 0, qt = 0;
        for (let i = 0; i < n; i++) if (labels[i] && labels[i] <= total) { src[i] = labels[i]; dist[i] = 0; qq[qt++] = i; }
        while (qh < qt) {
          const u = qq[qh++], d = dist[u] + 1;
          if (d > r1) continue;
          const x = u % w;
          for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, u - w, u + w]) {
            if (v < 0 || v >= n || dist[v] <= d || labels[v] || !valid[v]) continue;
            dist[v] = d; src[v] = src[u]; qq[qt++] = v;
          }
        }
        const ringN = new Int32Array(total + 1);
        for (let i = 0; i < n; i++) if (!labels[i] && dist[i] >= r0 && dist[i] <= r1 && src[i] && Number.isFinite(chm[i])) ringN[src[i]]++;
        const ringOff = new Int32Array(total + 2);
        for (let l = 1; l <= total; l++) ringOff[l + 1] = ringOff[l] + ringN[l];
        const ringV = new Float32Array(ringOff[total + 1]), ringF = ringOff.slice();
        for (let i = 0; i < n; i++) if (!labels[i] && dist[i] >= r0 && dist[i] <= r1 && src[i] && Number.isFinite(chm[i])) ringV[ringF[src[i]]++] = chm[i];
        const grassAt = new Float32Array(total + 1);
        for (let l = 1; l <= total; l++) {
          if (ringN[l] < 8) continue;
          const v = ringV.subarray(ringOff[l], ringOff[l + 1]).sort();
          grassAt[l] = v[Math.floor(0.5 * (v.length - 1))];
        }
        // (own top again, over the canopy left after the foot trim)
        const topT = new Float32Array(total + 1), medT = new Float32Array(total + 1), pxT = new Int32Array(total + 1);
        {
          const c2 = new Int32Array(total + 1);
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) c2[l]++; }
          const o2 = new Int32Array(total + 2);
          for (let l = 1; l <= total; l++) o2[l + 1] = o2[l] + c2[l];
          const v2 = new Float32Array(o2[total + 1]), f2 = o2.slice();
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) v2[f2[l]++] = chm[i]; }
          for (let l = 1; l <= total; l++) if (c2[l]) { const v = v2.subarray(o2[l], o2[l + 1]).sort(); topT[l] = v[Math.floor(0.95 * (v.length - 1))]; medT[l] = v[Math.floor(0.5 * (v.length - 1))]; pxT[l] = c2[l]; }
        }
        const gMin = opts.tallGrassMin ?? 0.8, above = opts.tallGrassAbove ?? 0.8;
        const notTree = new Uint8Array(total + 1);
        for (let l = 1; l <= total; l++) if (grassAt[l] >= gMin && topT[l] < grassAt[l] + above + 0.4) notTree[l] = 1;
        // (a "young tree" that is a wide patch, over 5 m², about knee to
        // chest high all over (middle 0.8 to 1.45 m, top under 2.7 m) is a
        // patch of tall grass in a gap: a young pecan that wide stands
        // higher, and a sapling the elevation model cannot see reads flat)
        let youngGrass = 0;
        for (let l = 1; l <= total; l++) {
          if (notTree[l] || !young[l - 1] || pxT[l] * area < 5) continue;
          if (medT[l] >= 0.8 && medT[l] < 1.45 && topT[l] < 2.7) { notTree[l] = 1; youngGrass++; }
        }
        // (a sapling on its planting place stays: when a crown taken for
        // grass has, at its own top, a small separate piece (0.3 to 4 m²)
        // that the elevation model reads low (mostly under 1 m: a sapling it
        // cannot see, not tall grass), that piece is the young pecan and is
        // kept; the grass patch it was joined to goes)
        const keepPx = new Uint8Array(n), sap = new Uint8Array(total + 1);
        let saplings = 0;
        if (opts.keepSapling !== false) {
          const seen = new Uint8Array(n), stack = new Int32Array(n);
          const bestD = new Float32Array(total + 1).fill(Infinity), bestC = new Array(total + 1), bestOk = new Uint8Array(total + 1);
          for (let s = 0; s < n; s++) {
            const l = labels[s];
            if (!l || l > total || !notTree[l] || seen[s]) continue;
            const tt = pts[l - 1];
            let sp = 0, low = 0, fin = 0, dmin = Infinity;
            const comp = [];
            stack[sp++] = s; seen[s] = 1;
            while (sp) {
              const u = stack[--sp]; comp.push(u);
              const ux = u % w, uy = (u / w) | 0, v = chm[u];
              if (Number.isFinite(v)) { fin++; if (v < 1.0) low++; }
              if (tt) { const d = Math.hypot((ux + 0.5) * pixel - tt[0], (h - uy - 0.5) * pixel - tt[1]); if (d < dmin) dmin = d; }
              for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                const xx = ux + dx, yy = uy + dy;
                if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                const q = yy * w + xx;
                if (seen[q] || labels[q] !== l) continue;
                seen[q] = 1; stack[sp++] = q;
              }
            }
            if (dmin < bestD[l]) {
              const m2 = comp.length * area;
              bestD[l] = dmin; bestC[l] = comp;
              bestOk[l] = dmin <= 0.6 && m2 >= 0.3 && m2 <= 4 && (fin === 0 || low >= 0.5 * fin) ? 1 : 0;
            }
          }
          for (let l = 1; l <= total; l++) {
            if (!notTree[l] || !bestOk[l]) continue;
            for (const u of bestC[l]) keepPx[u] = 1;
            sap[l] = 1; saplings++;
          }
        }
        let removedG = 0, crownsG = 0;
        const hitG = new Uint8Array(total + 1);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const i = y * w + x, l = labels[i];
          if (!l || l > total) continue;
          const gl = grassAt[l];
          if (sap[l]) {
            if (keepPx[i]) continue;
          } else if (!notTree[l]) {
            if (!(gl >= gMin)) continue;
            const v = chm[i];
            if (!Number.isFinite(v) || v >= gl + above || v >= 0.6 * topT[l]) continue;
            const tt = pts[l - 1];
            if (tt && Math.hypot((x + 0.5) * pixel - tt[0], (h - y - 0.5) * pixel - tt[1]) < keepR) continue;
          }
          labels[i] = 0; mask[i] = 0; removedG++; hitG[l] = 1;
        }
        for (let l = 1; l <= total; l++) if (notTree[l] && !sap[l]) { aliveAll[l - 1] = 0; crownsG++; }
        // A young or small pecan is a compact crown on its row line (the
        // grower: "pecan is planted in row lines, why are you counting
        // grass"): its crown reaches at most about 0.6 of its height (at
        // least 1 m) from its own top; canopy further out is the grass
        // and weeds around it and is left out.
        let tails = 0;
        if (opts.compactYoung !== false) {
          const hitT = new Uint8Array(total + 1);
          // (measured from the thickest part of the crown, the point deepest
          // inside it: a thin grass tail is never that)
          const inner = new Uint8Array(n);
          for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
            const i = y * w + x, l = labels[i];
            if (l && labels[i - 1] === l && labels[i + 1] === l && labels[i - w] === l && labels[i + w] === l) inner[i] = 1;
          }
          const depth = edt(inner, w, h);
          const coreAt = new Int32Array(total + 1).fill(-1), allC = new Int32Array(total + 1);
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total) { allC[l]++; if (coreAt[l] < 0 || depth[i] > depth[coreAt[l]]) coreAt[l] = i; } }
          // (a crown mostly outside the elevation model is not judged by it)
          for (let l = 1; l <= total; l++) if (pxT[l] < 0.5 * allC[l] && !young[l - 1]) coreAt[l] = -1;
          // (a sapling-sized crown, 3 m² or less, has no tail worth cutting)
          for (let l = 1; l <= total; l++) if (allC[l] * area <= 3) coreAt[l] = -1;
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const i = y * w + x, l = labels[i];
            if (!l || l > total) continue;
            const t = l - 1;
            if (!(topT[l] < 4.5 || (young[t] && topT[l] < 5))) continue;
            const ci = coreAt[l];
            if (ci < 0) continue;
            const tt = [((ci % w) + 0.5) * pixel, (h - ((ci / w) | 0) - 0.5) * pixel];
            const R = Math.max(1.0, 0.6 * topT[l]);
            if (Math.hypot((x + 0.5) * pixel - tt[0], (h - y - 0.5) * pixel - tt[1]) <= R) continue;
            // (and the leaves at its own top / planting place stay)
            const pt = pts[t];
            if (pt && Math.hypot((x + 0.5) * pixel - pt[0], (h - y - 0.5) * pixel - pt[1]) <= 0.5) continue;
            labels[i] = 0; mask[i] = 0; tails++; hitT[l] = 1;
          }
          footGrass.grass_around_young_crowns_m2 = Math.round(tails * area);
          footGrass.young_crowns_trimmed_to_their_crown = hitT.reduce((s, v) => s + v, 0);
        }
        footGrass.tall_grass_removed_m2 = Math.round(removedG * area);
        footGrass.crowns_in_tall_grass_trimmed = hitG.reduce((s, v) => s + v, 0);
        footGrass.crowns_not_above_the_grass_dropped = crownsG;
        footGrass.wide_grass_patches_taken_for_young_trees_dropped = youngGrass;
        footGrass.saplings_kept_on_their_planting_place_grass_beside_dropped = saplings;
      }

      // Colour of the leaves (the grower: "the colour of pecan canopy is not
      // like grass or vegetation"). Learnt in this image: the pecan leaves
      // (the upper part of the grown crowns, at least 4 m high) against the
      // green ground cover (grass and weeds well away from the canopy), each
      // by brightness, fine leaf texture, greenness and yellowness. A low
      // crown (its top under 4.5 m: young trees, bushes, grass) whose pixels
      // on average look more like the grass than like the pecan leaves is
      // not a pecan and is left out.
      const fineX = input.fine || (rgba && rgba.fine) || null;
      // (tested 2026-12-12: young pecans on the strips read as grass and
      // were lost, grass beside big crowns read as leaves; OFF unless
      // opts.leafColour is true)
      if (opts.leafColour === true && fineX && fineX.length === n) {
        const Yc = (i) => 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
        const featC = (i) => {
          const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2], y = Yc(i);
          return [Math.log1p(y), Math.log(fineX[i] / (y + 1) + 0.01), (2 * G - R - B) / (R + G + B + 1), ((R + G) / 2 - B) / (y + 1)];
        };
        const topC = new Float32Array(total + 1);
        {
          const c2 = new Int32Array(total + 1);
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) c2[l]++; }
          const o2 = new Int32Array(total + 2);
          for (let l = 1; l <= total; l++) o2[l + 1] = o2[l] + c2[l];
          const v2 = new Float32Array(o2[total + 1]), f2 = o2.slice();
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && Number.isFinite(chm[i])) v2[f2[l]++] = chm[i]; }
          for (let l = 1; l <= total; l++) if (c2[l]) { const v = v2.subarray(o2[l], o2[l + 1]).sort(); topC[l] = v[Math.floor(0.95 * (v.length - 1))]; }
        }
        const crownBin = new Uint8Array(n);
        for (let i = 0; i < n; i++) crownBin[i] = labels[i] ? 1 : 0;
        const awayC = edt(not(crownBin), w, h);
        const leafI = [], grassI = [];
        for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
          const i = y * w + x;
          if (!valid[i]) continue;
          const l = labels[i];
          if (l && l <= total) {
            if (topC[l] >= 4 && Number.isFinite(chm[i]) && chm[i] >= 0.7 * topC[l]) leafI.push(i);
          } else if (!l && awayC[i] * pixel > 1.5) {
            const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2];
            if ((2 * G - R - B) / (R + G + B + 1) > 0.02 && !(chm[i] >= 2.5)) grassI.push(i);
          }
        }
        const fitC = (list) => {
          let L = list;
          if (L.length > 20000) { const st = L.length / 20000; L = Array.from({ length: 20000 }, (_, k) => list[Math.floor(k * st)]); }
          const k = 4, mu = new Float64Array(k), C = new Float64Array(k * k);
          const rows = L.map(featC);
          for (const r of rows) for (let a2 = 0; a2 < k; a2++) mu[a2] += r[a2] / rows.length;
          for (const r of rows) for (let a2 = 0; a2 < k; a2++) for (let b2 = 0; b2 < k; b2++) C[a2 * k + b2] += (r[a2] - mu[a2]) * (r[b2] - mu[b2]) / rows.length;
          for (let a2 = 0; a2 < k; a2++) C[a2 * k + a2] += 1e-4;
          const inv = invertSym(C, k);
          return inv && { mu, Ci: inv.inv, ld: inv.logdet };
        };
        const mLeaf = leafI.length >= 500 ? fitC(leafI) : null, mGrass = grassI.length >= 500 ? fitC(grassI) : null;
        if (mLeaf && mGrass) {
          const llC = (m, f) => { let q = 0; const d = f.map((v, a2) => v - m.mu[a2]); for (let a2 = 0; a2 < 4; a2++) for (let b2 = 0; b2 < 4; b2++) q += d[a2] * m.Ci[a2 * 4 + b2] * d[b2]; return -0.5 * (q + m.ld); };
          const sumS = new Float64Array(total + 1), nS = new Int32Array(total + 1);
          for (let i = 0; i < n; i++) {
            const l = labels[i];
            if (!l || l > total || !(topC[l] < (opts.leafColourTop ?? 4.5))) continue;
            const f = featC(i), d = llC(mLeaf, f) - llC(mGrass, f);
            sumS[l] += Math.max(-10, Math.min(10, d)); nS[l]++;
          }
          let dropped = 0, droppedM2 = 0;
          const dropL = new Uint8Array(total + 1);
          for (let l = 1; l <= total; l++) if (nS[l] && sumS[l] / nS[l] < (opts.leafColourCut ?? 0)) { dropL[l] = 1; dropped++; }
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && l <= total && dropL[l]) { labels[i] = 0; mask[i] = 0; droppedM2++; } }
          for (let l = 1; l <= total; l++) if (dropL[l]) aliveAll[l - 1] = 0;
          footGrass.low_crowns_coloured_like_grass_dropped = dropped;
          footGrass.low_crowns_coloured_like_grass_m2 = Math.round(droppedM2 * area);
          footGrass.colour_learnt_from = { pecan_leaf_cells: leafI.length, grass_cells: grassI.length };
          if (opts.debugColour) opts.debugColour({ sumS, nS, topC, total });   // testing only
        }
      }
    }

    // A crown is one piece (the grower: "the segmentation looks terrible").
    // A small bit of a crown lying apart from it (under 3 m² and under a
    // quarter of the crown: a few leaves seen through a gap, a speck left by
    // a cut) goes to the crown it touches most; a lone speck under 1 m² that
    // touches no crown is left out.
    if (opts.debugSnap) opts.debugSnap("3 before specks", labels, w, h, pixel);   // testing only
    const specks = { joined: 0, dropped: 0, dropped_m2: 0 };
    if (opts.cleanSpecks !== false) {
      const comp = new Int32Array(n).fill(-1), queue = new Int32Array(n);
      const compSize = [], compL = [], bigOf = new Map();
      for (let i0 = 0; i0 < n; i0++) {
        const L = labels[i0];
        if (!L || comp[i0] >= 0) continue;
        const k = compSize.length;
        let qh = 0, qt = 0;
        queue[qt++] = i0; comp[i0] = k;
        while (qh < qt) {
          const u = queue[qh++], x = u % w;
          if (x > 0 && labels[u - 1] === L && comp[u - 1] < 0) { comp[u - 1] = k; queue[qt++] = u - 1; }
          if (x < w - 1 && labels[u + 1] === L && comp[u + 1] < 0) { comp[u + 1] = k; queue[qt++] = u + 1; }
          if (u >= w && labels[u - w] === L && comp[u - w] < 0) { comp[u - w] = k; queue[qt++] = u - w; }
          if (u + w < n && labels[u + w] === L && comp[u + w] < 0) { comp[u + w] = k; queue[qt++] = u + w; }
        }
        compSize.push(qt); compL.push(L);
        const b = bigOf.get(L);
        if (b === undefined || compSize[b] < qt) bigOf.set(L, k);
      }
      // (the crown is the part under its own top, even when it is not the
      // biggest: Folkert South R10 P9, a young pecan on its place, lost its
      // plant and kept a strip of the hedge 7 m away)
      if (opts.specksByTop !== false) {
        for (let L = 1; L <= total; L++) {
          const tp = knots[L - 1];
          if (!tp || !bigOf.has(L)) continue;
          const X = Math.floor(tp[0] / pixel), Y = Math.floor(h - tp[1] / pixel);
          if (X >= 0 && Y >= 0 && X < w && Y < h && labels[Y * w + X] === L) bigOf.set(L, comp[Y * w + X]);
        }
      }
      const lim3 = 3 / area, lim1 = 1 / area;
      const smallK = new Set();
      for (let k = 0; k < compSize.length; k++) {
        const b = bigOf.get(compL[k]);
        if (b !== k && compSize[k] < lim3 && compSize[k] <= 0.25 * compSize[b]) smallK.add(k);
      }
      if (smallK.size) {
        const pxOf = new Map();
        for (let i = 0; i < n; i++) { const k = comp[i]; if (k >= 0 && smallK.has(k)) { if (!pxOf.has(k)) pxOf.set(k, []); pxOf.get(k).push(i); } }
        for (const [k, P2] of pxOf) {
          const L = compL[k], touch = new Map();
          for (const u of P2) {
            const x = u % w;
            for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, u - w, u + w]) {
              if (v < 0 || v >= n) continue;
              const l2 = labels[v];
              if (l2 && l2 !== L) touch.set(l2, (touch.get(l2) || 0) + 1);
            }
          }
          // (only to a crown of the same row: a crown never crosses its row)
          const rowOf = (l3) => (l3 <= total && pos[l3 - 1] ? pos[l3 - 1][1] : null);
          let to = 0, tb = 0;
          for (const [l2, c2] of touch) {
            if (rowBand && rowOf(L) !== null && rowOf(l2) !== null && rowOf(l2) !== rowOf(L)) continue;
            if (c2 > tb) { tb = c2; to = l2; }
          }
          if (to) { for (const u of P2) labels[u] = to; specks.joined++; }
          else if (!touch.size && P2.length < lim1) { for (const u of P2) { labels[u] = 0; mask[u] = 0; } specks.dropped++; specks.dropped_m2 += P2.length * area; }
        }
      }
    }

    // A crown is the canopy around its own top (the grower, Folkert North
    // R3 P3: "never count this" - a spot of bush in the grass 2.7 m beside
    // the crown, drawn as a part of it). A part of a crown lying apart from
    // the part under its top - over 1 m from it, and over 1 m from every
    // other crown (alone in the grass, not canopy between two crowns) - is a
    // bush, weeds or grass, not that tree: it is left out. Where the top
    // stands in the smaller part (a young pecan on its row line, with a
    // sliver of the neighbour's crown), the part under the top is the tree.
    // (run here, and again once the pieces off the planting places have
    // joined the tree they touch: such a piece can bring a spot with it)
    const apart = { parts: 0, m2: 0 };
    const dropApart = (book) => {
      const comp = new Int32Array(n).fill(-1), order = new Int32Array(n);
      const compL = [], cStart = [], cEnd = [], compsOf = new Map();
      let qt = 0;
      for (let i0 = 0; i0 < n; i0++) {
        const L = labels[i0];
        if (!L || L > total || comp[i0] >= 0) continue;
        const k = compL.length;
        let qh = qt;
        cStart.push(qt);
        order[qt++] = i0; comp[i0] = k;
        while (qh < qt) {
          const u = order[qh++], x = u % w;
          if (x > 0 && labels[u - 1] === L && comp[u - 1] < 0) { comp[u - 1] = k; order[qt++] = u - 1; }
          if (x < w - 1 && labels[u + 1] === L && comp[u + 1] < 0) { comp[u + 1] = k; order[qt++] = u + 1; }
          if (u >= w && labels[u - w] === L && comp[u - w] < 0) { comp[u - w] = k; order[qt++] = u - w; }
          if (u + w < n && labels[u + w] === L && comp[u + w] < 0) { comp[u + w] = k; order[qt++] = u + w; }
        }
        cEnd.push(qt); compL.push(L);
        if (!compsOf.has(L)) compsOf.set(L, []);
        compsOf.get(L).push(k);
      }
      // (at least 2 pixels: the coarse grids of the big fields are 0.2-0.3 m)
      const gapPx = Math.max(2, (opts.apartGapM ?? 1.0) / pixel), otherPx = Math.max(2, (opts.apartOtherM ?? 1.0) / pixel);
      const R = Math.ceil(Math.max(gapPx, otherPx)) + 2;
      for (const [L, ks] of compsOf) {
        if (ks.length < 2) continue;
        // (the part under the crown's top; else the part nearest it)
        const tp = knots[L - 1];
        let own = -1;
        if (tp) {
          const X = Math.floor(tp[0] / pixel), Y = Math.floor(h - tp[1] / pixel);
          if (X >= 0 && Y >= 0 && X < w && Y < h && labels[Y * w + X] === L) own = comp[Y * w + X];
          if (own < 0) {
            let best = Infinity;
            for (const k of ks) for (let j = cStart[k]; j < cEnd[k]; j++) {
              const u = order[j], d2 = (u % w - X) ** 2 + (((u / w) | 0) - Y) ** 2;
              if (d2 < best) { best = d2; own = k; }
            }
          }
        }
        if (own < 0) own = ks.reduce((b, k) => (cEnd[k] - cStart[k] > cEnd[b] - cStart[b] ? k : b), ks[0]);
        // (a part standing on the tree's own planting place, within 0.5 m of
        // it, is kept too: a young pecan replanted there)
        const keepK = new Set([own]);
        let placeXY = null, droppedPx = 0, allPx = 0;
        for (const k of ks) allPx += cEnd[k] - cStart[k];
        if (pos[L - 1] && latticeInfo && phaseAt) {
          let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
          for (let it = 0; it < 2; it++) { const uu = pos[L - 1][0] + ph[0], vv = pos[L - 1][1] + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
          placeXY = xy;
          const X = xy[0] / pixel - 0.5, Y = h - xy[1] / pixel - 0.5, r2 = (0.5 / pixel) ** 2;
          let best = r2, kb = -1;
          for (const k of ks) for (let j = cStart[k]; j < cEnd[k]; j++) {
            const u = order[j], d2 = (u % w - X) ** 2 + (((u / w) | 0) - Y) ** 2;
            if (d2 <= best) { best = d2; kb = k; }
          }
          if (kb >= 0) keepK.add(kb);
        }
        for (const k of ks) {
          if (keepK.has(k)) continue;
          let x0 = w, y0 = h, x1 = -1, y1 = -1;
          for (let j = cStart[k]; j < cEnd[k]; j++) {
            const u = order[j], x = u % w, y = (u / w) | 0;
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
          }
          x0 = Math.max(0, x0 - R); y0 = Math.max(0, y0 - R); x1 = Math.min(w - 1, x1 + R); y1 = Math.min(h - 1, y1 + R);
          const ww = x1 - x0 + 1, wh = y1 - y0 + 1, win = new Uint8Array(ww * wh).fill(1);
          for (let j = cStart[k]; j < cEnd[k]; j++) { const u = order[j]; win[(((u / w) | 0) - y0) * ww + (u % w) - x0] = 0; }
          const d = edt(win, ww, wh);
          let keep = false;
          // (canopy between two crowns of its own row; a part apart from its
          // tree lying against a crown of the next row is out at the edge of
          // the row, in the alley - the grower: "out of row = bushes, never
          // count it")
          const sameRow = (l2) => opts.apartSameRow === false || l2 > total || !pos[l2 - 1] || !pos[L - 1] || pos[l2 - 1][1] === pos[L - 1][1];
          for (let yy = 0; yy < wh && !keep; yy++) for (let xx = 0; xx < ww; xx++) {
            const i = (yy + y0) * w + xx + x0, l2 = labels[i];
            if (!l2) continue;
            const dd = d[yy * ww + xx];
            if ((l2 === L && keepK.has(comp[i]) && dd <= gapPx) || (l2 !== L && dd <= otherPx && sameRow(l2))) { keep = true; break; }
          }
          if (keep) continue;
          for (let j = cStart[k]; j < cEnd[k]; j++) {
            const u = order[j];
            labels[u] = 0; mask[u] = 0;
            if (book) { book.area2[L]--; book.sumCX[L] -= u % w; book.sumCY[L] -= (u / w) | 0; }
          }
          apart.parts++;
          apart.m2 += (cEnd[k] - cStart[k]) * area;
          droppedPx += cEnd[k] - cStart[k];
          if (opts.debugApart) opts.debugApart({ L, t: L - 1, late: !!book, m2: (cEnd[k] - cStart[k]) * area, own_m2: (cEnd[own] - cStart[own]) * area, pos: pos[L - 1], top: tp, place: placeXY, x: (order[cStart[k]] % w) * pixel, y: (h - ((order[cStart[k]] / w) | 0)) * pixel });   // testing only
        }
        if (!droppedPx) continue;
        // (what is left is small: a young pecan standing on its own planting
        // place - its top within a quarter of the tree spacing of it, at
        // most 2 m - whose outline had run out over the grass beside it
        // (Peters R5 P12): it stays, as a young tree; anything else under
        // 2 m² is not shown, as any crown that small)
        const leftM2 = (allPx - droppedPx) * area;
        if (leftM2 < 2.0 && !young[L - 1]) {
          if (opts.youngLeftOnPlace !== false && placeXY && tp && leftM2 >= 0.25 && Math.hypot(tp[0] - placeXY[0], tp[1] - placeXY[1]) <= Math.min(2.0, 0.25 * len(a))) { young[L - 1] = 1; apart.young_left_on_their_place = (apart.young_left_on_their_place || 0) + 1; }
          else if (book) { aliveAll[L - 1] = 0; if (L - 1 < count) alive[L - 1] = 0; }
        }
      }
    };
    if (opts.apartParts !== false) dropApart(null);

    // Crown boxes and areas (after merges and splits).
    const area2 = new Float64Array(total + 1), box = Array.from({ length: total + 1 }, () => [Infinity, Infinity, -Infinity, -Infinity]);
    const sumCX = new Float64Array(total + 1), sumCY = new Float64Array(total + 1);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const l = labels[y * w + x];
      if (!l) continue;
      area2[l]++; sumCX[l] += x; sumCY[l] += y;
      const bb = box[l];
      if (x < bb[0]) bb[0] = x; if (y < bb[1]) bb[1] = y; if (x > bb[2]) bb[2] = x; if (y > bb[3]) bb[3] = y;
    }
    // Crowns below 2 m² are not shown, so they take no part in the colours
    // (young trees on their planting position excepted). A small crown on
    // its planting place that stands up in the height model (its own top 1 m
    // or more, not a piece hanging on a bigger crown) IS a young pecan
    // (Barber R2 P18: 4 m tall, cut out as a small piece): it is kept as one.
    // (the pixels of the others are settled before the lines are drawn)
    const smallPieceStands = (t) => {
      const L = t + 1, m2 = area2[L] * area, bb = box[L];
      if (!pos[t] || !(m2 >= 0.3) || !bb || !(bb[2] >= bb[0])) return false;
      let top = -Infinity, edge = 0, touch = 0;
      for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
        const u = y * w + x;
        if (labels[u] !== L) continue;
        let isEdge = false, isTouch = false;
        for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, y > 0 ? u - w : -1, y < h - 1 ? u + w : -1]) {
          if (v < 0) { isEdge = true; continue; }
          const m = labels[v];
          if (m !== L) { isEdge = true; if (m && aliveAll[m - 1]) isTouch = true; }
        }
        if (isEdge) edge++;
        if (isTouch) touch++;
        if (chm && Number.isFinite(chm[u]) && chm[u] > top) top = chm[u];
      }
      const stands = chm ? top >= (opts.settleTop ?? 1.0) : m2 >= 1.0;
      return stands && touch <= 0.25 * Math.max(1, edge);
    };
    // (a sapling the height model cannot see - flat in it - lying right on
    // a planting place: its middle within 0.2 tree spacings along the row
    // and 0.1 row spacings across from the dot, no more than 2.2 m across,
    // mostly leaves, not a scrap hanging on a bigger crown: also a young
    // pecan - the grower: "small pecan planted in row must be counted, no
    // mistake"; Barber R3 P26, R1 P12, R15 P96 were cut off as such scraps)
    // -> its planting place [p, q], or null
    const IcF = latticeInfo && phaseAt ? inv2(a, b) : null, rowSpF = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
    let flatOnDotKept = 0;
    const flatOnDot = (t) => {
      if (!IcF || opts.flatOnDot === false) return null;
      const L = t + 1, m2 = area2[L] * area, bb = box[L];
      if (!(m2 >= (opts.flatMin ?? 0.3)) || !(m2 < 2.0) || !bb || !(bb[2] >= bb[0])) return null;
      if (Math.max(bb[2] - bb[0] + 1, bb[3] - bb[1] + 1) * pixel > (opts.flatWide ?? 2.2)) return null;
      let k = 0, sx = 0, sy = 0, leaf = 0, edge = 0, touch = 0;
      for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
        const u = y * w + x;
        if (labels[u] !== L) continue;
        k++; sx += x; sy += y;
        if (!small || small[u]) leaf++;
        let isEdge = false, isTouch = false;
        for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, y > 0 ? u - w : -1, y < h - 1 ? u + w : -1]) {
          if (v < 0) { isEdge = true; continue; }
          const m = labels[v];
          if (m !== L) { isEdge = true; if (m && aliveAll[m - 1]) isTouch = true; }
        }
        if (isEdge) edge++;
        if (isTouch) touch++;
      }
      if (!k || leaf < 0.5 * k || touch > 0.25 * Math.max(1, edge)) return null;
      const xm = (sx / k + 0.5) * pixel, ym = (h - sy / k - 0.5) * pixel;
      let P, Q;
      if (pos[t]) [P, Q] = pos[t];
      else {
        const ph = phaseAt(xm, ym);
        P = Math.round(IcF[0][0] * xm + IcF[0][1] * ym - ph[0]);
        Q = Math.round(IcF[1][0] * xm + IcF[1][1] * ym - ph[1]);
      }
      const S = dotXY(P, Q), dx = xm - S[0], dy = ym - S[1];
      const along = Math.abs(dx * a[0] + dy * a[1]) / inRow, acrossM = Math.abs(-dx * a[1] + dy * a[0]) / inRow;
      if (along > (opts.flatAlong ?? 0.2) * inRow || acrossM > (opts.flatAcross ?? 0.1) * rowSpF) return null;
      return [P, Q];
    };
    let smallKeptYoung = 0;
    for (let t = 0; t < total; t++) {
      if (!(area2[t + 1] * area < 2.0) || young[t]) continue;
      if (aliveAll[t] && opts.settleSmall !== false && (smallPieceStands(t) || (pos[t] && flatOnDot(t)))) {
        young[t] = 1; inferred[t] = 0;
        if (t >= count && extra[t - count]) extra[t - count].young = true;
        smallKeptYoung++;
        continue;
      }
      aliveAll[t] = 0;
    }
    // A scrap of canopy along the edge of the image (the grower: "this is
    // not on the lines of the rows, remove it"): a small piece (under 0.3 of
    // the usual crown) lying mostly (45 % or more) within 1 m of the image
    // edge is the edge of a tree standing outside the image, or grass and
    // bush at the edge, not a pecan on its planting place.
    const edgeScraps = { crowns: 0, m2: 0 };
    if (opts.edgeScraps !== false) {
      const inImg = new Uint8Array(n);
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) inImg[y * w + x] = valid[y * w + x];
      const dE = edt(inImg, w, h), r1 = 1.0 / pixel, r0 = 0.25 / pixel;
      const nearE = new Int32Array(total + 1), touchE = new Uint8Array(total + 1);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (!l || l > total) continue; if (dE[i] <= r1) nearE[l]++; if (dE[i] <= r0) touchE[l] = 1; }
      const areasE = [];
      for (let t = 0; t < total; t++) if (aliveAll[t] && area2[t + 1]) areasE.push(area2[t + 1]);
      const medE = areasE.length ? percentile(areasE, 50) : 0;
      const goneE = new Uint8Array(total + 1);
      // (a piece hanging on the photo edge - a quarter of it within 1 m of
      // the edge, under 45 % of a usual crown - is a hedge, a bush or grass
      // at the field border, or a tree mostly outside the photo: not counted.
      // A small plant (under 5 m²) standing on its own planting dot, within
      // 1 m of it, stays: a young pecan at the end of its row.)
      const cxE = new Float64Array(total + 1), cyE = new Float64Array(total + 1), nE = new Int32Array(total + 1);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (!l || l > total || !touchE[l]) continue; cxE[l] += (i % w) + 0.5; cyE[l] += ((i / w) | 0) + 0.5; nE[l]++; }
      const onOwnDot = (t) => {
        const l = t + 1;
        if (!pos[t] || !latticeInfo || !phaseAt || !nE[l] || area2[l] * area >= 5) return false;
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const uu = pos[t][0] + ph[0], vv = pos[t][1] + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        return Math.hypot((cxE[l] / nE[l]) * pixel - xy[0], (h - cyE[l] / nE[l]) * pixel - xy[1]) <= 1.0;
      };
      // (where its middle stands against its planting place: across the row
      // and along it)
      const offPlace = (t) => {
        const l = t + 1;
        if (!latticeInfo || !phaseAt || !nE[l]) return null;
        const c = [(cxE[l] / nE[l]) * pixel, (h - cyE[l] / nE[l]) * pixel];
        let p, q;
        if (pos[t]) [p, q] = pos[t];
        else {
          const Ig = inv2(a, b), ph = phaseAt(c[0], c[1]);
          p = Math.round(Ig[0][0] * c[0] + Ig[0][1] * c[1] - ph[0]); q = Math.round(Ig[1][0] * c[0] + Ig[1][1] * c[1] - ph[1]);
        }
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        const la = len(a), ah = [a[0] / la, a[1] / la], dx = c[0] - xy[0], dy = c[1] - xy[1];
        return { along: dx * ah[0] + dy * ah[1], across: -dx * ah[1] + dy * ah[0] };
      };
      // (a piece cut out of a neighbour's crown only because a planting dot
      // lies under it, with that dot within 1.5 m of the photo edge, is the
      // rim of the neighbour's crown or the bushes at the field border: a
      // tree planted there would stand mostly outside the photo. The grower,
      // Folkert North R9 P21: "this is out of row, look like bushes, should
      // be removed". A tree at the end of its row cut by the photo edge has
      // its dot further in and stays.)
      edgeScraps.cut_pieces_with_their_dot_at_the_photo_edge = 0;
      for (let t = count; t < total; t++) {
        const l = t + 1, ex = extra[t - count];
        if (opts.edgeHidden === false || !aliveAll[t] || !area2[l] || !ex || !ex.hidden || !ex.spot) continue;
        const X = Math.floor(ex.spot[0] / pixel), Y = Math.floor(h - ex.spot[1] / pixel);
        const dS = X >= 0 && Y >= 0 && X < w && Y < h ? dE[Y * w + X] * pixel : 0;
        if (dS > (opts.edgeHiddenM ?? 1.5)) continue;
        if (opts.debugEdge) opts.debugEdge({ t, hiddenAtEdge: true, dot_from_edge_m: dS, m2: area2[l] * area, pos: pos[t] });   // testing only
        aliveAll[t] = 0;
        goneE[l] = 1;
        edgeScraps.crowns++;
        edgeScraps.cut_pieces_with_their_dot_at_the_photo_edge++;
        edgeScraps.m2 += area2[l] * area;
      }
      for (let t = 0; t < total; t++) {
        const l = t + 1;
        if (!aliveAll[t] || !area2[l] || !touchE[l]) continue;
        if (nearE[l] < (opts.edgeNearShare ?? 0.25) * area2[l] || area2[l] >= (opts.edgeSizeShare ?? 0.45) * medE) continue;
        // (the narrow band - nearly half of it within 1 m of the edge, under
        // 30 % of a usual crown - is always a scrap. Past it, a piece of a
        // tree cut by the photo edge stands on its row line; only a piece
        // off its row line (over 1 m across) or a small one (under 20 % of a
        // usual crown) over 1.75 m from its planting dot is edge vegetation.)
        const narrow = nearE[l] >= 0.45 * area2[l] && area2[l] < 0.3 * medE;
        if (!narrow) {
          if (onOwnDot(t)) continue;
          const o = offPlace(t);
          if (!o) continue;
          const offRow = Math.abs(o.across) > 1.0, between = area2[l] < 0.2 * medE && Math.hypot(o.along, o.across) > 1.75;
          if (opts.debugEdge) opts.debugEdge({ t, m2: area2[l] * area, near: nearE[l] / area2[l], size: area2[l] / medE, along: o.along, across: o.across, pos: pos[t], offRow, between });   // testing only
          if (!offRow && !between) continue;
        }
        aliveAll[t] = 0;
        if (t < count) alive[t] = 0;
        goneE[l] = 1;
        edgeScraps.crowns++;
        edgeScraps.m2 += area2[l] * area;
      }
      if (edgeScraps.crowns) {
        for (let i = 0; i < n; i++) if (goneE[labels[i]]) { labels[i] = 0; mask[i] = 0; }
        for (let l = 1; l <= total; l++) if (goneE[l]) area2[l] = 0;
      }
      edgeScraps.m2 = Math.round(edgeScraps.m2 * 10) / 10;
    }
    // The middle of each crown (centre of its outline): the diagonal lines
    // run through it. Where the centre falls outside the crown (a bent
    // shape), the treetop is used.
    const mids = knots.map((k, t) => {
      const l = t + 1;
      if (!area2[l]) return k;
      const cx = sumCX[l] / area2[l], cy = sumCY[l] / area2[l];
      const ci = Math.round(cx), ri = Math.round(cy);
      if (ci < 0 || ri < 0 || ci >= w || ri >= h || labels[ri * w + ci] !== l) return k;
      return [(cx + 0.5) * pixel, (h - cy - 0.5) * pixel];
    });

    // A last look at where each tree stands, now that every crown has its
    // final shape (hidden trees carved out of it, pieces joined): a crown
    // whose middle lies more than 0.6 of a step from its place toward an
    // EMPTY neighbouring place in its row (more than 0.5 when its top, over
    // the trunk, stands there too) takes that place, and that place's colour.
    let replacedLate = 0;
    if (latticeInfo && phaseAt && opts.replaceByCentre !== false) {
      const Ir = inv2(a, b);
      const takenL = new Set();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) takenL.add(pos[t][0] + "," + pos[t][1]);
      const movesL = [];
      for (let t = 0; t < count; t++) {
        if (!aliveAll[t] || !pos[t] || !area2[t + 1]) continue;
        const cxm = (sumCX[t + 1] / area2[t + 1] + 0.5) * pixel, cym = (h - sumCY[t + 1] / area2[t + 1] - 0.5) * pixel;
        const ph = phaseAt(cxm, cym);
        const fu = Ir[0][0] * cxm + Ir[0][1] * cym - ph[0], fv = Ir[1][0] * cxm + Ir[1][1] * cym - ph[1];
        const p = Math.round(fu), q = Math.round(fv);
        if (q !== pos[t][1] || Math.abs(p - pos[t][0]) !== 1) continue;
        const phT = phaseAt(pts[t][0], pts[t][1]);
        const fuT = Ir[0][0] * pts[t][0] + Ir[0][1] * pts[t][1] - phT[0];
        const off = Math.abs(fu - pos[t][0]);
        if (!(off >= 0.6 || (off > 0.5 && Math.round(fuT) === p))) continue;
        if (opts.dotSeeds !== false && dotCover(t + 1, pos[t][0], pos[t][1]) >= 0.5) { replaceKeptOnOwnDot++; continue; }
        movesL.push({ t, p, q, err: Math.abs(fu - p) });
      }
      movesL.sort((x, y) => x.err - y.err);
      for (const m of movesL) {
        const key = m.p + "," + m.q;
        if (takenL.has(key)) continue;
        takenL.delete(pos[m.t][0] + "," + pos[m.t][1]);
        takenL.add(key);
        pos[m.t] = [m.p, m.q];
        replacedLate++;
      }
    }

    // Not a pecan: the farmer's planting grid (the design spacing) says
    // where pecans stand. A crown that is on no planting place is left out
    // (not counted, not coloured, no label) when
    //  - it lies past the first or last planted row (woodline, hedge);
    //  - it is in the alley between rows (over a quarter of the row spacing
    //    off every row line) and is low for this field (top under half the
    //    pecans' usual height): a bush, weeds, grass, a machine;
    //  - it is small (under a quarter of a usual crown), stands alone in
    //    the alley (touching no crown): a volunteer bush, not a planted tree;
    //  - it touches the edge of the image and is low, or is far too high
    //    for a pecan (the elevation model is noisy at the edge), or lies
    //    past the ends of the rows.
    // A crown on a row line but off its place (a young tree replanted at its
    // own spacing, a tree planted a little off) is a pecan and is kept.
    let notPecan = null;
    // A pecan stands on the straight line of its row (the grower: "never
    // count the pecan which is not in the straight lines of the rows, the
    // pecan planted in grass or outside of the row, never count"). A crown
    // whose middle AND top both lie out in the grass (over a quarter of the
    // row spacing off its row line) does not stand on its planting place:
    // it is no pecan of that place (a crown leaning over the grass from a
    // tree on the row keeps its top on the line and stays).
    let standingInGrass = 0;
    if (latticeInfo && phaseAt && opts.offGridCheck !== false && opts.bareSoilRule !== false) {
      const Is = inv2(a, b);
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !pos[t] || !area2[t + 1] || !pts[t]) continue;
        const cx = (sumCX[t + 1] / area2[t + 1] + 0.5) * pixel, cy = (h - sumCY[t + 1] / area2[t + 1] - 0.5) * pixel;
        const ph = phaseAt(cx, cy);
        const dvM = Math.abs(Is[1][0] * cx + Is[1][1] * cy - ph[1] - pos[t][1]);
        if (dvM < 0.25) continue;
        const pT = phaseAt(pts[t][0], pts[t][1]);
        const dvT = Math.abs(Is[1][0] * pts[t][0] + Is[1][1] * pts[t][1] - pT[1] - pos[t][1]);
        if (dvT < 0.25) continue;
        // (its canopy over its own dot on the row line: it stands there)
        if (opts.dotSeeds !== false && dotCover(t + 1, pos[t][0], pos[t][1]) >= 0.5) continue;
        pos[t] = null;
        standingInGrass++;
      }
    }
    if (latticeInfo && phaseAt && opts.offGridCheck !== false) {
      const Iq = inv2(a, b);
      const offT = [];
      for (let t = 0; t < total; t++) if (aliveAll[t] && !pos[t] && area2[t + 1]) offT.push(t);
      if (offT.length) {
        const isOff = new Uint8Array(total + 1);
        for (const t of offT) isOff[t + 1] = 1;
        const topL = new Float32Array(total + 1), edgeL = new Uint8Array(total + 1), touchL = new Uint8Array(total + 1);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const i = y * w + x, l = labels[i];
          if (!l || l > total) continue;
          if (chm && Number.isFinite(chm[i]) && chm[i] > topL[l]) topL[l] = chm[i];
          if (!isOff[l]) continue;
          if (x < 2 || y < 2 || x >= w - 2 || y >= h - 2) { edgeL[l] = 1; continue; }
          for (const j of [i - 1, i + 1, i - w, i + w, i - 2, i + 2, i - 2 * w, i + 2 * w]) {
            if (!valid[j]) edgeL[l] = 1;
            const m = labels[j];
            if (m && m !== l) touchL[l] = 1;
          }
        }
        const tops = [], areas = [];
        for (let t = 0; t < count; t++) if (aliveAll[t] && pos[t] && area2[t + 1]) { areas.push(area2[t + 1] * area); if (chm) tops.push(topL[t + 1]); }
        const medTop = tops.length >= 10 ? percentile(tops, 50) : null, p99Top = tops.length >= 10 ? percentile(tops, 99) : null;
        const medArea = areas.length ? percentile(areas, 50) : 0;
        const spanQ = new Map();
        let qLo = Infinity, qHi = -Infinity;
        for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) {
          const [p, q] = pos[t], r = spanQ.get(q);
          spanQ.set(q, r ? [Math.min(r[0], p), Math.max(r[1], p)] : [p, p]);
          if (q < qLo) qLo = q;
          if (q > qHi) qHi = q;
        }
        notPecan = { past_the_planted_rows: 0, low_in_alley: 0, small_alone_in_alley: 0, at_image_edge: 0, pecan_usual_top_m: medTop, crowns_standing_in_the_grass: standingInGrass };
        const gone = new Uint8Array(total + 1);
        const inAlley = [], alleyUV = new Map(), besidePlace = [];
        // A crown on no planting place that covers the dot of an EMPTY place
        // of a planted row (half or more of the small circle around the dot)
        // is the tree of that place (the grower: "each dot means a pecan
        // canopy"), even when its canopy leans out over the alley - else it
        // was joined to the tree next to it as its branches (Barber R14 P39:
        // a grown tree on its dot, its canopy added to P38).
        const takenO = new Set();
        for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) takenO.add(pos[t][0] + "," + pos[t][1]);
        const rcO = Math.max(1.5 * pixel, 0.12 * inRow), rpO = Math.ceil(rcO / pixel);
        const coverO = (l, p, q) => {
          const S = dotXY(p, q), c0 = Math.floor(S[0] / pixel), r0 = h - 1 - Math.floor(S[1] / pixel);
          let tot = 0, cov = 0;
          for (let dy = -rpO; dy <= rpO; dy++) for (let dx = -rpO; dx <= rpO; dx++) {
            if ((dx * dx + dy * dy) * pixel * pixel > rcO * rcO) continue;
            const yy = r0 + dy, xx = c0 + dx;
            if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
            tot++;
            if (labels[yy * w + xx] === l) cov++;
          }
          return tot ? cov / tot : 0;
        };
        let offGridOnDot = 0;
        if (opts.offGridDot !== false) for (const t of offT) {
          const l = t + 1;
          if (young[t] || !(area2[l] * area >= 2.0)) continue;
          const cx = (sumCX[l] / area2[l] + 0.5) * pixel, cy = (h - sumCY[l] / area2[l] - 0.5) * pixel;
          const ph = phaseAt(cx, cy);
          const u = Iq[0][0] * cx + Iq[0][1] * cy - ph[0], v = Iq[1][0] * cx + Iq[1][1] * cy - ph[1];
          let best = null, bestC = 0.5;
          for (let q = Math.floor(v) - 1; q <= Math.ceil(v) + 1; q++) {
            const r = spanQ.get(q);
            if (!r) continue;
            for (let p = Math.floor(u) - 1; p <= Math.ceil(u) + 1; p++) {
              if (p < r[0] || p > r[1] || takenO.has(p + "," + q)) continue;
              const c = coverO(l, p, q);
              if (c >= bestC) { bestC = c; best = [p, q]; }
            }
          }
          if (!best) continue;
          if (opts.debugRun) opts.debugRun("dot", t, u, v, best, bestC);   // testing only
          pos[t] = best;
          takenO.add(best[0] + "," + best[1]);
          offGridOnDot++;
        }
        notPecan.crowns_on_no_place_given_the_empty_dot_they_cover = offGridOnDot;
        // A row planted shifted along by about half a spacing (Bennett's
        // young rows): its trees stand on the row line between the places of
        // the grid, each left on no place. A crown on the row line a quarter
        // to three quarters of a spacing off the places, within the planted
        // stretch of the rows beside, is the pecan of a place beside it (in a
        // run of them, the place before each; else the nearer free one), and
        // its line bends over to it (the grower: "all the pecan canopy the
        // diagonal will pass through it").
        let shiftedRowTrees = 0;
        if (opts.shiftedRowTrees !== false) {
          const candR = [];
          for (const t of offT) {
            const l = t + 1;
            if (pos[t] || !(area2[l] * area >= 0.5)) continue;
            const cx = (sumCX[l] / area2[l] + 0.5) * pixel, cy = (h - sumCY[l] / area2[l] - 0.5) * pixel;
            const ph = phaseAt(cx, cy);
            const u = Iq[0][0] * cx + Iq[0][1] * cy - ph[0], v = Iq[1][0] * cx + Iq[1][1] * cy - ph[1];
            const q = Math.round(v), f = u - Math.floor(u);
            if (Math.abs(v - q) > 0.2 || f < 0.25 || f > 0.75 || q < qLo || q > qHi) continue;
            let lo = Infinity, hi = -Infinity;
            for (let dq = -1; dq <= 1; dq++) { const r = spanQ.get(q + dq); if (r) { lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]); } }
            if (!(u >= lo - 1 && u <= hi + 1)) continue;
            candR.push({ t, u, q, f });
          }
          candR.sort((x, y) => x.u - y.u);
          // (a small piece - under 4 m2 - closer than 0.6 of a spacing to a
          // crown of its row is weeds or a bit of that crown, not a tree of
          // its own - Bennett R16 by P9; a grown crown is a tree, its middle
          // off to one side - Barber R10 P77)
          {
            const placedU = new Map();   // (row -> along-row places of the crowns on it)
            for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && area2[t + 1] > 0) {
              const l = t + 1, cx = (sumCX[l] / area2[l] + 0.5) * pixel, cy = (h - sumCY[l] / area2[l] - 0.5) * pixel, ph = phaseAt(cx, cy);
              const q = pos[t][1];
              if (!placedU.has(q)) placedU.set(q, []);
              placedU.get(q).push(Iq[0][0] * cx + Iq[0][1] * cy - ph[0]);
            }
            for (let i = candR.length - 1; i >= 0; i--) {
              const c = candR[i];
              if (area2[c.t + 1] * area < 4 && (placedU.get(c.q) || []).some((u) => Math.abs(u - c.u) < 0.6)) candR.splice(i, 1);
            }
          }
          // A run of trees of a shifted row of which some were given the
          // nearer place already (young trees, found on their own) can leave
          // one between with both places beside it taken (Bennett R22: young
          // trees at 83.5, 84.5, 85.5 given P84, -, P85). The run then takes
          // its places all one way (all the place before, or all the place
          // after), the way that moves fewest trees.
          let shiftedRunMoved = 0;
          if (opts.shiftedRun !== false && candR.length) {
            const ownerO = new Map();
            for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) ownerO.set(pos[t][0] + "," + pos[t][1], t);
            const uvT = (t) => {
              const l = t + 1, cx = (sumCX[l] / area2[l] + 0.5) * pixel, cy = (h - sumCY[l] / area2[l] - 0.5) * pixel, ph = phaseAt(cx, cy);
              return [Iq[0][0] * cx + Iq[0][1] * cy - ph[0], Iq[1][0] * cx + Iq[1][1] * cy - ph[1]];
            };
            const byQ = new Map();
            for (const c of candR) {
              if (!byQ.has(c.q)) byQ.set(c.q, []);
              byQ.get(c.q).push({ t: c.t, u: c.u, cand: true });
            }
            for (let t = 0; t < total; t++) {
              if (!aliveAll[t] || !pos[t] || !(area2[t + 1] > 0) || !byQ.has(pos[t][1])) continue;
              const [u, v] = uvT(t), q = pos[t][1], off = Math.abs(u - pos[t][0]);
              if (Math.abs(v - q) <= 0.2 && off >= 0.3 && off <= 0.7) byQ.get(q).push({ t, u, cand: false });
            }
            for (const [q, list] of byQ) {
              list.sort((x, y) => x.u - y.u);
              const runs = [];
              for (const m of list) {
                const r = runs[runs.length - 1];
                if (r && m.u - r[r.length - 1].u <= 1.5) r.push(m); else runs.push([m]);
              }
              for (const run of runs) {
                // (trees of a run stand a spacing apart: a piece closer than
                // 0.6 of it to the next is a bit of weeds or of a crown, not a
                // tree - Bennett R16 by P9)
                if (run.some((m, i) => i > 0 && m.u - run[i - 1].u < 0.6)) continue;
                if (run.length < 2 || !run.some((m) => m.cand && takenO.has(Math.floor(m.u) + "," + q) && takenO.has(Math.ceil(m.u) + "," + q))) continue;
                const inRun = new Set(run.map((m) => m.t));
                let pick = null;
                for (const way of [Math.floor, Math.ceil]) {
                  const tg = run.map((m) => way(m.u));
                  if (new Set(tg).size !== tg.length) continue;
                  if (tg.some((p) => { const o = ownerO.get(p + "," + q); return o !== undefined && !inRun.has(o); })) continue;
                  const moves = run.filter((m, i) => !m.cand && pos[m.t][0] !== tg[i]).length;
                  if (!pick || moves < pick.moves) pick = { tg, moves };
                }
                if (!pick) continue;
                for (const m of run) if (pos[m.t]) { takenO.delete(pos[m.t][0] + "," + q); ownerO.delete(pos[m.t][0] + "," + q); }
                run.forEach((m, i) => {
                  if (m.cand || pos[m.t][0] !== pick.tg[i]) shiftedRunMoved++;
                  if (opts.debugRun) opts.debugRun("run", m.t, m.u, q, pick.tg[i], m.cand);   // testing only
                  pos[m.t] = [pick.tg[i], q];
                  takenO.add(pick.tg[i] + "," + q);
                  ownerO.set(pick.tg[i] + "," + q, m.t);
                });
              }
            }
          }
          notPecan.shifted_row_runs_trees_given_their_places_one_way = shiftedRunMoved;
          for (const c of candR) {
            if (pos[c.t]) continue;   // (given with its run, above)
            // (a run of them: each the place before it, all alike; a single
            // one - a tree planted off its place, Bennett R18 between P18
            // and P19 - the nearer free place)
            const mates = candR.filter((o) => o !== c && o.q === c.q && Math.abs(o.u - c.u) <= 3.6 && Math.abs(o.f - c.f) <= 0.15).length;
            const tryP = mates >= 2 ? [Math.floor(c.u), Math.ceil(c.u)] : c.f <= 0.5 ? [Math.floor(c.u), Math.ceil(c.u)] : [Math.ceil(c.u), Math.floor(c.u)];
            for (const p of tryP) {
              if (takenO.has(p + "," + c.q)) continue;
              if (opts.debugRun) opts.debugRun("one", c.t, c.u, c.q, p, mates);   // testing only
              pos[c.t] = [p, c.q];
              takenO.add(p + "," + c.q);
              shiftedRowTrees++;
              break;
            }
          }
        }
        notPecan.trees_of_rows_planted_shifted_given_a_place = shiftedRowTrees;
        for (const t of offT) {
          const l = t + 1;
          if (pos[t]) continue;   // (given the dot it covers, above)
          const cx = (sumCX[l] / area2[l] + 0.5) * pixel, cy = (h - sumCY[l] / area2[l] - 0.5) * pixel;
          const ph = phaseAt(cx, cy);
          const u = Iq[0][0] * cx + Iq[0][1] * cy - ph[0], v = Iq[1][0] * cx + Iq[1][1] * cy - ph[1];
          const dv = Math.abs(v - Math.round(v));
          let lo = Infinity, hi = -Infinity;
          for (let dq = -1; dq <= 1; dq++) { const r = spanQ.get(Math.round(v) + dq); if (r) { lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]); } }
          const pastEnds = !(u >= lo - 0.5 && u <= hi + 0.5);
          const low = medTop !== null && topL[l] < 0.5 * medTop;
          const tooHigh = p99Top !== null && topL[l] > p99Top + 4;
          let why = null;
          if (v < qLo - 0.35 || v > qHi + 0.35) why = "past_the_planted_rows";
          else if (edgeL[l] && (low || tooHigh || pastEnds)) why = "at_image_edge";
          else if (dv >= 0.25 && low) why = "low_in_alley";
          else if (dv >= 0.3 && !touchL[l] && area2[l] * area < 0.25 * medArea) why = "small_alone_in_alley";
          if (!why && opts.bareSoilRule !== false && dv >= (opts.alleyShare ?? 0.25)) { inAlley.push(t); alleyUV.set(t, [u, v]); continue; }
          if (!why && opts.bareSoilRule !== false && !young[t]) { besidePlace.push(t); alleyUV.set(t, [u, v]); continue; }
          if (!why) continue;
          notPecan[why]++;
          gone[l] = 1;
          aliveAll[t] = 0;
          if (t < count) alive[t] = 0;
        }
        // The pecans stand on the bare-soil strips (the row lines); the grass
        // between the strips is the alley. A crown whose middle lies out in
        // the grass (over a quarter of the row spacing off every row line) is
        // no tree of its own: canopy touching a tree on the strip is that
        // tree's branches spreading over the grass and joins that tree (of
        // the trees it touches, the one whose planting place is nearest, so
        // the piece takes the colour of the line through it); canopy touching
        // no tree on a strip stands in the grass and is not a pecan.
        notPecan.joined_to_the_tree_on_its_strip = 0;
        notPecan.joined_m2 = 0;
        notPecan.alone_in_the_grass_alley = 0;
        notPecan.alone_in_the_grass_m2 = 0;
        notPecan.part_of_the_tree_at_its_place = 0;
        const into = new Int32Array(total + 1);
        if (opts.debugSnap) opts.debugSnap("4 before alley join", labels, w, h, pixel, (l) => [pos[l - 1], aliveAll[l - 1], young[l - 1]]);   // testing only
        if (inAlley.length || besidePlace.length) {
          const isA = new Uint8Array(total + 1);
          for (const t of inAlley) isA[t + 1] = 1;
          for (const t of besidePlace) isA[t + 1] = 1;
          const edges = new Map();
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const i = y * w + x, l = labels[i];
            if (!l || l > total || !isA[l]) continue;
            // (within 2 pixels: a cut between two crowns can leave a thin seam)
            for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1,
              x > 1 ? i - 2 : -1, x < w - 2 ? i + 2 : -1, y > 1 ? i - 2 * w : -1, y < h - 2 ? i + 2 * w : -1]) {
              if (j < 0) continue;
              const m = labels[j];
              if (!m || m === l || m > total || gone[m] || isA[m] || !aliveAll[m - 1] || !pos[m - 1]) continue;
              let e = edges.get(l);
              if (!e) edges.set(l, (e = new Map()));
              e.set(m, (e.get(m) || 0) + 1);
            }
          }
          const la = Math.hypot(a[0], a[1]), lb = Math.abs(a[0] * b[1] - a[1] * b[0]) / la;
          const placeA = new Map();
          for (let s = 0; s < total; s++) if (aliveAll[s] && pos[s] && !isA[s + 1] && !gone[s + 1]) placeA.set(pos[s][0] + "," + pos[s][1], s + 1);
          for (const t of inAlley) {
            const l = t + 1, e = edges.get(l), [u0, v0] = alleyUV.get(t);
            let best = 0, bd = Infinity, bn = 0;
            // only a tree of its own row (the row line nearest to it) that it
            // touches: the one whose planting place is nearest (a piece
            // touching no tree of its row stands in the grass: no pecan)
            const q0 = Math.round(v0);
            if (e) for (const [m, k] of e) {
              if (k < 3 || pos[m - 1][1] !== q0) continue;
              const pm = pos[m - 1], d = Math.hypot((u0 - pm[0]) * la, (v0 - pm[1]) * lb);
              if (d < bd - 1e-9 || (Math.abs(d - bd) < 1e-9 && k > bn)) { bd = d; bn = k; best = m; }
            }
            if (opts.debugAlley) opts.debugAlley({ t, xy: [(sumCX[l] / area2[l] + 0.5) * pixel, (h - sumCY[l] / area2[l] - 0.5) * pixel], uv: [u0, v0], m2: area2[l] * area, touch: e ? [...e].map(([m, k]) => [m, k, pos[m - 1], Math.hypot((u0 - pos[m - 1][0]) * la, (v0 - pos[m - 1][1]) * lb)]) : [], best });
            aliveAll[t] = 0;
            if (t < count) alive[t] = 0;
            if (best) {
              into[l] = best;
              notPecan.joined_to_the_tree_on_its_strip++;
              notPecan.joined_m2 += area2[l] * area;
              area2[best] += area2[l]; sumCX[best] += sumCX[l]; sumCY[best] += sumCY[l];
              const bb = box[best], ob = box[l];
              bb[0] = Math.min(bb[0], ob[0]); bb[1] = Math.min(bb[1], ob[1]); bb[2] = Math.max(bb[2], ob[2]); bb[3] = Math.max(bb[3], ob[3]);
            } else {
              gone[l] = 1;
              notPecan.alone_in_the_grass_alley++;
              notPecan.alone_in_the_grass_m2 += area2[l] * area;
            }
          }
          // A big crown on the row line off the planting places (not a young
          // tree), touching the tree of its nearest place, is a piece of that
          // tree split off it (two tops in one crown) and joins it.
          for (const t of besidePlace) {
            const l = t + 1, e = edges.get(l), [u0, v0] = alleyUV.get(t);
            const L = placeA.get(Math.round(u0) + "," + Math.round(v0));
            if (!L || !e || (e.get(L) || 0) < 3) continue;
            aliveAll[t] = 0;
            if (t < count) alive[t] = 0;
            into[l] = L;
            notPecan.part_of_the_tree_at_its_place++;
            area2[L] += area2[l]; sumCX[L] += sumCX[l]; sumCY[L] += sumCY[l];
            const bb = box[L], ob = box[l];
            bb[0] = Math.min(bb[0], ob[0]); bb[1] = Math.min(bb[1], ob[1]); bb[2] = Math.max(bb[2], ob[2]); bb[3] = Math.max(bb[3], ob[3]);
          }
          for (let i = 0; i < n; i++) { const l = labels[i]; if (l && into[l]) labels[i] = into[l]; }
          for (let l = 1; l <= total; l++) if (into[l]) area2[l] = 0;
          // (each tree keeps its middle on its strip: the diagonal goes on
          // through the tree, not out over the grass)
          notPecan.joined_m2 = Math.round(notPecan.joined_m2 * 10) / 10;
          notPecan.alone_in_the_grass_m2 = Math.round(notPecan.alone_in_the_grass_m2 * 10) / 10;
        }
        if (gone.some((g) => g)) {
          for (let i = 0; i < n; i++) if (gone[labels[i]]) { labels[i] = 0; mask[i] = 0; }
          for (let l = 1; l <= total; l++) if (gone[l]) area2[l] = 0;
        }
      }
    }
    if (opts.debugSnap) opts.debugSnap("5 after alley join", labels, w, h, pixel, (l) => [pos[l - 1], aliveAll[l - 1], young[l - 1]]);   // testing only
    if (opts.apartParts !== false) dropApart({ area2, sumCX, sumCY });
    apart.m2 = Math.round(apart.m2 * 10) / 10;
    if (opts.debugSnap) opts.debugSnap("6 after apart", labels, w, h, pixel, (l) => [pos[l - 1], aliveAll[l - 1], young[l - 1]]);   // testing only

    // A bush beside the tree (the grower, Folkert South R11 P9 and R12 P7:
    // "remove the bush", "out of row = bushes, never count it"). A piece of
    // a crown hanging on it by a neck under 1 m wide (or lying apart, within
    // 1 m of it) with open ground between it and the tree's top is no branch
    // of that tree when it lies out in the alley (its middle over 0.3 of the
    // row spacing off the row line, and farther out than the crown's body)
    // or is low (under half the height of the crown's body): it is a bush or
    // weeds beside the tree and is left out. (A piece lying apart that
    // touches another crown goes only past 1 m of open ground.)
    const bushSide = { pieces: 0, m2: 0 };
    if (opts.bushBeside !== false && latticeInfo && phaseAt) {
      const Iv = inv2(a, b);
      const offRow = (xm, ym, q) => { const ph = phaseAt(xm, ym); return Math.abs(Iv[1][0] * xm + Iv[1][1] * ym - ph[1] - q); };
      const rN = Math.max(2, (opts.bushNeckM ?? 0.5) / pixel), alleyS = opts.bushAlleyShare ?? 0.3, lowS = opts.bushLowShare ?? 0.5;
      const groundMin = Math.max(0.5, 2 * pixel), minPx = 0.5 / area, near1 = Math.max(2, 1.0 / pixel);
      // (planting places taken, and the planted stretch of every row)
      const occBush = new Set(), spanBush = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) {
        const [p, q] = pos[t], r = spanBush.get(q);
        occBush.add(p + "," + q);
        spanBush.set(q, r ? [Math.min(r[0], p), Math.max(r[1], p)] : [p, p]);
      }
      let freeSlot = count, freeTree = 0;
      const bx = new Int32Array((total + 1) * 4);
      for (let l = 1; l <= total; l++) { bx[l * 4] = w; bx[l * 4 + 1] = h; bx[l * 4 + 2] = -1; bx[l * 4 + 3] = -1; }
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const l = labels[y * w + x];
        if (!l || l > total) continue;
        const o = l * 4;
        if (x < bx[o]) bx[o] = x; if (y < bx[o + 1]) bx[o + 1] = y; if (x > bx[o + 2]) bx[o + 2] = x; if (y > bx[o + 3]) bx[o + 3] = y;
      }
      // (4-neighbour components of a 0/1 window)
      const compsW = (msk, ww, wh) => {
        const nn = ww * wh, cmp = new Int32Array(nn).fill(-1), stk = new Int32Array(nn), sz = [];
        for (let i0 = 0; i0 < nn; i0++) {
          if (!msk[i0] || cmp[i0] >= 0) continue;
          const k = sz.length;
          let sp = 0, s = 0;
          stk[sp++] = i0; cmp[i0] = k;
          while (sp) {
            const u = stk[--sp], ux = u % ww;
            s++;
            if (ux > 0 && msk[u - 1] && cmp[u - 1] < 0) { cmp[u - 1] = k; stk[sp++] = u - 1; }
            if (ux < ww - 1 && msk[u + 1] && cmp[u + 1] < 0) { cmp[u + 1] = k; stk[sp++] = u + 1; }
            if (u >= ww && msk[u - ww] && cmp[u - ww] < 0) { cmp[u - ww] = k; stk[sp++] = u - ww; }
            if (u + ww < nn && msk[u + ww] && cmp[u + ww] < 0) { cmp[u + ww] = k; stk[sp++] = u + ww; }
          }
          sz.push(s);
        }
        return { cmp, sz };
      };
      const biggest = (sz) => { let b = -1; for (let k = 0; k < sz.length; k++) if (b < 0 || sz[k] > sz[b]) b = k; return b; };
      const RW = Math.ceil(Math.max(rN, near1)) + 3;
      for (let L = 1; L <= total; L++) {
        const t = L - 1, tp = knots[t];
        if (!aliveAll[t] || !pos[t] || young[t] || !tp || bx[L * 4 + 2] < 0 || area2[L] * area < 5) continue;
        const x0 = Math.max(0, bx[L * 4] - RW), y0 = Math.max(0, bx[L * 4 + 1] - RW);
        const x1 = Math.min(w - 1, bx[L * 4 + 2] + RW), y1 = Math.min(h - 1, bx[L * 4 + 3] + RW);
        const ww = x1 - x0 + 1, wh = y1 - y0 + 1, nn = ww * wh;
        const m = new Uint8Array(nn);
        for (let yy = 0; yy < wh; yy++) for (let xx = 0; xx < ww; xx++) if (labels[(yy + y0) * w + xx + x0] === L) m[yy * ww + xx] = 1;
        const C = compsW(m, ww, wh);
        const TX = Math.floor(tp[0] / pixel) - x0, TY = Math.floor(h - tp[1] / pixel) - y0;
        const tIn = TX >= 0 && TY >= 0 && TX < ww && TY < wh;
        const own = tIn && m[TY * ww + TX] ? C.cmp[TY * ww + TX] : biggest(C.sz);
        if (own < 0) continue;
        // the body: the own part opened with a disk of radius rN
        const ownM = new Uint8Array(nn);
        for (let i = 0; i < nn; i++) if (C.cmp[i] === own) ownM[i] = 1;
        const dIn = edt(ownM, ww, wh), notE = new Uint8Array(nn);
        let anyE = false;
        for (let i = 0; i < nn; i++) { if (dIn[i] > rN) anyE = true; else notE[i] = 1; }
        if (!anyE) continue;
        const dE = edt(notE, ww, wh), opened = new Uint8Array(nn);
        for (let i = 0; i < nn; i++) if (ownM[i] && dE[i] <= rN) opened[i] = 1;
        const O = compsW(opened, ww, wh);
        const bodyK = tIn && opened[TY * ww + TX] ? O.cmp[TY * ww + TX] : biggest(O.sz);
        if (bodyK < 0) continue;
        const notB = new Uint8Array(nn).fill(1);
        for (let i = 0; i < nn; i++) if (O.cmp[i] === bodyK) notB[i] = 0;
        const dB = edt(notB, ww, wh);
        // pieces: lobes (own part past the grown-back body) and parts apart within 1 m
        const lobeM = new Uint8Array(nn);
        for (let i = 0; i < nn; i++) if (ownM[i] && dB[i] > rN) lobeM[i] = 1;
        const Lb = compsW(lobeM, ww, wh);
        const bits = [];
        for (let k = 0; k < Lb.sz.length; k++) if (Lb.sz[k] >= minPx) bits.push({ kind: "lobe", tag: k, arr: Lb.cmp });
        if (C.sz.length > 1) {
          const notOwn = new Uint8Array(nn);
          for (let i = 0; i < nn; i++) notOwn[i] = ownM[i] ? 0 : 1;
          const dO = edt(notOwn, ww, wh), nearK = new Uint8Array(C.sz.length);
          for (let i = 0; i < nn; i++) { const k = C.cmp[i]; if (k >= 0 && k !== own && dO[i] <= near1) nearK[k] = 1; }
          for (let k = 0; k < C.sz.length; k++) if (k !== own && nearK[k]) bits.push({ kind: "apart", tag: k, arr: C.cmp });
        }
        if (!bits.length) continue;
        let bX = 0, bY = 0, bN = 0;
        const bH = [];
        for (let i = 0; i < nn; i++) if (O.cmp[i] === bodyK) {
          bX += i % ww; bY += (i / ww) | 0; bN++;
          if (chm) { const v = chm[(((i / ww) | 0) + y0) * w + (i % ww) + x0]; if (Number.isFinite(v)) bH.push(v); }
        }
        const q = pos[t][1];
        const offB = offRow((bX / bN + x0 + 0.5) * pixel, (h - (bY / bN + y0) - 0.5) * pixel, q);
        const hB = bH.length ? percentile(bH, 50) : null;
        for (const pc of bits) {
          const P = [];
          for (let i = 0; i < nn; i++) if (pc.arr[i] === pc.tag) P.push(i);
          let sx = 0, sy = 0;
          const pH = [];
          for (const i of P) {
            sx += i % ww; sy += (i / ww) | 0;
            if (chm) { const v = chm[(((i / ww) | 0) + y0) * w + (i % ww) + x0]; if (Number.isFinite(v)) pH.push(v); }
          }
          const offP = offRow((sx / P.length + x0 + 0.5) * pixel, (h - (sy / P.length + y0) - 0.5) * pixel, q);
          const alley = offP >= alleyS && offP > offB;
          const low = hB !== null && pH.length > 0 && percentile(pH, 50) < lowS * hB;
          // (a part lying apart out to the side of the row - over 0.15 of
          // the row spacing off the row line and 0.1 farther out than the
          // crown's body - in the grass beside the strip: the grower, Folkert
          // South R8 P13, "not on the same line of row of other pecan")
          const side = pc.kind === "apart" && offP >= (opts.bushSideShare ?? 0.15) && offP >= offB + 0.1;
          if (!alley && !low && !side) continue;
          // open ground on the straight line from the piece to the top
          let nb = -1, nd = Infinity;
          for (const i of P) { const d2 = (i % ww - TX) ** 2 + (((i / ww) | 0) - TY) ** 2; if (d2 < nd) { nd = d2; nb = i; } }
          const sx0 = nb % ww, sy0 = (nb / ww) | 0, steps = Math.max(Math.abs(TX - sx0), Math.abs(TY - sy0)) + 1;
          let gnd = 0;
          for (let s = 0; s <= steps; s++) {
            const gx = Math.round(sx0 + ((TX - sx0) * s) / steps) + x0, gy = Math.round(sy0 + ((TY - sy0) * s) / steps) + y0;
            if (gx >= 0 && gy >= 0 && gx < w && gy < h && !labels[gy * w + gx]) gnd++;
          }
          const ground = (gnd * Math.sqrt(nd) * pixel) / steps;
          let other = false;
          if (pc.kind === "apart") {
            for (const i of P) {
              const gx = (i % ww) + x0, gy = ((i / ww) | 0) + y0;
              for (let dy = -2; dy <= 2 && !other; dy++) for (let dx = -2; dx <= 2; dx++) {
                const xx = gx + dx, yy = gy + dy;
                if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                const l2 = labels[yy * w + xx];
                if (l2 && l2 !== L) { other = true; break; }
              }
              if (other) break;
            }
          }
          const bush = pc.kind === "lobe" ? ground >= groundMin : !other || ((alley || low) && ground >= 1.0);
          if (opts.debugBush) opts.debugBush({ L, t, kind: pc.kind, m2: P.length * area, offP, offB, low, alley, side, ground, other, bush, x: (sx / P.length + x0) * pixel, y: (h - sy / P.length - y0) * pixel });   // testing only
          if (!bush) continue;
          // (a small plant standing on an EMPTY planting place of a planted
          // row - on the row line, within a quarter of the tree spacing of
          // the place - is no bush of this tree: it is the young pecan of
          // that place, Folkert South R6 P6; it takes a free crown number)
          let youngT = -1, yPlace = null;
          if (opts.youngFromBush !== false && P.length * area <= 4) {
            const cxm = (sx / P.length + x0 + 0.5) * pixel, cym = (h - (sy / P.length + y0) - 0.5) * pixel;
            const ph = phaseAt(cxm, cym);
            const uu = Iv[0][0] * cxm + Iv[0][1] * cym - ph[0], vv = Iv[1][0] * cxm + Iv[1][1] * cym - ph[1];
            const pp = Math.round(uu), qq = Math.round(vv), sp = spanBush.get(qq);
            if (Math.abs(vv - qq) <= 0.15 && sp && pp >= sp[0] && pp <= sp[1] && !occBush.has(pp + "," + qq)) {
              const d = dotXY(pp, qq);
              if (Math.hypot(d[0] - cxm, d[1] - cym) <= Math.min(2.0, 0.25 * len(a))) {
                // (a crown number left empty: an extra first, else a tree
                // that was merged into another one)
                while (freeSlot < total && (aliveAll[freeSlot] || area2[freeSlot + 1])) freeSlot++;
                if (freeSlot >= total) { while (freeTree < count && (aliveAll[freeTree] || alive[freeTree] || area2[freeTree + 1])) freeTree++; }
                if (freeSlot < total) { youngT = freeSlot++; yPlace = [pp, qq, cxm, cym]; }
                else if (freeTree < count) { youngT = freeTree++; yPlace = [pp, qq, cxm, cym]; }
              }
            }
          }
          if (youngT >= 0) {
            const Ly = youngT + 1, bb = [Infinity, Infinity, -Infinity, -Infinity];
            for (const i of P) {
              const gx = (i % ww) + x0, gy = ((i / ww) | 0) + y0, u = gy * w + gx;
              labels[u] = Ly;
              area2[L]--; sumCX[L] -= gx; sumCY[L] -= gy;
              area2[Ly]++; sumCX[Ly] += gx; sumCY[Ly] += gy;
              if (gx < bb[0]) bb[0] = gx; if (gy < bb[1]) bb[1] = gy; if (gx > bb[2]) bb[2] = gx; if (gy > bb[3]) bb[3] = gy;
            }
            box[Ly] = bb;
            const spot = [yPlace[2], yPlace[3]];
            pos[youngT] = [yPlace[0], yPlace[1]]; pts[youngT] = spot; knots[youngT] = spot;
            young[youngT] = 1; inferred[youngT] = 0; aliveAll[youngT] = 1;
            if (youngT >= count) extra[youngT - count] = { pos: pos[youngT], spot, size: P.length, young: true, standing: true, fromBush: true };
            else { alive[youngT] = 1; pieces[youngT] = 1; scores[youngT] = 0; }
            occBush.add(yPlace[0] + "," + yPlace[1]);
            bushSide.young_on_their_own_place = (bushSide.young_on_their_own_place || 0) + 1;
            pc.gone = true;
            continue;
          }
          for (const i of P) {
            const gx = (i % ww) + x0, gy = ((i / ww) | 0) + y0, u = gy * w + gx;
            labels[u] = 0; mask[u] = 0;
            area2[L]--; sumCX[L] -= gx; sumCY[L] -= gy;
          }
          bushSide.pieces++;
          bushSide.m2 += P.length * area;
          pc.gone = true;
        }
        // (a crumb of the crown left cut off by a bush taken away, under
        // 0.5 m², goes with it)
        if (bits.some((pc) => pc.gone && pc.kind === "lobe")) {
          const m2 = new Uint8Array(nn);
          for (let yy = 0; yy < wh; yy++) for (let xx = 0; xx < ww; xx++) if (labels[(yy + y0) * w + xx + x0] === L) m2[yy * ww + xx] = 1;
          const C2 = compsW(m2, ww, wh);
          let keepK = -1;
          for (let i = 0; i < nn && keepK < 0; i++) if (O.cmp[i] === bodyK && C2.cmp[i] >= 0) keepK = C2.cmp[i];
          for (let i = 0; i < nn; i++) {
            const k = C2.cmp[i];
            if (k < 0 || k === keepK || !ownM[i] || C2.sz[k] >= minPx) continue;
            const gx = (i % ww) + x0, gy = ((i / ww) | 0) + y0, u = gy * w + gx;
            labels[u] = 0; mask[u] = 0;
            area2[L]--; sumCX[L] -= gx; sumCY[L] -= gy;
            bushSide.m2 += area;
          }
        }
      }
      bushSide.m2 = Math.round(bushSide.m2 * 10) / 10;
    }

    // Every crown under 2 m² (the smallest a grown crown is listed at) is
    // settled here, before the lines: on its planting place and standing up
    // in the height model (its top 1 m or more) it is a young pecan (Barber
    // R2 P18: a young tree 4 m tall on its place, cut out as a small piece
    // and then left off the list, though its place was taken); anything
    // else that small is no tree, and goes (else its place shows taken and
    // a line bends to it, with no crown on the map).
    if (opts.debugSnap) opts.debugSnap("7 before settle", labels, w, h, pixel, (l) => [pos[l - 1], aliveAll[l - 1], young[l - 1]]);   // testing only
    let smallSettled = null;
    if (opts.settleSmall !== false) {
      smallSettled = { kept_young_early: smallKeptYoung, made_young: 0, dropped: 0, dropped_m2: 0, dead_pieces_given_to_the_crown_they_touch_m2: 0, dead_pieces_cleared_m2: 0 };
      // (the planting places taken by a crown)
      const takenS = new Set();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) takenS.add(pos[t][0] + "," + pos[t][1]);
      // (the span of each planted row: its first to its last grown tree)
      const spanF = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && !young[t] && area2[t + 1] * area >= 2.0) {
        const [p, q] = pos[t], r0 = spanF.get(q);
        spanF.set(q, r0 ? [Math.min(r0[0], p), Math.max(r0[1], p)] : [p, p]);
      }
      for (let t = 0; t < total; t++) {
        const L = t + 1, m2 = area2[L] * area;
        if (!(area2[L] > 0) || young[t] && aliveAll[t]) continue;
        if (aliveAll[t] && !(m2 < 2.0)) continue;
        // (a small crown, or a dead piece still on the map, standing on its
        // own empty planting place: a young pecan)
        let standsS = pos[t] && (aliveAll[t] || !takenS.has(pos[t][0] + "," + pos[t][1])) && m2 < 2.0 && smallPieceStands(t);
        if (!standsS && m2 < 2.0) {
          // (flat in the height model, right on its own empty place)
          const fp = flatOnDot(t), sp = fp && spanF.get(fp[1]);
          // (in a planted row, within its span of trees)
          if (fp && sp && fp[0] >= sp[0] - 1 && fp[0] <= sp[1] + 1 && (aliveAll[t] && pos[t] ? true : !takenS.has(fp[0] + "," + fp[1]))) {
            pos[t] = fp; standsS = true; flatOnDotKept++;
            if (opts.debugYoung) opts.debugYoung("flat", dotXY(fp[0], fp[1]), [(box[L][0] + box[L][2] + 1) / 2 * pixel, (h - (box[L][1] + box[L][3] + 1) / 2) * pixel], m2, true);   // testing only
          }
        }
        if (standsS) {
          young[t] = 1; inferred[t] = 0; aliveAll[t] = 1;
          if (t < count) alive[t] = 1;
          if (t >= count && extra[t - count]) { extra[t - count].young = true; extra[t - count].drop = false; }
          takenS.add(pos[t][0] + "," + pos[t][1]);
          smallSettled.made_young++;
          continue;
        }
        if (aliveAll[t]) { smallSettled.dropped++; smallSettled.dropped_m2 += m2; }
        aliveAll[t] = 0;
        if (t < count) alive[t] = 0;
        // its pixels: to the living crown it touches most (a scrap of that
        // crown), else off the map (no crown, no canopy)
        const bb = box[L], pix = [], touchN = new Map();
        if (bb && bb[2] >= bb[0]) for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
          const u = y * w + x;
          if (labels[u] !== L) continue;
          pix.push(u);
          for (const v of [x > 0 ? u - 1 : -1, x < w - 1 ? u + 1 : -1, y > 0 ? u - w : -1, y < h - 1 ? u + w : -1]) {
            if (v < 0) continue;
            const m = labels[v];
            if (m && m !== L && aliveAll[m - 1]) touchN.set(m, (touchN.get(m) || 0) + 1);
          }
        }
        let to = 0, best = 0;
        if (pix.length * area < 4) for (const [m, k] of touchN) if (k > best) { best = k; to = m; }
        for (const u of pix) {
          if (to) {
            labels[u] = to; area2[to]++;
            const x = u % w, y = (u / w) | 0, bt = box[to];
            if (x < bt[0]) bt[0] = x; if (y < bt[1]) bt[1] = y; if (x > bt[2]) bt[2] = x; if (y > bt[3]) bt[3] = y;
          } else { labels[u] = 0; mask[u] = 0; }
        }
        if (to) smallSettled.dead_pieces_given_to_the_crown_they_touch_m2 += pix.length * area;
        else smallSettled.dead_pieces_cleared_m2 += pix.length * area;
        area2[L] = 0;
      }
      smallSettled.of_them_flat_saplings_on_their_dot = flatOnDotKept;
      for (const k of ["dropped_m2", "dead_pieces_given_to_the_crown_they_touch_m2", "dead_pieces_cleared_m2"]) smallSettled[k] = Math.round(smallSettled[k] * 10) / 10;
    }

    // ---------------- diagonals
    await step("Drawing the EVEN / ODD diagonals …");
    const angle = (v) => ((Math.atan2(-v[1], v[0]) * 180) / Math.PI + 360) % 180;
    const gapTo = (deg) => { const g = Math.abs(deg - hint) % 180; return Math.min(g, 180 - g); };
    // The diagonal joins a tree to the next tree in the next row (true
    // diagonal, at about 63° to rows 40 ft apart with trees 20 ft apart),
    // or to the tree two places along in the next row ("oblique", about
    // 45°: the same trees are then removed in every row). Automatic: the
    // oblique lines where the rows run east-west (within 20°: there the
    // true diagonal looks nearly vertical on the map), else the true one.
    const diagOptions = (m) => [[[m * a[0] + b[0], m * a[1] + b[1]], [m, 1]], [[m * a[0] - b[0], m * a[1] - b[1]], [m, -1]]].sort((p, q) => gapTo(angle(p[0])) - gapTo(angle(q[0])));
    let diagStyle = opts.diagonalStyle || "auto";
    // Automatic: the pattern of an earlier thinning where there is one, else
    // the true diagonal (the trees straight across a row always differ).
    if (diagStyle === "auto") diagStyle = thinnedClass ? thinnedClass.style : "true";
    const options = diagOptions(diagStyle === "oblique" ? 2 : 1);
    const [vector, stepDir] = options[0];
    const stepM = len(vector);
    const pitch = Math.abs(a[0] * b[1] - a[1] * b[0]) / stepM;
    const dir = [vector[0] / stepM, vector[1] / stepM];
    let normal = [-dir[1], dir[0]];
    if (normal[0] < 0) normal = [-normal[0], -normal[1]];
    // A young tree stands on the planted strip of its row (the grower: "the
    // red one is out of row", "pecan which not planted on lines, please
    // never count"). Across the row at each small young crown the ground
    // shows the bare planted strip the trees stand on, the grass beside it
    // and, on an outside row, perhaps a sand road. A small "young" crown
    // standing outside the strip of its row line (in the grass verge, the
    // alley or by the road) is grass or a weed, not a pecan: left out. Where
    // the strip does not show clearly (weedy or grassed strips, canopy over
    // it) nothing is decided here.
    const youngOffStrip = { over_1m_off_the_line_checked: 0, dropped: 0, dropped_m2: 0, no_clear_strip: 0 };
    if (latticeInfo && phaseAt && opts.youngInStrip !== false) {
      const Ig = inv2(a, b), la = len(a), ah = [a[0] / la, a[1] / la], pv = [-ah[1], ah[0]];
      const spotAt = (p, q) => {
        let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
        for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
        return xy;
      };
      const exgOf = (i) => { const R = rgba[4 * i], G = rgba[4 * i + 1], B = rgba[4 * i + 2]; return (2 * G - R - B) / (R + G + B + 1); };
      const binW = 0.25, half = 6.0, nb = Math.round((2 * half) / binW), alongW = 2.5;
      const expect = ((2 * alongW) / pixel) * (binW / pixel);
      const maxM2 = opts.youngStripMaxM2 ?? 10, gapMax = 2, near0 = Math.round(1.5 / binW);
      const tot = new Int32Array(nb), bare = new Int32Array(nb), state = new Int8Array(nb);
      let droppedPx = 0;
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !young[t] || !pts[t] || !(area2[t + 1] * area < maxM2)) continue;
        // (its middle: the mean of its own pixels near its top)
        const Rc = Math.ceil(5.0 / pixel), tc = Math.floor(pts[t][0] / pixel), tr = h - 1 - Math.floor(pts[t][1] / pixel);
        let sxp = 0, syp = 0, np = 0;
        for (let yy = Math.max(0, tr - Rc); yy <= Math.min(h - 1, tr + Rc); yy++) for (let xx = Math.max(0, tc - Rc); xx <= Math.min(w - 1, tc + Rc); xx++) {
          if (labels[yy * w + xx] !== t + 1) continue;
          sxp += (xx + 0.5) * pixel; syp += (h - yy - 0.5) * pixel; np++;
        }
        if (!np) continue;
        const c = [sxp / np, syp / np];
        let spot;
        if (pos[t]) spot = spotAt(pos[t][0], pos[t][1]);
        else {
          const ph = phaseAt(c[0], c[1]);
          spot = spotAt(Math.round(Ig[0][0] * c[0] + Ig[0][1] * c[1] - ph[0]), Math.round(Ig[1][0] * c[0] + Ig[1][1] * c[1] - ph[1]));
        }
        if (!spot) continue;
        const uc = (c[0] - spot[0]) * ah[0] + (c[1] - spot[1]) * ah[1];
        const vc = (c[0] - spot[0]) * pv[0] + (c[1] - spot[1]) * pv[1];
        // (on its row line - within 1 m of it across the row - it stays)
        if (Math.abs(vc) <= (opts.youngLineTol ?? 1.0)) continue;
        // (the ground across the row: bare share in 0.25 m bands, 6 m to
        // either side of the row line, over 2.5 m either way along the row;
        // canopy is not ground and leaves its band unknown)
        tot.fill(0); bare.fill(0);
        const mx = spot[0] + uc * ah[0], my = spot[1] + uc * ah[1];
        const Rw = Math.ceil(Math.hypot(alongW, half) / pixel), mc = Math.floor(mx / pixel), mr = h - 1 - Math.floor(my / pixel);
        for (let yy = Math.max(0, mr - Rw); yy <= Math.min(h - 1, mr + Rw); yy++) for (let xx = Math.max(0, mc - Rw); xx <= Math.min(w - 1, mc + Rw); xx++) {
          const i = yy * w + xx;
          if (!valid[i] || labels[i]) continue;
          const dx = (xx + 0.5) * pixel - mx, dy = (h - yy - 0.5) * pixel - my;
          if (Math.abs(dx * ah[0] + dy * ah[1]) > alongW) continue;
          const v = dx * pv[0] + dy * pv[1];
          if (v <= -half || v >= half) continue;
          const k = Math.floor((v + half) / binW);
          tot[k]++;
          if (exgOf(i) < 0.06) bare[k]++;
        }
        for (let k = 0; k < nb; k++) state[k] = tot[k] < 0.25 * expect ? -1 : bare[k] >= 0.5 * tot[k] ? 1 : 0;
        youngOffStrip.over_1m_off_the_line_checked++;
        // (the strip: the bare bands on the row line, or the nearest within
        // 1.5 m of it, and on outward while bare or unknown; a weed clump of
        // up to half a metre inside the strip does not end it)
        const k0 = Math.floor(half / binW);
        let ks = -1;
        for (let d = 0; d <= near0 && ks < 0; d++) {
          if (k0 - d >= 0 && state[k0 - d] === 1) ks = k0 - d;
          else if (k0 + d < nb && state[k0 + d] === 1) ks = k0 + d;
        }
        if (ks < 0) { youngOffStrip.no_clear_strip++; continue; }
        const grow = (dir) => {
          let k = ks, last = ks;
          for (;;) {
            let j = k + dir, gap = 0;
            while (j >= 0 && j < nb && state[j] === 0 && gap < gapMax + 1) { gap++; j += dir; }
            if (j < 0 || j >= nb || gap > gapMax || state[j] === 0) return last;
            k = j; last = j;
          }
        };
        const kL = grow(-1), kR = grow(1);
        let bareBins = 0;
        for (let k = kL; k <= kR; k++) if (state[k] === 1) bareBins++;
        if (bareBins * binW < 1.5) { youngOffStrip.no_clear_strip++; continue; }
        const vL = kL * binW - half, vR = (kR + 1) * binW - half;
        if (vc >= vL - 0.3 && vc <= vR + 0.3) continue;
        // (and it stands in grass: at least half of the ground bands within
        // 0.75 m of it across the row are grass, not bare - a young tree on
        // bare ground past a weed clump in a wide strip stays)
        {
          const kc = Math.floor((vc + half) / binW);
          let known = 0, grassB = 0;
          for (let j = Math.max(0, kc - 3); j <= Math.min(nb - 1, kc + 3); j++) if (state[j] >= 0) { known++; if (state[j] === 0) grassB++; }
          if (!(known >= 3 && grassB >= 0.5 * known)) continue;
        }
        if (opts.debugYoungDot) opts.debugYoungDot({ t, top: c, spot, dmin: vc < vL ? vc - vL : vc - vR, m2: area2[t + 1] * area, strip: [vL, vR], vc });   // testing only
        aliveAll[t] = 0; alive[t] = 0; youngOffStrip.dropped++;
        for (let i = 0; i < n; i++) if (labels[i] === t + 1) { labels[i] = 0; mask[i] = 0; droppedPx++; }
        area2[t + 1] = 0;
      }
      youngOffStrip.dropped_m2 = Math.round(droppedPx * area * 10) / 10;
    }

    // Numbering from the planting grid (D01 / D02 stay at the same corner).
    // Each crown's diagonal comes from its PLANTING POSITION (row, place in
    // the row): a diagonal runs on through a place where a tree is missing
    // or was not seen, so a gap never shifts it, and the trees straight
    // across a row always have opposite colours (growers' rule). Two trees
    // either side of one missing tree therefore have the same colour.
    // (opts.alternateRows: true restores the old rule that moved whole runs
    // of trees across gaps so that the colours alternate tree by tree.)
    const latticeMode = opts.alternateRows !== true;
    const baseIndex = pos.map((p) => (p ? p[0] * stepDir[1] - p[1] * stepDir[0] : null));
    const alt = latticeMode
      ? { shifted: pos, moved: new Uint8Array(total), extraSteps: 0 }
      : alternateAlongRows(pos, aliveAll, stepDir, opts.coordinateMoves !== false);
    const index = alt.shifted.map((p) => (p ? p[0] * stepDir[1] - p[1] * stepDir[0] : null));
    // Crowns off the planting grid (a young tree replanted beside the place,
    // a tree planted a little off): the planting place nearest to each, as
    // the placed trees around it see it. Found before the numbering, so the
    // diagonals of those places are numbered too.
    const offPos = new Map();
    if (latticeMode) {
      const Ig = inv2(a, b), rowSp0 = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
      const placedT = [];
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) placedT.push(t);
      const cellG = 2 * Math.max(inRow, rowSp0), bucketsG = new Map();
      for (const s of placedT) {
        const k = Math.floor(pts[s][0] / cellG) + "," + Math.floor(pts[s][1] / cellG);
        if (!bucketsG.has(k)) bucketsG.set(k, []);
        bucketsG.get(k).push(s);
      }
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || pos[t]) continue;
        const bx = Math.floor(pts[t][0] / cellG), by = Math.floor(pts[t][1] / cellG);
        const near = [];
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const s of bucketsG.get((bx + dx) + "," + (by + dy)) || []) {
          near.push([Math.hypot(pts[s][0] - pts[t][0], pts[s][1] - pts[t][1]), s]);
        }
        if (!near.length) continue;
        near.sort((p, q) => p[0] - q[0]);
        const ps = [], qs = [];
        for (const [, s] of near.slice(0, 6)) {
          const ex = pts[t][0] - pts[s][0], ey = pts[t][1] - pts[s][1];
          ps.push(pos[s][0] + Ig[0][0] * ex + Ig[0][1] * ey);
          qs.push(pos[s][1] + Ig[1][0] * ex + Ig[1][1] * ey);
        }
        offPos.set(t, [Math.round(percentile(ps, 50)), Math.round(percentile(qs, 50))]);
      }
    }
    const offKeys = [...offPos.values()].map(([p, q]) => p * stepDir[1] - q * stepDir[0]);
    const keys = [...new Set(baseIndex.filter((k, t) => k !== null && aliveAll[t]))].sort((p, q) => p - q);
    const offset = (t) => pts[t][0] * normal[0] + pts[t][1] * normal[1];
    // D01 = outermost diagonal on the side the normal points to.
    const meanOff = keys.map((k) => { let s = 0, c = 0; baseIndex.forEach((kk, t) => { if (kk === k && aliveAll[t]) { s += offset(t); c++; } }); return s / c; });
    let trend = 1;
    if (keys.length >= 2) {
      const mk = keys.reduce((s, k) => s + k, 0) / keys.length, mo = meanOff.reduce((s, o) => s + o, 0) / keys.length;
      trend = keys.reduce((s, k, i) => s + (k - mk) * (meanOff[i] - mo), 0);
    }
    const sign = trend > 0 ? 1 : -1;
    // (with only some rows analysed, the numbering covers the whole field:
    // the diagonals go on through the rows left out)
    const keysAll = [...new Set(keys.concat(fullPlaces ? fullPlaces.map(([p, q]) => p * stepDir[1] - q * stepDir[0]) : [], offKeys))].sort((p, q) => p - q);
    const first = sign > 0 ? keysAll[keysAll.length - 1] : keysAll[0];
    const numberOf = (k) => (first - k) * sign + 1;
    const diagonal = new Int32Array(total);
    for (let t = 0; t < total; t++) diagonal[t] = index[t] !== null ? numberOf(index[t]) : 0;

    // Grid frame: u along rows, v across rows.
    const rowHat = [a[0] / inRow, a[1] / inRow];
    let across = [-rowHat[1], rowHat[0]];
    if (across[0] * b[0] + across[1] * b[1] < 0) across = [-across[0], -across[1]];
    const rowSpacing = Math.abs(a[0] * b[1] - a[1] * b[0]) / inRow;
    const slope = (vector[0] * rowHat[0] + vector[1] * rowHat[1]) / (vector[0] * across[0] + vector[1] * across[1]);
    const U = (p) => p[0] * rowHat[0] + p[1] * rowHat[1];
    const V = (p) => p[0] * across[0] + p[1] * across[1];
    const toXY = (u, v) => [u * rowHat[0] + v * across[0], u * rowHat[1] + v * across[1]];
    const labelAt = (x, y) => {
      const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
      return c < 0 || r < 0 || c >= w || r >= h ? -1 : labels[r * w + c];
    };
    const validAt = (x, y) => {
      const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
      return c >= 0 && r >= 0 && c < w && r < h && valid[r * w + c] === 1;
    };
    // Where the diagonal lines run: the whole field, also the rows left out
    // of the analysis (only the chosen rows are coloured and counted; the
    // lines go on to the edge of the field).
    const lineField = validField || valid;
    const lineFieldAt = (x, y) => {
      const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
      return c >= 0 && r >= 0 && c < w && r < h && lineField[r * w + c] === 1;
    };
    // a planting place from the planting grid of the whole field (in rows
    // whose trees were left out of the analysis)
    const spotOnGrid = (p, q) => {
      let ph = [latticeInfo[0].phase, latticeInfo[1].phase], xy = null;
      for (let it = 0; it < 2; it++) { const uu = p + ph[0], vv = q + ph[1]; xy = [uu * a[0] + vv * b[0], uu * a[1] + vv * b[1]]; ph = phaseAt(xy[0], xy[1]); }
      return xy;
    };
    const diagOfLabel = new Int32Array(total + 1);
    for (let t = 0; t < total; t++) if (aliveAll[t]) diagOfLabel[t + 1] = diagonal[t];
    // How deep (pixels) a point lies inside the canopy of each colour: a
    // line crossing the other colour keeps to the crown edges.
    const edgeTol = opts.edgeTolerance ?? 0.25;
    const depthIn = [0, 1].map((f) => {
      const m2 = new Uint8Array(n);
      for (let i = 0; i < n; i++) { const l = labels[i]; m2[i] = l > 0 && diagOfLabel[l] !== 0 && Math.abs(diagOfLabel[l]) % 2 === f ? 1 : 0; }
      return edt(m2, w, h);
    });

    const extent = (t) => {
      const u = U(mids[t]), v = V(mids[t]);
      let lo = v, hi = v;
      for (let s = pixel / 2; s < 2 * rowSpacing; s += pixel / 2) { const [x, y] = toXY(u, v - s); if (labelAt(x, y) !== t + 1) break; lo = v - s; }
      for (let s = pixel / 2; s < 2 * rowSpacing; s += pixel / 2) { const [x, y] = toXY(u, v + s); if (labelAt(x, y) !== t + 1) break; hi = v + s; }
      return [lo, hi];
    };
    const ease = (t) => { t = Math.max(0, Math.min(1, t)); return t ** 4 * (35 + t * (-84 + t * (70 - 20 * t))); };

    const crossingFor = (number) => (uGuess, v) => {
      const half = 0.35 * rowSpacing, reach = 0.7 * inRow;
      let best = null, bestU = uGuess;
      for (let u = uGuess - reach; u <= uGuess + reach + 1e-9; u += 0.15) {
        let other = 0;
        for (let s = -half; s <= half; s += pixel) {
          const [x, y] = toXY(u, v + s);
          const l = labelAt(x, y);
          if (l > 0 && diagOfLabel[l] !== number) other++;
        }
        // least canopy of the other colour, but each metre sideways counts
        // too (else neighbouring lines all crowd into the same gap)
        const cost = other * pixel + (opts.crossPenalty ?? 0.5) * Math.abs(u - uGuess);
        if (!best || cost < best[0] - 1e-9) { best = [cost]; bestU = u; }
      }
      return bestU;
    };

    function wavy(number, members, ext, crossing, separate) {
      const groups = [];
      for (const t of members.slice().sort((p, q) => V(mids[p]) - V(mids[q]))) {
        const [lo, hi] = ext.get(t);
        const last = groups[groups.length - 1];
        if (last && !separate.has(t) && !last.members.some((m) => separate.has(m)) && lo <= last.hi && Math.abs(V(mids[t]) - last.v) < 0.3 * rowSpacing) {
          last.members.push(t);
          last.u = last.members.reduce((s, m) => s + U(mids[m]), 0) / last.members.length;
          last.v = last.members.reduce((s, m) => s + V(mids[m]), 0) / last.members.length;
          last.lo = Math.min(last.lo, lo); last.hi = Math.max(last.hi, hi);
        } else groups.push({ members: [t], u: U(mids[t]), v: V(mids[t]), lo, hi });
      }
      let ks = [groups[0]];
      for (const g of groups.slice(1)) {
        const prev = ks[ks.length - 1];
        const missing = Math.round((g.v - prev.v) / rowSpacing) - 1;
        for (let q = 1; q <= missing; q++) {
          const f = q / (missing + 1);
          const v = prev.v + f * (g.v - prev.v);
          let u = prev.u + f * (g.u - prev.u);
          // A row without a tree of this line: it crosses that row halfway
          // between the lines beside it (where they go through their trees),
          // so it is not squeezed against a neighbour.
          if (opts.spreadFree !== false) {
            const lo = treeU(number - 1, v), hi = treeU(number + 1, v);
            if (lo !== null && hi !== null) u = (lo + hi) / 2;
            else if (lo !== null || hi !== null) {
              const nb = lo !== null ? lo : hi;
              if (Math.abs(u - nb) < 0.5 * inRow) u = nb + (u >= nb ? 1 : -1) * 0.5 * inRow;
            }
          }
          ks.push({ u: crossing(u, v), v });
        }
        ks.push(g);
      }
      const gap = 0.45 * rowSpacing;
      const clusters = [[ks[0]]];
      for (const k of ks.slice(1)) {
        const c = clusters[clusters.length - 1];
        if (k.v - c[c.length - 1].v < gap) c.push(k); else clusters.push([k]);
      }
      ks = [];
      for (let c of clusters) {
        if (c.length > 1) {
          const mid = c.reduce((s, k) => s + k.v, 0) / c.length;
          c = c.slice().sort((p, q) => (p.u - q.u) * (slope >= 0 ? 1 : -1)).map((k, i, all) => {
            let v = mid - gap / 2 + (gap * i) / (all.length - 1);
            // a small crown (young tree): the line passes it inside the crown
            if (k.members && k.hi - k.lo < 2.5) v = Math.min(k.hi, Math.max(k.lo, v));
            return { ...k, v };
          });
        }
        ks.push(...c);
      }
      const begin = Math.min(Math.min(...groups.map((g) => g.lo)), ks[0].v) - 1.5;
      const end = Math.max(Math.max(...groups.map((g) => g.hi)), ks[ks.length - 1].v) + 1.5;
      const uk = ks.map((k) => k.u), vk = ks.map((k) => k.v);
      for (let q = 1; q < vk.length; q++) vk[q] = Math.max(vk[q], vk[q - 1] + 0.05);
      // A line goes through the middle of each of its crowns: each knot may
      // slide along the row only a little around the crown's centre (in a
      // row without a tree of this line: inside the open gap there), and the
      // knots are then drawn as straight along the diagonal as those bands
      // allow (iterated smoothing, kept in the band).
      if (opts.straightLines !== false && vk.length >= 2) {
        const otherFam = (l) => l > 0 && diagOfLabel[l] !== 0 && Math.abs(diagOfLabel[l]) % 2 !== Math.abs(number) % 2;
        const chord = (u0, v0, inside) => {
          let lo = u0, hi = u0;
          for (let s = pixel / 2; s <= inRow; s += pixel / 2) { const [x, y] = toXY(u0 - s, v0); if (!inside(labelAt(x, y))) break; lo = u0 - s; }
          for (let s = pixel / 2; s <= inRow; s += pixel / 2) { const [x, y] = toXY(u0 + s, v0); if (!inside(labelAt(x, y))) break; hi = u0 + s; }
          return [lo, hi];
        };
        const bandLo = [], bandHi = [];
        ks.forEach((k, q) => {
          let lo, hi;
          if (k.members) {
            const own = new Set(k.members.map((t) => t + 1));
            // through the middle of the crown: at most 0.6 m (or 15 % of the
            // crown's width) from its centre
            [lo, hi] = chord(uk[q], vk[q], (l) => own.has(l));
            const half = Math.min(opts.centreBand ?? 0.6, 0.15 * (hi - lo));
            lo = uk[q] - half; hi = uk[q] + half;
          } else {
            [lo, hi] = chord(uk[q], vk[q], (l) => !otherFam(l));
            const cut = 0.2 * (hi - lo);
            lo = Math.max(uk[q] - 0.5 * inRow, Math.min(uk[q], lo + cut)); hi = Math.min(uk[q] + 0.5 * inRow, Math.max(uk[q], hi - cut));
          }
          bandLo.push(lo - slope * vk[q]); bandHi.push(hi - slope * vk[q]);
        });
        const sig = (opts.straightSigma ?? 1.0) * rowSpacing, nk0 = vk.length;
        let r = vk.map((v, q) => uk[q] - slope * v);
        const nbr = vk.map((v) => { const list = []; for (let j = 0; j < nk0; j++) { const dv = vk[j] - v; if (Math.abs(dv) <= 3 * sig) list.push([j, Math.exp(-0.5 * (dv / sig) ** 2)]); } return list; });
        for (let it = 0; it < (opts.straightIters ?? 120); it++) {
          const nr = r.map((_, q) => { let s = 0, ws = 0; for (const [j, wj] of nbr[q]) { s += wj * r[j]; ws += wj; } return s / ws; });
          r = nr.map((x, q) => Math.min(bandHi[q], Math.max(bandLo[q], x)));
        }
        for (let q = 0; q < nk0; q++) uk[q] = r[q] + slope * vk[q];
      }
      // Past its first and last crown the line runs on in the direction of
      // the diagonal itself (after a smooth bend inside the crown), so it
      // ends, and its arrow points, along the diagonal.
      const tail = (s, length) => { const s0 = Math.min(1.5, 0.5 * length); return s <= s0 ? (s * s) / (2 * s0) : s - s0 / 2; };
      // ... and on to the edge of the field (not ending in the middle)
      const toEdgeAlong = (u0, v0, dir) => {
        let d = 0;
        for (let s = 0.5; s < 2000; s += 0.5) {
          const [x, y] = toXY(u0 + dir * slope * s, v0 + dir * s);
          if (!validAt(x, y)) break;
          d = s;
        }
        return d + 0.5;
      };
      const lenB = Math.max(vk[0] - begin, toEdgeAlong(uk[0], vk[0], -1));
      const lenE = Math.max(end - vk[vk.length - 1], toEdgeAlong(uk[uk.length - 1], vk[vk.length - 1], 1));
      const line = [];
      // Clean diagonal: a smooth curve through the line's trees (no S-bend
      // at every tree), straight along the diagonal where the trees are,
      // and straight on along the diagonal past its end trees.
      const nk = vk.length, sec = [], tan = new Array(nk);
      for (let k = 0; k < nk - 1; k++) sec.push((uk[k + 1] - uk[k]) / (vk[k + 1] - vk[k]));
      for (let k = 0; k < nk; k++) {
        if (k === 0 || k === nk - 1) { tan[k] = slope; continue; }
        const s0 = sec[k - 1], s1 = sec[k];
        if (s0 * s1 <= 0) { tan[k] = 0; continue; }
        tan[k] = (s0 + s1) / 2;
        const lim = 3 * Math.min(Math.abs(s0), Math.abs(s1));                 // no overshoot
        if (Math.abs(tan[k]) > lim) tan[k] = Math.sign(tan[k]) * lim;
      }
      const curve = (q) => (v) => {
        const v0 = vk[q], v1 = vk[q + 1], H = v1 - v0, t = Math.max(0, Math.min(1, (v - v0) / H));
        const t2 = t * t, t3 = t2 * t;
        return (2 * t3 - 3 * t2 + 1) * uk[q] + (t3 - 2 * t2 + t) * H * tan[q] + (-2 * t3 + 3 * t2) * uk[q + 1] + (t3 - t2) * H * tan[q + 1];
      };
      const nb = Math.max(3, Math.ceil(lenB / 0.25));
      for (let s = 0; s < nb; s++) { const d = lenB * (1 - s / nb); line.push([uk[0] - slope * d, vk[0] - d]); }
      line.push([uk[0], vk[0]]);
      for (let q = 0; q < nk - 1; q++) {
        const cq = curve(q);
        const seg = opts.avoidOther === false ? null : route(number, uk[q], vk[q], uk[q + 1], vk[q + 1], cq);
        if (seg) { line.push(...seg); continue; }
        const v0 = vk[q], v1 = vk[q + 1];
        const steps = Math.max(3, Math.ceil((v1 - v0) / 0.25));
        for (let s = 1; s <= steps; s++) {
          const v = v0 + ((v1 - v0) * s) / steps;
          line.push([cq(v), v]);
        }
      }
      const ne = Math.max(3, Math.ceil(lenE / 0.25)), uL = uk[uk.length - 1], vL = vk[vk.length - 1];
      for (let s = 1; s <= ne; s++) { const d = (lenE * s) / ne; line.push([uL + slope * d, vL + d]); }
      void tail;
      // where the line must pass through its own crowns (for the last step)
      line.knots = ks.map((k, q) => (k.members ? [uk[q], vk[q], k.hi - k.lo < 2.5] : null)).filter(Boolean);
      return line;
    }

    // From one knot of a line to the next: the path that runs least over
    // canopy of the other colour (dynamic programming over the steps across
    // the rows, sideways moves cost a little, and it stays near the usual
    // smooth wave where nothing is in the way). null: too short to route.
    function route(number, u0, v0, u1, v1, curveFn) {
      const dv = 0.25, du = 0.25;
      const n = Math.round((v1 - v0) / dv);
      if (n < 4 || Math.abs(u1 - u0) > 2 * du * n) return null;
      const uLo = Math.min(u0, u1) - 0.75 * inRow, m = Math.ceil((Math.max(u0, u1) + 0.75 * inRow - uLo) / du) + 1;
      const fam2 = Math.abs(number) % 2, depthOther = depthIn[1 - fam2];
      const ideal = curveFn || ((v) => u0 + (u1 - u0) * ease((v - v0) / (v1 - v0)));
      // the clean curve itself when it keeps off the other colour
      let blocked = false;
      for (let i = 1; i < n && !blocked; i++) {
        const v = v0 + ((v1 - v0) * i) / n, [x, y] = toXY(ideal(v), v);
        const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
        if (c >= 0 && r >= 0 && c < w && r < h && depthOther[r * w + c] * pixel > edgeTol) blocked = true;
      }
      if (!blocked) return null;
      const cost = new Float64Array((n + 1) * m).fill(Infinity), back = new Int16Array((n + 1) * m);
      const j0 = Math.round((u0 - uLo) / du), j1 = Math.round((u1 - uLo) / du);
      cost[j0] = 0;
      for (let i = 1; i <= n; i++) {
        const v = v0 + ((v1 - v0) * i) / n;
        const uEase = ideal(v);
        for (let j = 0; j < m; j++) {
          const u = uLo + j * du;
          const [x, y] = toXY(u, v);
          const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
          const dIn = c < 0 || r < 0 || c >= w || r >= h ? 0 : depthOther[r * w + c] * pixel - edgeTol;  // metres beyond the tolerated edge
          const here = (dIn > 0 ? 10 + 20 * dIn : 0) + 0.3 * Math.abs(u - uEase);
          let best = Infinity, arg = 0;
          for (let k = Math.max(0, j - 2); k <= Math.min(m - 1, j + 2); k++) {
            const c = cost[(i - 1) * m + k] + 0.5 * ((j - k) * du) ** 2;
            if (c < best) { best = c; arg = k; }
          }
          cost[i * m + j] = best + here;
          back[i * m + j] = arg;
        }
      }
      if (!Number.isFinite(cost[n * m + j1])) return null;
      const us = new Float64Array(n + 1);
      for (let i = n, j = j1; i >= 0; i--) { us[i] = uLo + j * du; j = back[i * m + j]; }
      us[0] = u0; us[n] = u1;
      // light smoothing (ends fixed)
      const sm = Float64Array.from(us);
      for (let i = 1; i < n; i++) {
        let s = 0, c = 0;
        for (let k = Math.max(0, i - 2); k <= Math.min(n, i + 2); k++) { s += us[k]; c++; }
        sm[i] = s / c;
      }
      // a detour only when it really clears the other colour (in closed
      // canopy it would not, and would only make the line untidy)
      const overOther = (uf) => {
        let o = 0;
        for (let i = 1; i < n; i++) {
          const v = v0 + ((v1 - v0) * i) / n, [x, y] = toXY(uf(i, v), v);
          const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
          if (c >= 0 && r >= 0 && c < w && r < h && depthOther[r * w + c] * pixel > edgeTol) o++;
        }
        return o * dv;
      };
      const oCurve = overOther((i, v) => ideal(v)), oPath = overOther((i) => sm[i]);
      if (oPath > 0.3 * oCurve || oCurve - oPath < 0.5) return null;
      const out = [];
      for (let i = 1; i <= n; i++) out.push([sm[i], v0 + ((v1 - v0) * i) / n]);
      return out;
    }

    // Crowns off the planting grid (young trees replanted at their own
    // spacing, trees planted a little off) join a diagonal BEFORE the lines
    // are drawn, so their line goes through them too: the diagonal at their
    // own place in the grid, of the colour opposite to the crowns next to
    // them along the row.
    const preAssigned = new Uint8Array(total);
    // planting position (place, row) -> its tree, and where a planting
    // position is on the ground: from the trees around it (each says where
    // the place is, one grid step at a time; the trees beside it in its own
    // row count most), so a missing tree's place is where it was planted.
    const siteT = new Map();
    for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) siteT.set(pos[t][0] + "," + pos[t][1], t);
    const spotXY = (p, q) => {
      for (const [rp, rq] of [[3, 1], [6, 2]]) {
        const pr = [];
        for (let dq = -rq; dq <= rq; dq++) for (let dp = -rp; dp <= rp; dp++) {
          if (!dp && !dq) continue;
          const t = siteT.get((p + dp) + "," + (q + dq));
          if (t === undefined) continue;
          const m = mids[t];
          pr.push([m[0] - dp * a[0] - dq * b[0], m[1] - dp * a[1] - dq * b[1], 1 / (dp * dp + 4 * dq * dq)]);
        }
        if (pr.length < 2) continue;
        const mx = percentile(pr.map((e) => e[0]), 50), my = percentile(pr.map((e) => e[1]), 50);
        let sx = 0, sy = 0, sw = 0;
        for (const [x, y, wt] of pr) if (Math.hypot(x - mx, y - my) <= 0.35 * inRow) { sx += wt * x; sy += wt * y; sw += wt; }
        return sw ? [sx / sw, sy / sw] : [mx, my];
      }
      return null;
    };
    if (latticeMode) {
      // a crown off the planting grid takes the diagonal of its planting
      // place (found above, before the numbering)
      for (const [t, [p, q]] of offPos) {
        diagonal[t] = numberOf(p * stepDir[1] - q * stepDir[0]);
        diagOfLabel[t + 1] = diagonal[t];
        preAssigned[t] = 1;
      }    } else if (opts.offGridOnLines !== false) {
      const Ig = inv2(a, b);
      const placedT = [];
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && alt.shifted[t]) placedT.push(t);
      const cellG = 2 * Math.max(inRow, rowSpacing), bucketsG = new Map();
      for (const s of placedT) {
        const k = Math.floor(pts[s][0] / cellG) + "," + Math.floor(pts[s][1] / cellG);
        if (!bucketsG.has(k)) bucketsG.set(k, []);
        bucketsG.get(k).push(s);
      }
      const parityOf = (d) => Math.abs(d) % 2;
      // the trees of each diagonal (across, along the rows), for where its line runs
      const diagTrees = new Map();
      for (const s of placedT) {
        if (!diagTrees.has(diagonal[s])) diagTrees.set(diagonal[s], []);
        diagTrees.get(diagonal[s]).push([V(mids[s]), U(mids[s])]);
      }
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || pos[t]) continue;
        const bx = Math.floor(pts[t][0] / cellG), by = Math.floor(pts[t][1] / cellG);
        let near = -1, nd = Infinity;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const s of bucketsG.get((bx + dx) + "," + (by + dy)) || []) {
          const d = Math.hypot(pts[s][0] - pts[t][0], pts[s][1] - pts[t][1]);
          if (d < nd) { nd = d; near = s; }
        }
        if (near < 0) continue;
        const ex = pts[t][0] - pts[near][0], ey = pts[t][1] - pts[near][1];
        const pf = alt.shifted[near][0] + Ig[0][0] * ex + Ig[0][1] * ey, qf = alt.shifted[near][1] + Ig[1][0] * ex + Ig[1][1] * ey;
        const kf = pf * stepDir[1] - qf * stepDir[0];
        // colours of the crowns next to it along its row
        const ut = U(mids[t]), vt = V(mids[t]);
        let left = -1, right = -1, dl = Infinity, dr = Infinity;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const s of bucketsG.get((bx + dx) + "," + (by + dy)) || []) {
          const du = U(mids[s]) - ut, dv = V(mids[s]) - vt;
          if (Math.abs(dv) >= 0.4 * rowSpacing || du === 0 || Math.abs(du) > 1.5 * inRow) continue;
          if (du > 0 && du < dr) { dr = du; right = s; }
          if (du < 0 && -du < dl) { dl = -du; left = s; }
        }
        const sides = [left, right].filter((s) => s >= 0).map((s) => parityOf(diagonal[s]));
        const avoid = sides.length && sides.every((p) => p === sides[0]) ? sides[0] : -1;
        // a diagonal that already has a tree in this row would have two
        // there (its line could not go through both): the free one, usually
        // the empty planting position the young tree stands at
        // Which line will run nearest to it: each nearby diagonal's line
        // follows its own trees, so where it crosses this crown's row comes
        // from its trees in the rows just before and after (or in this row).
        // The nearest one takes it (the colour opposite to its row
        // neighbours preferred, by up to 1 m); its line then needs the
        // smallest bend and no other line has to give way.
        let bestK = Math.round(kf), bestC = Infinity;
        for (let k = Math.round(kf) - 3; k <= Math.round(kf) + 3; k++) {
          const list = diagTrees.get(numberOf(k));
          if (!list) continue;
          let below = null, above = null;
          for (const e of list) {
            if (e[0] <= vt && (!below || e[0] > below[0])) below = e;
            if (e[0] > vt && (!above || e[0] < above[0])) above = e;
          }
          let uAt = null;
          if (below && above && above[0] - below[0] < 3 * rowSpacing) uAt = below[1] + ((above[1] - below[1]) * (vt - below[0])) / (above[0] - below[0]);
          else { const e = below && vt - below[0] < 1.5 * rowSpacing ? below : above && above[0] - vt < 1.5 * rowSpacing ? above : null; if (e) uAt = e[1] + slope * (vt - e[0]); }
          if (uAt === null) continue;
          const c = Math.abs(uAt - ut) + (avoid >= 0 && parityOf(numberOf(k)) === avoid ? 1.0 : 0);
          if (c < bestC) { bestC = c; bestK = k; }
        }
        diagonal[t] = numberOf(bestK);
        diagOfLabel[t + 1] = diagonal[t];
        preAssigned[t] = 1;
      }
    }
    const byDiag = new Map();
    for (let t = 0; t < total; t++) if (aliveAll[t] && (pos[t] || preAssigned[t])) {
      if (!byDiag.has(diagonal[t])) byDiag.set(diagonal[t], []);
      byDiag.get(diagonal[t]).push(t);
    }
    const ext = new Map();
    for (const list of byDiag.values()) for (const t of list) ext.set(t, extent(t));
    // where a line goes through its tree in the row at v (null: no tree there)
    const treeU = (num, v) => {
      const list = byDiag.get(num);
      if (!list) return null;
      let best = null, bd = 0.35 * rowSpacing;
      for (const t of list) { const d = Math.abs(V(mids[t]) - v); if (d < bd) { bd = d; best = t; } }
      return best === null ? null : U(mids[best]);
    };

    // Blocks thinned before (the grower: keep the diagonals; a red diagonal
    // through red canopy to its end, a blue one through blue, wavy where it
    // must be). Every tree has the colour of its planting place, except in
    // blocks thinned before: where an earlier thinning already took out every
    // second tree of a row (b . b . b), the trees still standing alternate
    // along the row, red, blue, red ... A tree whose colour changes so moves
    // to the next diagonal of its new colour (one place over, whose own place
    // there is empty): that line bends over to it (a gentle wave), and the
    // line it left is cut there (it has no tree of its colour there), so no
    // line ever runs over a crown of the other colour and lines never cross.
    // (with STRAIGHT lines - the default, the grower: "the diagonal should be
    // straight" - every tree keeps the colour of its planting place, also in
    // a block thinned before: moving a tree to the next line would make that
    // line step one tree over. Only the "bent" and "centre" lines do that.)
    const lineStyle = opts.lineStyle ?? "straight";
    let rowRule = null;
    const thinnedT = new Uint8Array(total);
    const takenPlace = new Set();          // "p,q": its tree moved to the next line
    const recvAt = new Map();              // "num,q" -> the tree that line takes in row q
    const cutV = new Map();                // num -> v of rows where the line is cut
    const zoneRows = new Map();            // q -> [{lo, hi, par}]
    if (latticeMode && latticeInfo && (opts.thinnedBlocks ?? lineStyle !== "straight") !== false) {
      const rowsT = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && diagonal[t]) {
        const q = pos[t][1];
        if (!rowsT.has(q)) rowsT.set(q, []);
        rowsT.get(q).push(t);
      }
      // stretches: trees every 2nd place (a step of 4 = one of them missing
      // too), at least 4 trees with at least 3 steps of 2
      const stretches = [];
      for (const [q, list] of rowsT) {
        list.sort((x, y) => pos[x][0] - pos[y][0]);
        let run = [list[0]];
        const close = () => {
          let twos = 0;
          for (let k = 1; k < run.length; k++) if (pos[run[k]][0] - pos[run[k - 1]][0] === 2) twos++;
          if (run.length >= 4 && twos >= 3) stretches.push({ q, lo: pos[run[0]][0], hi: pos[run[run.length - 1]][0], trees: run.slice(), comp: -1, par: Math.abs(diagonal[run[0]]) % 2 });
        };
        for (let k = 1; k < list.length; k++) {
          const st = pos[list[k]][0] - pos[run[run.length - 1]][0];
          if (st === 2 || st === 4) run.push(list[k]);
          else { close(); run = [list[k]]; }
        }
        close();
      }
      let nComp = 0, moved = 0, edgeRow = 0, edgeAcross = 0;
      if (stretches.length) {
        for (const s of stretches) {
          if (!zoneRows.has(s.q)) zoneRows.set(s.q, []);
          zoneRows.get(s.q).push({ lo: s.lo, hi: s.hi, par: s.par });
        }
        // blocks: stretches in neighbouring rows that overlap along the row
        // and had the same trees taken out (the same parity)
        for (let i = 0; i < stretches.length; i++) {
          if (stretches[i].comp >= 0) continue;
          stretches[i].comp = nComp;
          const stack = [i];
          while (stack.length) {
            const s = stretches[stack.pop()];
            for (let j = 0; j < stretches.length; j++) {
              const o = stretches[j];
              if (o.comp >= 0 || o.par !== s.par || Math.abs(o.q - s.q) !== 1 || o.lo > s.hi + 1 || o.hi < s.lo - 1) continue;
              o.comp = nComp;
              stack.push(j);
            }
          }
          nComp++;
        }
        const compOf = new Map();
        for (const s of stretches) for (const t of s.trees) { thinnedT[t] = 1; compOf.set(t, s.comp); }
        const fl2 = (d) => Math.floor(d / 2);
        const siteAll = new Map();
        for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) siteAll.set(pos[t][0] + "," + pos[t][1], t);
        // each block's way of alternating: the one that meets the full rows
        // around it with the fewest same-colour neighbours (along the row
        // counts most), then the one that keeps most trees their colour
        const cost = Array.from({ length: nComp }, () => [0, 0]);
        const keep = Array.from({ length: nComp }, () => [0, 0]);
        for (let t = 0; t < total; t++) {
          if (!thinnedT[t]) continue;
          const cp = compOf.get(t), [p, q] = pos[t];
          for (const cc of [0, 1]) if ((fl2(diagonal[t]) + cc) % 2 === Math.abs(diagonal[t]) % 2) keep[cp][cc]++;
          for (const [dp, dq, wgt] of [[-1, 0, 10], [1, 0, 10], [0, -1, 1], [0, 1, 1]]) {
            const s = siteAll.get((p + dp) + "," + (q + dq));
            if (s === undefined || thinnedT[s]) continue;
            for (const cc of [0, 1]) if ((fl2(diagonal[t]) + cc) % 2 === Math.abs(diagonal[s]) % 2) cost[cp][cc] += wgt;
          }
        }
        const cOf = cost.map((c, k) => (c[0] < c[1] || (c[0] === c[1] && keep[k][0] >= keep[k][1]) ? 0 : 1));
        // the numbers of the lines there are (a tree moves to num - 1, or to
        // num + 1 at the first line)
        const numsAll = new Set(keysAll.map(numberOf));
        for (let t = 0; t < total; t++) {
          if (!thinnedT[t]) continue;
          const num = diagonal[t];
          const col = (fl2(num) + cOf[compOf.get(t)]) % 2;
          if (col === Math.abs(num) % 2) continue;
          const [p, q] = pos[t];
          // (only onto a line whose own place in this row is free: a young
          // tree replanted there keeps its line, and its line crosses it;
          // else the other side, else the tree stays on its own line)
          const busy = (nn) => {
            if (recvAt.has(nn + "," + q)) return true;
            for (const pp of [p - 1, p + 1]) if (numberOf(pp * stepDir[1] - q * stepDir[0]) === nn && siteAll.has(pp + "," + q)) return true;
            return false;
          };
          let to = numsAll.has(num - 1) ? num - 1 : num + 1;
          if (busy(to)) {
            const alt = to === num - 1 ? num + 1 : num - 1;
            if (numsAll.has(alt) && !busy(alt)) to = alt;
            else continue;
          }
          takenPlace.add(p + "," + q);
          recvAt.set(to + "," + q, t);
          diagonal[t] = to;
          diagOfLabel[t + 1] = to;
          moved++;
        }
        byDiag.clear();
        for (let t = 0; t < total; t++) if (aliveAll[t] && (pos[t] || preAssigned[t])) {
          if (!byDiag.has(diagonal[t])) byDiag.set(diagonal[t], []);
          byDiag.get(diagonal[t]).push(t);
        }
        // same colours left where a block meets full rows
        for (let t = 0; t < total; t++) {
          if (!thinnedT[t]) continue;
          const [p, q] = pos[t];
          for (const dp of [1, -1]) {
            const s = siteAll.get((p + dp) + "," + q);
            if (s !== undefined && !thinnedT[s] && Math.abs(diagonal[s]) % 2 === Math.abs(diagonal[t]) % 2) edgeRow++;
          }
          for (const dq of [1, -1]) {
            const s = siteAll.get(p + "," + (q + dq));
            if (s !== undefined && !thinnedT[s] && Math.abs(diagonal[s]) % 2 === Math.abs(diagonal[t]) % 2) edgeAcross++;
          }
        }
      }
      rowRule = {
        rule: "colour of the planting place (diagonals kept); blocks thinned before alternate along the row, their lines wave one place over",
        trees_in_blocks_thinned_before: stretches.reduce((sum, s) => sum + s.trees.length, 0),
        rows_with_blocks_thinned_before: new Set(stretches.map((s) => s.q)).size,
        blocks_thinned_before: nComp,
        trees_moved_to_the_next_line: moved,
        same_colour_along_row_where_a_block_meets_a_full_row: edgeRow,
        same_colour_across_row_where_a_block_meets_a_full_row: edgeAcross,
      };
    }

    // One unbroken line per diagonal, from its first to its last crown, also
    // across white areas (no image) inside the field.
    const uvLines = new Map();
    // Straight diagonals (the growers' rule): each diagonal is the straight
    // line through its planting places, row after row, over the tops of its
    // trees and through the places of missing trees, from field edge to field
    // edge. The places come from the planting grid fitted over the whole
    // field, so the lines are parallel, evenly spaced and never cross.
    // (opts.lineStyle "straight", the default, as the grower drew it: one
    // straight line along the planting places, over the most own crowns;
    // "bent": straight but bending where it must to reach a crown; "centre":
    // a smooth wavy line through the centre of every own crown; "crowns" is
    // the same as "centre"; "lanes": older lanes)
    const crownWave =lineStyle === "centre" || lineStyle === "crowns";
    const straightLines = latticeMode && (lineStyle === "straight" || lineStyle === "bent" || crownWave) && !!phaseAt;
    const lanes = straightLines || (opts.lineMode || "lanes") === "lanes";
    let bentToCanopy = 0, straightened = 0, straightNudged = 0, straightBendMost = 0, emptyAvoided = 0, shiftedRowSteps = 0, rowsPlantedShifted = [];
    const placesOf = new Map();            // num -> its planting places {u, v, r, p}
    const gateKinds = { tiny: 0, lean: 0, leanCore: 0, off: 0 };
    if (straightLines) {
      // the rows of the whole field, also those left out of the analysis
      // (one more on each side: the field edge may lie beyond the outer rows)
      let rLo = Infinity, rHi = -Infinity;
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) { rLo = Math.min(rLo, pos[t][1]); rHi = Math.max(rHi, pos[t][1]); }
      if (fullRowSpan) { rLo = Math.min(rLo, fullRowSpan[0]); rHi = Math.max(rHi, fullRowSpan[1]); }
      rLo -= 1; rHi += 1;
      const numsS = [...new Set([...byDiag.keys()].concat(keysAll.map(numberOf)))].sort((p, q) => p - q);
      // (a row PLANTED SHIFTED along, e.g. Bennett's young rows: in it the
      // places of nearly every diagonal jump the same way off the straight
      // line through the places of the rows around - not one line's place
      // off by a wobble of the fitted grid. Only there do straight lines
      // step over.)
      const shiftedRows = new Set();
      if (lineStyle === "straight") {
        const jumps = new Map();
        for (const num of numsS) {
          const k = first - (num - 1) * sign, sp = [];
          for (let r = rLo; r <= rHi; r++) {
            const xy = spotOnGrid((k + r * stepDir[0]) * stepDir[1], r);
            if (xy && lineFieldAt(xy[0], xy[1])) sp.push({ u: U(xy), v: V(xy), r });
          }
          if (sp.length < 5) continue;
          const mv = sp.reduce((s2, p) => s2 + p.v, 0) / sp.length, mu = sp.reduce((s2, p) => s2 + p.u, 0) / sp.length;
          let sxy = 0, sxx = 0;
          for (const p of sp) { sxy += (p.v - mv) * (p.u - mu); sxx += (p.v - mv) ** 2; }
          const b = sxx > 0 ? sxy / sxx : slope, a = mu - b * mv;
          const res = sp.map((p) => p.u - (a + b * p.v));
          sp.forEach((p, k2) => {
            const nb = [];
            for (let j = Math.max(0, k2 - 4); j <= Math.min(sp.length - 1, k2 + 4); j++) if (j !== k2) nb.push(res[j]);
            if (nb.length < 3) return;
            if (!jumps.has(p.r)) jumps.set(p.r, []);
            jumps.get(p.r).push(res[k2] - percentile(nb, 50));
          });
        }
        for (const [r, js] of jumps) {
          if (js.length < 4) continue;
          const md = percentile(js, 50);
          if (Math.abs(md) <= 0.2 * inRow) continue;
          const same = js.filter((j) => Math.sign(j) === Math.sign(md) && Math.abs(j) > 0.12 * inRow).length;
          if (same >= 0.7 * js.length) shiftedRows.add(r);
        }
        rowsPlantedShifted = [...shiftedRows].sort((p, q) => p - q);
      }
      const edgeLen = (u0, v0, dir, sl) => {
        let d = 0;
        for (let s = 0.5; s < 2000; s += 0.5) { const [x, y] = toXY(u0 + dir * sl * s, v0 + dir * s); if (!lineFieldAt(x, y)) break; d = s; }
        return d + 0.5;
      };
      // the crown off the grid that belongs to a place (no tree placed there)
      const offAt = new Map();
      for (const [t, [pp, qq]] of offPos) if (aliveAll[t]) offAt.set(pp + "," + qq, t);
      // how deep every crown pixel lies inside its own crown (metres to the
      // crown's edge): the line runs over the body of the canopy, not its rim
      const innerM = (() => {
        const inner = new Uint8Array(n);
        for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
          const i = y * w + x, l = labels[i];
          if (l && labels[i - 1] === l && labels[i + 1] === l && labels[i - w] === l && labels[i + w] === l) inner[i] = 1;
        }
        return edt(inner, w, h);
      })();
      const depthAtUV = (u, v, L) => {
        const [x, y] = toXY(u, v);
        const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
        if (c < 0 || r < 0 || c >= w || r >= h || labels[r * w + c] !== L) return -1;
        return innerM[r * w + c] * pixel;
      };
      // the core of a tree's crown in its own cell of the diagonal: its
      // deepest point within 0.45 of a step (along the row) of the diagonal
      // through its planting place (slope sl) and 0.4 of a row across. The
      // cells of neighbouring diagonals never overlap, so lines kept inside
      // their cells can never meet.
      const coreNear = (t, su, sv, sl) => {
        const L = t + 1, du = 0.45 * inRow, dvv = 0.4 * rowSpacing;
        let best = null;
        for (let v = sv - dvv; v <= sv + dvv; v += pixel) {
          const c0 = su + sl * (v - sv);
          for (let u = c0 - du; u <= c0 + du; u += pixel) {
            const dd = depthAtUV(u, v, L);
            if (dd > 0 && (!best || dd > best.d)) best = { u, v, d: dd };
          }
        }
        return best;
      };
      // The shortest path through gates G (each {v, lo, hi}, v increasing),
      // from the first gate to the last at offset 0 (clamped into them): a
      // string pulled taut. Returns its corners [v, offset].
      const tautString = (G) => {
        const m = G.length, at0 = (g) => Math.min(g.hi, Math.max(g.lo, 0));
        const out = [[G[0].v, at0(G[0]), 0]];
        if (m === 1) return out;
        const end = [G[m - 1].v, at0(G[m - 1]), m - 1];
        let pv = out[0][0], pw = out[0][1], i = 1;
        for (let guard = 0; guard < 4 * m + 4; guard++) {
          let sMin = -Infinity, sMax = Infinity, jMin = -1, jMax = -1, bend = null;
          for (let k = i; k < m; k++) {
            const dv = Math.max(1e-6, G[k].v - pv);
            if (k === m - 1) {
              const s = (end[1] - pw) / dv;
              if (s > sMax) bend = [jMax, G[jMax].hi];
              else if (s < sMin) bend = [jMin, G[jMin].lo];
              break;
            }
            const lo = (G[k].lo - pw) / dv, hi = (G[k].hi - pw) / dv;
            if (lo > sMax) { bend = [jMax, G[jMax].hi]; break; }
            if (hi < sMin) { bend = [jMin, G[jMin].lo]; break; }
            if (hi < sMax) { sMax = hi; jMax = k; }
            if (lo > sMin) { sMin = lo; jMin = k; }
          }
          if (!bend) { out.push(end); return out; }
          pv = G[bend[0]].v; pw = bend[1];
          out.push([pv, pw, bend[0]]);
          i = bend[0] + 1;
          if (i >= m) return out;
        }
        out.push(end);
        return out;
      };
      // a polyline [u, v, margin] drawn every `step` m, its corners slightly
      // rounded: at most 2 m each side, and the rounding moves the corner by
      // at most half its margin (so a line bent onto a small crown stays on it)
      const roundedLine = (P, step) => {
        const out = [P[0]];
        const seg = (a, b2) => {
          const L2 = Math.hypot(b2[0] - a[0], b2[1] - a[1]), k2 = Math.max(1, Math.ceil(L2 / step));
          for (let s = 1; s <= k2; s++) out.push([a[0] + (b2[0] - a[0]) * s / k2, a[1] + (b2[1] - a[1]) * s / k2]);
        };
        let cur = P[0];
        for (let k = 1; k < P.length; k++) {
          const V0 = P[k];
          if (k === P.length - 1) { seg(cur, V0); break; }
          const pr = P[k - 1], nx = P[k + 1];
          const lin = Math.hypot(V0[0] - pr[0], V0[1] - pr[1]), lout = Math.hypot(nx[0] - V0[0], nx[1] - V0[1]);
          const ang = Math.acos(Math.max(-1, Math.min(1, ((V0[0] - pr[0]) * (nx[0] - V0[0]) + (V0[1] - pr[1]) * (nx[1] - V0[1])) / Math.max(1e-9, lin * lout))));
          const mg = Number.isFinite(V0[2]) ? V0[2] : Infinity;
          const r = Math.min(2.0, 0.4 * lin, 0.4 * lout, ang > 1e-6 ? 2 * mg / ang : 2.0);
          if (!(r > 0.05)) { seg(cur, V0); cur = V0; continue; }
          const pin = [V0[0] - (V0[0] - pr[0]) * r / lin, V0[1] - (V0[1] - pr[1]) * r / lin];
          const pout = [V0[0] + (nx[0] - V0[0]) * r / lout, V0[1] + (nx[1] - V0[1]) * r / lout];
          seg(cur, pin);
          const kb = Math.max(2, Math.ceil(2 * r / step));
          for (let s = 1; s <= kb; s++) {
            const t = s / kb, a1 = (1 - t) * (1 - t), b1 = 2 * t * (1 - t), c1 = t * t;
            out.push([a1 * pin[0] + b1 * V0[0] + c1 * pout[0], a1 * pin[1] + b1 * V0[1] + c1 * pout[1]]);
          }
          cur = pout;
        }
        return out;
      };
      // (blocks thinned before) the lines that have a tree in a row, at its
      // place: a line without a tree there runs between them, in the order
      // of the lines (evenly spaced in the open ground between the trees)
      const fixedRow = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t] && zoneRows.has(pos[t][1])) {
        const r = pos[t][1], xyT = spotOnGrid(pos[t][0], r);
        if (!xyT) continue;
        if (!fixedRow.has(r)) fixedRow.set(r, []);
        fixedRow.get(r).push([diagonal[t], U(xyT), t]);
      }
      for (const L2 of fixedRow.values()) L2.sort((x, y) => x[0] - y[0]);
      // (in the open ground: along the row line, the widest stretch without
      // canopy between the two crowns; the lines without a tree there are
      // spread evenly over it; where the crowns touch, at the place they meet)
      const freeU = (num, r, vRow) => {
        const L2 = fixedRow.get(r);
        if (!L2) return null;
        let lo = null, hi = null;
        for (const e of L2) {
          if (e[0] < num && (!lo || e[0] > lo[0])) lo = e;
          if (e[0] > num && (!hi || e[0] < hi[0])) hi = e;
        }
        if (!lo || !hi || hi[0] - lo[0] > 8) return null;
        const frac = (num - lo[0]) / (hi[0] - lo[0]);
        const dirU = hi[1] >= lo[1] ? 1 : -1, span = Math.abs(hi[1] - lo[1]);
        const st = Math.max(pixel / 2, 0.1);
        let best = null, run = null, lastLo = 0, firstHi = span;
        for (let s = 0; s <= span; s += st) {
          const [x, y] = toXY(lo[1] + dirU * s, vRow);
          const l = labelAt(x, y);
          if (l === lo[2] + 1) lastLo = s;
          if (l === hi[2] + 1 && firstHi === span) firstHi = s;
          if (l > 0) { if (run && (!best || run[1] - run[0] > best[1] - best[0])) best = run; run = null; }
          else if (!run) run = [s, s]; else run[1] = s;
        }
        if (run && (!best || run[1] - run[0] > best[1] - best[0])) best = run;
        let a0, a1;
        if (best && best[1] - best[0] >= 0.3) { a0 = best[0]; a1 = best[1]; }
        else { const m = (Math.min(lastLo, firstHi) + Math.max(lastLo, firstHi)) / 2; a0 = m - 0.15; a1 = m + 0.15; }
        return lo[1] + dirU * (a0 + (a1 - a0) * frac);
      };
      const offOfNum = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && !pos[t] && diagonal[t]) {
        if (!offOfNum.has(diagonal[t])) offOfNum.set(diagonal[t], []);
        offOfNum.get(diagonal[t]).push(t);
      }
      for (const num of numsS) {
        const k = first - (num - 1) * sign;
        const ks = [], spots = [];
        for (let r = rLo; r <= rHi; r++) {
          const p = (k + r * stepDir[0]) * stepDir[1];
          const xy = spotOnGrid(p, r);
          if (!xy) continue;
          // (a block thinned before: this line takes the tree of the next
          // place - it bends over to it, its gate is that tree; or it has no
          // tree of its colour in this row - it runs on unbroken through the
          // open ground between the trees, in the order of the lines, between
          // the lines that do have a tree here)
          {
            const rc = recvAt.get(num + "," + r);
            if (rc !== undefined && aliveAll[rc]) {
              const xy2 = spotOnGrid(pos[rc][0], r) || mids[rc];
              spots.push({ u: U(xy), v: V(xy), r, p });
              ks.push({ u: U(xy2), v: V(xy2), su: U(xy2), sv: V(xy2), t: rc, recv: true });
              continue;
            }
            const inZone = (zoneRows.get(r) || []).some((s) => p >= s.lo - 1 && p <= s.hi + 1);
            const own = siteT.get(p + "," + r);
            if (inZone && (takenPlace.has(p + "," + r) || own === undefined || diagonal[own] !== num)) {
              const fu = freeU(num, r, V(xy));
              spots.push({ u: U(xy), v: V(xy), r, p });
              if (fu !== null) { ks.push({ u: fu, v: V(xy), su: fu, sv: V(xy), t: undefined, free: true }); continue; }
              if (takenPlace.has(p + "," + r)) continue;
            }
          }
          // over the top of its own tree (the middle of the crown); where the
          // tree is missing, through its planting place
          let t = siteT.get(p + "," + r);
          if (t === undefined || !aliveAll[t]) t = offAt.get(p + "," + r);
          if (t !== undefined && !aliveAll[t]) t = undefined;
          // (no tree on the place: a crown of this line off the grid in this
          // row, e.g. a young tree between two places, is crossed instead, in
          // the part of it inside this line's own cell)
          if (t === undefined && offOfNum.has(num)) {
            const sv0 = V(xy), su0 = U(xy);
            let bd = Infinity;
            for (const c of offOfNum.get(num)) {
              const dv0 = Math.abs(V(mids[c]) - sv0), du0 = Math.abs(U(mids[c]) - su0);
              if (dv0 <= 0.3 * rowSpacing && du0 <= 0.95 * inRow && du0 < bd) { bd = du0; t = c; }
            }
          }
          // (a place outside the image is passed by, unless its own tree
          // stands in the image beside it, at the field edge)
          if (!lineFieldAt(xy[0], xy[1]) && t === undefined) continue;
          const su = U(xy), sv = V(xy);
          spots.push({ u: su, v: sv, r, p });
          ks.push({ u: su, v: sv, su, sv, t });
        }
        if (!ks.length) continue;
        ks.sort((p, q) => p.v - q.v);
        spots.sort((p, q) => p.v - q.v);
        placesOf.set(num, spots);
        // the straight line through this diagonal's planting places
        let A0, B0 = slope, shiftedV = new Set();
        if (spots.length >= 2) {
          // (straight lines: fitted on the places that lie on one line - a
          // row planted shifted along (Bennett's young rows) is left out of the
          // fit, and the line steps over to it in that row)
          let use = spots;
          if (shiftedRows.size) {
            const keep = spots.filter((p) => !shiftedRows.has(p.r));
            if (keep.length >= Math.max(2, 0.5 * spots.length) && keep.length < spots.length) {
              use = keep;
              for (const p of spots) if (shiftedRows.has(p.r)) shiftedV.add(Math.round(p.v * 100));
            }
          }
          {
            const mv = use.reduce((s2, p) => s2 + p.v, 0) / use.length, mu = use.reduce((s2, p) => s2 + p.u, 0) / use.length;
            let sxy = 0, sxx = 0;
            for (const p of use) { sxy += (p.v - mv) * (p.u - mu); sxx += (p.v - mv) ** 2; }
            B0 = sxx > 0 ? sxy / sxx : slope;
            A0 = mu - B0 * mv;
          }
        } else A0 = spots[0].u - B0 * spots[0].v;
        const ref = (v) => A0 + B0 * v;
        // (crowns of this line off the planting grid, e.g. a tree planted
        // between the places or between the rows, that no row gate holds:
        // the line bends through them too)
        const usedT = new Set(ks.map((kk) => kk.t).filter((t) => t !== undefined));
        const offExtra = [];
        for (const c of offOfNum.get(num) || []) {
          if (usedT.has(c) || !mids[c]) continue;
          const mv = V(mids[c]);
          if (mv < ks[0].v - rowSpacing || mv > ks[ks.length - 1].v + rowSpacing) continue;
          offExtra.push({ u: ref(mv), v: mv, su: ref(mv), sv: mv, t: c, extraOff: true });
        }
        if (crownWave) {
          // Through the CENTRE of every own crown, as a smooth wavy line: the
          // centre is the core of the crown in the tree's own cell of the
          // diagonal (its deepest point: the middle of the canopy, also for a
          // crown of odd shape); where the tree is missing, its planting
          // place (the diagonal goes on through it). Between two rows the
          // curve keeps inside the strip of its cells (else that stretch is
          // drawn straight from centre to centre), and the cells of
          // neighbouring diagonals never overlap: the lines never meet.
          const K = ks.map((kk) => {
            const core = kk.t === undefined ? null : coreNear(kk.t, kk.su, kk.sv, B0);
            return core ? { u: core.u, v: core.v } : { u: kk.su, v: kk.sv };
          }).sort((p, q) => p.v - q.v);
          for (let q = 1; q < K.length; q++) K[q].v = Math.max(K[q].v, K[q - 1].v + 0.5);
          const centreAt = (v) => {
            const m = spots.length - 1;
            if (v <= spots[0].v) return spots[0].u + B0 * (v - spots[0].v);
            if (v >= spots[m].v) return spots[m].u + B0 * (v - spots[m].v);
            let q = 0;
            while (q < m - 1 && spots[q + 1].v < v) q++;
            const s0 = spots[q], s1 = spots[q + 1];
            return s0.u + (s1.u - s0.u) * (v - s0.v) / Math.max(1e-6, s1.v - s0.v);
          };
          const tan = K.map((kk, i) => (K.length < 2 || i === 0 || i === K.length - 1 ? B0 : (K[i + 1].u - K[i - 1].u) / (K[i + 1].v - K[i - 1].v)));
          const f = K[0], l = K[K.length - 1];
          const lenB = edgeLen(f.u, f.v, -1, B0), lenE = edgeLen(l.u, l.v, 1, B0);
          const line = [];
          for (let s = Math.ceil(lenB / 0.25); s > 0; s--) { const d = s * 0.25; line.push([f.u - B0 * d, f.v - d]); }
          line.push([f.u, f.v]);
          for (let q = 0; q + 1 < K.length; q++) {
            const a0 = K[q], a1 = K[q + 1], dv = a1.v - a0.v, steps = Math.max(1, Math.ceil(dv / 0.25));
            const seg = [];
            let inside = true;
            for (let s = 1; s <= steps; s++) {
              const t = s / steps, t2 = t * t, t3 = t2 * t;
              const u = (2 * t3 - 3 * t2 + 1) * a0.u + (t3 - 2 * t2 + t) * dv * tan[q] + (-2 * t3 + 3 * t2) * a1.u + (t3 - t2) * dv * tan[q + 1];
              const v = a0.v + dv * t;
              if (Math.abs(u - centreAt(v)) > 0.47 * inRow) inside = false;
              seg.push([u, v]);
            }
            if (!inside) {
              straightened++;
              seg.length = 0;
              for (let s = 1; s <= steps; s++) { const t = s / steps; seg.push([a0.u + (a1.u - a0.u) * t, a0.v + dv * t]); }
            }
            for (const pt of seg) line.push(pt);
          }
          for (let s = 1; s <= Math.ceil(lenE / 0.25); s++) { const d = s * 0.25; line.push([l.u + B0 * d, l.v + d]); }
          line.knots = [];
          uvLines.set(num, line);
          continue;
        }
        {
          // Straight along the planting places, over the real canopy of every
          // own tree: a string pulled taut through one gate in every row.
          // For a tree the gate is the inner half of its crown (on top of its
          // canopy) on the cross line through the crown's core (its deepest
          // point in the tree's cell), never more than 0.45 of a step from
          // the diagonal through its planting place (so neighbouring lines
          // cannot meet). For a missing tree the
          // gate is its planting place (within 0.2 of a step): the diagonal
          // goes on through it. Where one straight line passes all the gates,
          // the diagonal is that straight line; elsewhere it bends only where
          // it must, and only as much as it must.
          const gateOf = (kk) => {
            // (a line passing between the trees of a block thinned before: a
            // narrow gate, so the lines sharing the open ground stay in order)
            if (kk.free) return { v: kk.sv, lo: kk.su - 0.03 * inRow - ref(kk.sv), hi: kk.su + 0.03 * inRow - ref(kk.sv), m: 0.03 * inRow };
            const core = kk.t === undefined ? null : coreNear(kk.t, kk.su, kk.sv, B0);
            // Every pecan is crossed by its own line (the grower's rule, no
            // tree missed): a tree whose crown is too small to have any pixel
            // inside its outline (a young sapling of a few pixels) is crossed
            // through its middle, as long as it stands in its own cell of the
            // diagonal (within 0.45 of a step of the place's diagonal, so the
            // neighbouring lines are never met).
            // (a crown standing up to half a step off its place, e.g. a young
            // tree squeezed beside a big neighbour: the line reaches over to
            // the part of it nearest the place, at most 0.6 of a step out, so
            // the next line, a step away, stays clear)
            const crownGate = (t) => {
              const L2 = t + 1, mt = mids[t];
              if (!mt || !area2[L2]) return null;
              const mu = U(mt), mv = V(mt), r0 = Math.sqrt((area2[L2] * area) / Math.PI);
              let best = null;
              for (const vv of [mv, mv - 0.5 * r0, mv + 0.5 * r0]) {
                const cl = kk.su + B0 * (vv - kk.sv);
                let run = null;
                const take = () => {
                  if (!run) return;
                  const dd = cl < run[0] ? run[0] - cl : cl > run[1] ? cl - run[1] : 0;
                  if (!best || dd < best.dd - 1e-9 || (Math.abs(dd - best.dd) < 1e-9 && run[1] - run[0] > best.hi - best.lo)) best = { lo: run[0], hi: run[1], dd, v: vv };
                  run = null;
                };
                for (let u = cl - 0.6 * inRow; u <= cl + 0.6 * inRow; u += pixel / 2) {
                  if (depthAtUV(u, vv, L2) >= 0) { if (!run) run = [u, u]; else run[1] = u; } else take();
                }
                take();
                if (best && vv === mv) break;
              }
              if (!best) return null;
              const mg = 0.25 * (best.hi - best.lo);
              return { v: best.v, lo: best.lo + mg - ref(best.v), hi: best.hi - mg - ref(best.v), m: Math.max(0.05, mg) };
            };
            if (kk.extraOff) { const cg = crownGate(kk.t); if (cg) gateKinds.off++; return cg; }
            if (!core && kk.t !== undefined) { const cg = crownGate(kk.t); if (cg) { gateKinds.tiny++; return cg; } }
            if (!core) return { v: kk.sv, lo: kk.su - 0.2 * inRow - ref(kk.sv), hi: kk.su + 0.2 * inRow - ref(kk.sv), m: 0.2 * inRow };
            // (through the inner part of the crown: at least 45 % of the way
            // from its edge to its core; stricter bent the lines at every
            // crown that grew a little off its place)
            // (a small crown, less than about 3 m across, is crossed anywhere
            // over it: its inner part is too narrow a window, and the line
            // would kink to hit it)
            // (at most 0.8 m inside the edge: clearly over the canopy, and the
            // line stays straight, as the grower draws it)
            const L = kk.t + 1, need = core.d >= 1.5 ? Math.min(0.8, (opts.canopyMiddle ?? 0.45) * core.d) : Math.min(0.15, 0.5 * core.d);
            // first on the row line itself, as the grower draws it: the
            // stretch of the crown's inner part that crosses its own row
            // (nearest to the planting place); only a crown that does not
            // reach its row line is crossed at its core
            {
              let best = null, run = null;
              const take = () => {
                if (!run) return;
                const dd = kk.su < run[0] ? run[0] - kk.su : kk.su > run[1] ? kk.su - run[1] : 0;
                if (!best || dd < best.dd) best = { lo: run[0], hi: run[1], dd };
                run = null;
              };
              for (let u = kk.su - 0.45 * inRow; u <= kk.su + 0.45 * inRow; u += pixel / 2) {
                if (depthAtUV(u, kk.sv, L) >= need) { if (!run) run = [u, u]; else run[1] = u; } else take();
              }
              take();
              if (best && best.hi - best.lo >= Math.min(1.0, 0.5 * core.d) && best.dd <= 0.25 * inRow) return { v: kk.sv, lo: best.lo - ref(kk.sv), hi: best.hi - ref(kk.sv), m: Math.min(0.3 * core.d, (best.hi - best.lo) / 2) };
            }
            const cc = kk.su + B0 * (core.v - kk.sv), lim0 = cc - 0.45 * inRow, lim1 = cc + 0.45 * inRow;
            // (a crown that leaned far off its place, not within a quarter step
            // of it: the line goes straight on through the planting place, as
            // for a missing tree; the tree keeps the colour of its place)
            // (now: it is still crossed, where its canopy reaches nearest to
            // its planting place on the row line, else at its core: every
            // pecan is crossed by its own line)
            if (Math.abs(core.u - cc) > 0.25 * inRow + core.d) {
              let best = null, run = null;
              const take = () => {
                if (!run) return;
                const dd = kk.su < run[0] ? run[0] - kk.su : kk.su > run[1] ? kk.su - run[1] : 0;
                if (!best || dd < best.dd) best = { lo: run[0], hi: run[1], dd };
                run = null;
              };
              for (let u = kk.su - 0.45 * inRow; u <= kk.su + 0.45 * inRow; u += pixel / 2) {
                if (depthAtUV(u, kk.sv, L) >= 0) { if (!run) run = [u, u]; else run[1] = u; } else take();
              }
              take();
              if (best && best.hi - best.lo >= pixel) {
                const mg = 0.25 * (best.hi - best.lo);
                gateKinds.lean++;
                return { v: kk.sv, lo: best.lo + mg - ref(kk.sv), hi: best.hi - mg - ref(kk.sv), m: Math.max(0.05, mg) };
              }
              gateKinds.leanCore++;
            }
            let lo = core.u, hi = core.u;
            for (let u = core.u - pixel / 2; u >= lim0; u -= pixel / 2) { if (depthAtUV(u, core.v, L) < need) break; lo = u; }
            for (let u = core.u + pixel / 2; u <= lim1; u += pixel / 2) { if (depthAtUV(u, core.v, L) < need) break; hi = u; }
            return { v: core.v, lo: lo - ref(core.v), hi: hi - ref(core.v), m: 0.3 * core.d };
          };
          const gates = ks.concat(offExtra).map((kk) => { const g = gateOf(kk); if (g) g.kk = kk; return g; }).filter(Boolean).sort((p, q) => p.v - q.v);
          if (!gates.length) continue;
          if (lineStyle === "straight") {
            // ONE STRAIGHT LINE (the grower: "the diagonal should be straight"),
            // from field edge to field edge: of the straight lines that keep
            // within 0.4 of a tree spacing of this diagonal's planting places
            // (so the lines never meet), the one over the most of its own
            // crowns, through their middle where it can. It never steps over:
            // a row planted shifted along is left out of the fit and the line
            // runs on straight through it (the place where the pecan should
            // be by the spacing is marked on the line). Only with
            // opts.straightStep it steps over to a shifted row's trees, and
            // only with opts.thinnedBlocks to the tree it takes in a block
            // thinned before.
            for (const g of gates) g.shifted = !!opts.straightStep && !g.kk.extraOff && !g.kk.free && !g.kk.recv && shiftedV.has(Math.round(g.kk.sv * 100)) && Math.abs(g.kk.su - ref(g.kk.sv)) > 0.2 * inRow;
            const hard = gates.filter((g) => g.kk.free || g.kk.recv || g.shifted), soft = gates.filter((g) => !(g.kk.free || g.kk.recv || g.shifted));
            shiftedRowSteps += gates.filter((g) => g.shifted).length;
            const g0 = gates[0], gN = gates[gates.length - 1];
            const vA = g0.v - edgeLen(ref(g0.v), g0.v, -1, B0), vB = gN.v + edgeLen(ref(gN.v), gN.v, 1, B0);
            const span = Math.max(1e-6, vB - vA), lim = (opts.straightReach ?? 0.4) * inRow;
            // (the whole outline of each own crown, as the stretch of it at
            // every step across the rows: the line is over the crown where it
            // passes any of these stretches)
            const binV = Math.max(pixel, 0.2);
            for (const g of soft) {
              const t = g.kk.t;
              g.runs = [];
              g.clo = g.lo; g.chi = g.hi;
              if (t === undefined) continue;
              const L = t + 1, bb = box[L];
              if (!bb || !(bb[2] >= bb[0])) continue;
              const runs = new Map();
              for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
                if (labels[y * w + x] !== L) continue;
                const xy = [(x + 0.5) * pixel, (h - y - 0.5) * pixel];
                const vv = V(xy), kb = Math.round(vv / binV), o = U(xy) - ref(kb * binV);
                const r = runs.get(kb);
                if (!r) runs.set(kb, [o, o]); else { if (o < r[0]) r[0] = o; if (o > r[1]) r[1] = o; }
              }
              // (from the middle of its outer pixels: a line counted as over the
              // crown runs clearly inside its outline, not along its rim)
              for (const [kb, [lo, hi]] of runs) g.runs.push({ f: (kb * binV - vA) / span, v: kb * binV, lo, hi });
            }
            // (a small crown - a young pecan, under 4 m² - counts as crossed
            // only where the line runs through it, over at least 40 % of its
            // length along the line, not over a corner it grazes; Folkert
            // South R7 P13. A line that misses it bends toward its middle.)
            for (const g of soft) {
              g.hitRuns = g.runs;
              g.chordMin = 0;
              if (g.kk.t === undefined || !g.runs.length) continue;
              const bb = box[g.kk.t + 1];
              let npx = 0;
              for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) if (labels[y * w + x] === g.kk.t + 1) npx++;
              if (npx * area >= (opts.smallCrownMiddle ?? 4)) continue;
              let v0 = Infinity, v1 = -Infinity;
              for (const r of g.runs) { v0 = Math.min(v0, r.v); v1 = Math.max(v1, r.v); }
              g.chordMin = 0.4 * g.runs.length;
              const vm = 0.5 * (v0 + v1), dv = Math.max(binV, 0.25 * (v1 - v0));
              const mid = g.runs.filter((r) => Math.abs(r.v - vm) <= dv + 1e-9).map((r) => { const s = 0.25 * (r.hi - r.lo); return { ...r, lo: r.lo + s, hi: r.hi - s }; });
              if (mid.length) g.hitRuns = mid;
            }
            // (over the crown with the line's offset at each step: any of its
            // stretches, or for a small crown 40 % of them)
            const crossedBy = (g, off) => {
              if (!g.chordMin) return g.runs.some((r) => { const o = off(r); return o >= r.lo && o <= r.hi; });
              let k = 0;
              for (const r of g.runs) { const o = off(r); if (o >= r.lo && o <= r.hi) k++; }
              return k >= g.chordMin;
            };
            const pre = soft.map((g) => ({ f: (g.v - vA) / span, lo: g.lo, hi: g.hi, runs: g.runs, tree: g.kk.t !== undefined }));
            // (first over every crown it can, then through their middle, then
            // near the planting places)
            const score2 = (eA, eB) => {
              let sc2 = -0.05 * (Math.abs(eA) + Math.abs(eB)) / inRow;
              const dE = eB - eA;
              for (const g of pre) {
                const o = eA + dE * g.f;
                if (!g.tree) { if (o >= g.lo && o <= g.hi) sc2 += 0.2; continue; }
                if (o >= g.lo && o <= g.hi) { sc2 += 11 + (1 - Math.abs(o - 0.5 * (g.lo + g.hi)) / Math.max(1e-6, 0.5 * (g.hi - g.lo))); continue; }
                for (const r of g.runs) { const o2 = eA + dE * r.f; if (o2 >= r.lo && o2 <= r.hi) { sc2 += 10; break; } }
              }
              return sc2;
            };
            let best = null;
            const st = Math.max(0.05, Math.min(0.1, lim / 15));
            for (let eA = -lim; eA <= lim + 1e-9; eA += st) for (let eB = -lim; eB <= lim + 1e-9; eB += st) {
              const s2 = score2(eA, eB);
              if (!best || s2 > best.s) best = { s: s2, eA, eB };
            }
            for (const fine of [0.025, 0.01]) {
              const c0 = best;
              for (let dA = -4; dA <= 4; dA++) for (let dB = -4; dB <= 4; dB++) {
                const eA = Math.max(-lim, Math.min(lim, c0.eA + dA * fine)), eB = Math.max(-lim, Math.min(lim, c0.eB + dB * fine));
                const s2 = score2(eA, eB);
                if (s2 > best.s) best = { s: s2, eA, eB };
              }
            }
            const at = (v) => ref(v) + best.eA + (best.eB - best.eA) * (v - vA) / span;
            const pathS = [[at(vA), vA]];
            // (a block thinned before: over to the tree this line takes in
            // that row - or the open ground it passes between the trees - and
            // straight back, within half a row before and after)
            const dJ = 0.45 * rowSpacing;
            let k2 = 0;
            while (k2 < hard.length) {
              let k3 = k2;
              while (k3 + 1 < hard.length && hard[k3 + 1].v - hard[k3].v < 2 * dJ) k3++;
              const va = Math.max(vA, hard[k2].v - dJ), vb = Math.min(vB, hard[k3].v + dJ);
              if (va > pathS[pathS.length - 1][1]) pathS.push([at(va), va]);
              for (let k = k2; k <= k3; k++) { const g = hard[k]; pathS.push([ref(g.v) + 0.5 * (g.lo + g.hi), Math.max(g.v, pathS[pathS.length - 1][1] + 0.1)]); }
              if (vb > pathS[pathS.length - 1][1]) pathS.push([at(vb), vb]);
              k2 = k3 + 1;
            }
            if (vB > pathS[pathS.length - 1][1]) pathS.push([at(vB), vB]);
            if (hard.length) bentToCanopy++;
            if (opts.debugGate) opts.debugGate(num, ks.map((kk) => ({ su: kk.su, sv: kk.sv, t: kk.t, free: !!kk.free })), gates.map((g) => ({ v: g.v, lo: g.lo + ref(g.v), hi: g.hi + ref(g.v), clo: g.clo === undefined ? null : g.clo + ref(g.v), chi: g.chi === undefined ? null : g.chi + ref(g.v), t: g.kk.t, xyLo: toXY(g.lo + ref(g.v), g.v), xyHi: toXY(g.hi + ref(g.v), g.v), atU: at(g.v), hard: !!(g.kk.free || g.kk.recv), hit: g.clo === undefined ? null : (at(g.v) >= g.clo + ref(g.v) && at(g.v) <= g.chi + ref(g.v)) })), pathS.map(([u, v]) => toXY(u, v)), best);   // testing only
            // (a crown the straight line misses - it stands off its planting
            // place - is still crossed, the grower: "the diagonal is not
            // passing through here, that is a big problem": the line bends
            // over into it, by up to 0.4 of a tree spacing, the bend spread
            // smoothly over the row before and after and back on the straight
            // line at the rows beside, so every own crown is crossed and the
            // line runs straight everywhere else. Two neighbouring rows bent
            // the same way join into one smooth stretch.)
            const nudgeMax = opts.straightNudge ?? 0.4 * inRow, nudgeMaxAll = nudgeMax, R = rowSpacing;
            const bends = [];
            const bumpOf = (v, list) => {
              let s2 = 0;
              for (const b2 of list) { const x = Math.abs(v - b2.v) / R; if (x < 1) s2 += b2.d * 0.5 * (1 + Math.cos(Math.PI * x)); }
              return s2;
            };
            // (metres of line over crowns of the OTHER colour between v0 and
            // v1, with the given bends: a bend into its own crown should not
            // take the line over the canopy of the other colour)
            const otherOver = (list, v0, v1) => {
              let m = 0;
              for (let v = v0; v <= v1; v += 0.25) {
                const [x, y] = toXY(at(v) + bumpOf(v, list), v), l = labelAt(x, y);
                if (l > 0 && diagOfLabel[l] && Math.abs(diagOfLabel[l]) % 2 !== Math.abs(num) % 2) m += 0.25;
              }
              return m;
            };
            // (first the crowns the line misses altogether, then the small
            // ones it only grazes: a bend toward a grazed crown never takes
            // the place of one a missed crown needs)
            const oAt0 = (f) => best.eA + (best.eB - best.eA) * f;
            const touched0 = (g) => g.runs.some((r) => { const o = oAt0(r.f); return o >= r.lo && o <= r.hi; });
            const bendOrder = soft.filter((g) => !touched0(g)).concat(soft.filter(touched0));
            if (nudgeMax > 0) for (const g of bendOrder) {
              if (g.kk.t === undefined || !g.runs.length) continue;
              const oAt = oAt0;
              if (crossedBy(g, (r) => oAt(r.f))) continue;
              // (in a row planted shifted along - its trees 0.3 to 0.5 of a
              // spacing off the line of the rows beside - the bend reaches
              // up to 0.65 of a spacing: still the same smooth wave, and every
              // tree of the row is crossed; the grower: "make sure all the
              // pecan canopy the diagonal will pass through it")
              // (also a tree whose own planting place lies off the line - a
              // row planted shifted along only in part, Bennett R22)
              // (and any crown the straight line does not touch at all: a tree
              // of a row planted half a spacing shifted, given the place
              // before it)
              const placeOff = shiftedV.has(Math.round(g.kk.sv * 100)) || (Number.isFinite(g.kk.su) && Math.abs(g.kk.su - at(g.kk.sv)) > 0.2 * inRow) || !touched0(g);
              const nudgeMax = placeOff && opts.shiftedReach !== false ? Math.max(nudgeMaxAll, (!touched0(g) ? opts.missedNudge ?? 0.75 : opts.shiftedNudge ?? 0.65) * inRow) : nudgeMaxAll;
              // (well inside the crown's stretch nearest the line: through its
              // middle when that is close, else just inside its edge; of the
              // ways in, the one over the least canopy of the other colour,
              // then the smallest bend)
              // (a small crown through its middle; where that is beyond reach,
              // over any part of it, as for a big crown)
              const opts2 = [];
              for (const rr of g.hitRuns === g.runs ? [g.runs] : [g.hitRuns, g.runs]) {
                for (const r of rr) {
                  const o = oAt(r.f), mg = Math.min(0.5, 0.4 * (r.hi - r.lo));
                  const mid = 0.5 * (r.lo + r.hi) - o, edgeD = o < r.lo ? r.lo + mg - o : r.hi - mg - o;
                  const need = Math.abs(mid) <= Math.min(0.5, nudgeMax) ? mid : edgeD;
                  if (Math.abs(need) <= nudgeMax) opts2.push({ v: r.v, d: need });
                }
                if (opts2.length) break;
              }
              opts2.sort((p1, p2) => Math.abs(p1.d) - Math.abs(p2.d));
              let pick = opts2[0] || null;
              if (opts2.length > 1) {
                let bestX = Infinity;
                for (const c of opts2.slice(0, 12)) {
                  const x = otherOver(bends.concat([c]), c.v - R, c.v + R) - otherOver(bends, c.v - R, c.v + R) + 0.1 * Math.abs(c.d);
                  if (x < bestX - 1e-9) { bestX = x; pick = c; }
                }
              }
              if (opts.debugBend) opts.debugBend(num, g.kk.t, pick, hard.map((hg) => hg.v), bends.map((b2) => b2.v));   // testing only
              if (!pick || Math.abs(pick.d) > nudgeMax || hard.some((hg) => Math.abs(hg.v - pick.v) < R + 0.45 * rowSpacing)) continue;
              if (bends.some((b2) => Math.abs(b2.v - pick.v) < 0.5 * R)) continue;
              bends.push(pick);
            }
            // (a line running deep over the crown of another tree - a big
            // crown spreading over an empty place of this line, or out over
            // the alley - bends off it onto the open ground beside, by up to
            // 0.4 of a spacing, the same smooth bend: each crown is crossed by
            // its own line only, and the canopy stays as it is in the photo)
            const labUV = (u, v) => { const [x, y] = toXY(u, v); return labelAt(x, y); };
            const foreignL = (l) => l > 0 && diagOfLabel[l] !== 0 && diagOfLabel[l] !== num;
            const deepRuns = [];
            if (nudgeMax > 0 && opts.emptyAvoid !== false) {
              // (the stretches where the line runs over another tree's crown,
              // 0.6 m or more inside it on both sides)
              let cur = null;
              for (let v = vA; v <= vB + 1e-9; v += 0.25) {
                const u = at(v) + bumpOf(v, bends), l = labUV(u, v);
                if (foreignL(l) && labUV(u - 0.6, v) === l && labUV(u + 0.6, v) === l) {
                  if (cur && cur.l === l && v - cur.v1 <= 0.5) cur.v1 = v; else { cur = { l, v0: v, v1: v }; deepRuns.push(cur); }
                }
              }
            }
            // (the way off: over to this line's own planting place in that row
            // - an empty place, the open ground where its pecan would stand -
            // or else the nearer open ground; up to 0.65 of a spacing)
            const avoidMax = Math.max(nudgeMax, (opts.avoidReach ?? 0.65) * inRow);
            const spotsN = placesOf.get(num) || [];
            for (const rf of deepRuns) {
              const v = 0.5 * (rf.v0 + rf.v1);
              if (bends.some((b2) => Math.abs(b2.v - v) < 0.5 * R)) continue;
              const base = at(v) + bumpOf(v, bends);
              const overAt = (u) => foreignL(labUV(u, v));
              const cands = [];
              let sp = null;
              for (const s of spotsN) if (Math.abs(s.v - v) < 0.5 * R && (!sp || Math.abs(s.v - v) < Math.abs(sp.v - v))) sp = s;
              if (sp && !foreignL(labUV(sp.u, sp.v))) {
                const sg = Math.sign(sp.u - base) || 1;
                let d = Math.abs(sp.u - base);
                if (overAt(base + sg * d)) d = Infinity;
                if (d <= avoidMax) cands.push({ v: sp.v, d: sg * d, avoid: true });
              }
              for (const s of [-1, 1]) for (let d = 0.1; d <= avoidMax + 1e-9; d += 0.1) {
                if (!overAt(base + s * d)) { cands.push({ v, d: s * Math.min(avoidMax, d + 0.3), avoid: true }); break; }
              }
              // (or, where two crowns meet over the empty place, along the
              // seam between them: on the edge of each, inside neither)
              for (const s of [-1, 1]) for (let d = 0.1; d <= avoidMax + 1e-9; d += 0.1) {
                if (labUV(base + s * d, v) !== rf.l) { cands.push({ v, d: s * Math.min(avoidMax, d + 0.1), avoid: true }); break; }
              }
              if (!cands.length) continue;
              // (the one that takes the line out of the most canopy of other
              // trees - metres run deep inside one, 0.6 m or more from its
              // edge on both sides - then the smallest bend)
              const overAny = (list) => {
                let m = 0;
                for (let v2 = v - R; v2 <= v + R; v2 += 0.25) {
                  const u2 = at(v2) + bumpOf(v2, list), l = labUV(u2, v2);
                  if (foreignL(l) && labUV(u2 - 0.6, v2) === l && labUV(u2 + 0.6, v2) === l) m += 0.25;
                }
                return m;
              };
              const now = overAny(bends);
              let pick = null, bestM = now;
              for (const c of cands) {
                const m = overAny(bends.concat([c])) + 0.05 * Math.abs(c.d);
                if (m < bestM - 1e-9) { bestM = m; pick = c; }
              }
              if (!pick) continue;
              bends.push(pick);
              emptyAvoided++;
            }
            // (a nudge that would take the line off another crown is not made)
            // (over any part of it: a bend never takes the line wholly off a
            // crown it ran over before)
            const hitWith = (g, list) => g.runs.some((r) => { const o = best.eA + (best.eB - best.eA) * r.f + bumpOf(r.v, list); return o >= r.lo && o <= r.hi; });
            for (let k = bends.length - 1; k >= 0; k--) {
              const others = bends.filter((_, j) => j !== k);
              const lost = soft.some((g) => g.kk.t !== undefined && g.runs.length && Math.abs(g.v - bends[k].v) < 2 * R && hitWith(g, others) && !hitWith(g, bends));
              if (lost) bends.splice(k, 1);
            }
            if (opts.debugBend) opts.debugBend(num, -1, null, [], bends.map((b2) => [b2.v, b2.d]));   // testing only
            straightNudged += bends.length;
            for (const b2 of bends) straightBendMost = Math.max(straightBendMost, Math.abs(b2.d));
            const bump = (v) => bumpOf(v, bends);
            const line = [];
            let kp = 0;
            for (let v = vA; v <= vB + 1e-9; v += 0.25) {
              while (kp + 1 < pathS.length - 1 && pathS[kp + 1][1] < v) kp++;
              const [ua, va] = pathS[kp], [ub, vb] = pathS[Math.min(kp + 1, pathS.length - 1)];
              const f = vb > va ? Math.min(1, Math.max(0, (v - va) / (vb - va))) : 0;
              const onPath = ua + f * (ub - ua);
              // (the jog of a block thinned before is followed as it is; the
              // straight stretches get the nudges)
              const straightHere = Math.abs(onPath - at(v)) < 1e-6;
              line.push([straightHere ? at(v) + bump(v) : onPath, v]);
            }
            line.knots = [];
            uvLines.set(num, line);
            continue;
          }
          for (let q = 1; q < gates.length; q++) gates[q].v = Math.max(gates[q].v, gates[q - 1].v + 0.5);
          const path = tautString(gates).map(([v, dw, gi]) => [ref(v) + dw, v, gates[gi].m]);
          if (opts.debugGate) opts.debugGate(num, ks.map((kk) => ({ su: kk.su, sv: kk.sv, t: kk.t, free: !!kk.free })), gates.map((g) => ({ v: g.v, lo: g.lo + ref(g.v), hi: g.hi + ref(g.v) })), path);   // testing only
          bentToCanopy += Math.max(0, path.length - 2);
          const f = path[0], l = path[path.length - 1];
          // straight on past the outer places to the edge of the field
          const lenB = edgeLen(f[0], f[1], -1, B0), lenE = edgeLen(l[0], l[1], 1, B0);
          const line = roundedLine([[f[0] - B0 * lenB, f[1] - lenB], ...path, [l[0] + B0 * lenE, l[1] + lenE]], 0.25);
          line.knots = [];
          uvLines.set(num, line);
        }
      }
    } else if (lanes) {
      // Lines as lanes: in every planted row each line goes through the
      // middle of its own tree; in a row where it has no tree it crosses the
      // row between the lines beside it (in the order of the lines, never
      // squeezed against one); from row to row it runs as one smooth curve.
      // So the lines never cross, never bunch, and every tree is on its line.
      const rowsV = new Map();
      for (const list of byDiag.values()) for (const t of list) if (pos[t]) {
        const r = pos[t][1];
        if (!rowsV.has(r)) rowsV.set(r, []);
        rowsV.get(r).push(V(mids[t]));
      }
      const vRow = new Map([...rowsV].map(([r, vs]) => [r, percentile(vs, 50)]));
      const rowKeys = [...vRow.keys()].sort((p, q) => p - q);
      const rowOf = (t) => {
        if (pos[t]) return pos[t][1];
        if (offPos.has(t)) return offPos.get(t)[1];
        const v = V(mids[t]);
        let best = null, bd = Infinity;
        for (const r of rowKeys) { const d = Math.abs(vRow.get(r) - v); if (d < bd) { bd = d; best = r; } }
        return best;
      };
      const nums = [...new Set([...byDiag.keys()].concat(fullPlaces && latticeMode ? keysAll.map(numberOf) : []))].sort((p, q) => p - q);
      const K = new Map();
      for (const num of nums) {
        const m = new Map();
        for (const t of byDiag.get(num) || []) {
          const r = rowOf(t);
          if (r === null) continue;
          const u = U(mids[t]), v = V(mids[t]), wt = Math.max(1, area2[t + 1]);
          const e = ext.get(t), small = e ? e[1] - e[0] < 2.5 : false;
          // (a crown off the grid standing out in the alley between rows keeps
          // its colour but the line does not detour to it: no spike)
          if (latticeMode && !pos[t] && vRow.has(r) && Math.abs(v - vRow.get(r)) > 0.3 * rowSpacing) continue;
          // (likewise one standing well beside its planting place, e.g. close
          // to the tree of the next place: the line keeps to the grid)
          if (latticeMode && !pos[t] && offPos.has(t)) {
            const [pp, qq] = offPos.get(t), sp = spotXY(pp, qq);
            if (sp && Math.abs(U(sp) - u) > 0.35 * inRow) continue;
          }
          const k = m.get(r);
          const kn = { u, v, w: wt, crown: true, small, t };
          // (a second crown of the line in the same row is visited only when
          // it stands beside the first, e.g. a young tree next to the place)
          const close = !latticeMode || Math.abs(kn.u - (k ? k.u : kn.u)) <= 0.35 * inRow;
          if (!k) m.set(r, kn);
          else if (wt > k.w) { kn.more = close ? (k.more || []).concat([{ ...k, more: undefined }]) : (k.more || []); m.set(r, kn); }
          else if (close) (k.more = k.more || []).push(kn);
        }
        K.set(num, m);
      }
      // which way the numbers run along a row
      let sumS = 0;
      for (const r of rowKeys) {
        let prev = null;
        for (const num of nums) { const k = K.get(num).get(r); if (!k) continue; if (prev) sumS += Math.sign(k.u - prev[1]) / (num - prev[0]); prev = [num, k.u]; }
      }
      const sg = sumS < 0 ? -1 : 1, perStep = inRow;
      // knots in rows without a tree of the line
      const filled = new Map(nums.map((num) => [num, new Map(K.get(num))]));
      if (latticeMode && rowKeys.length) {
        // In a row where the line has no tree it goes through the planting
        // position where its tree was (or would be): the diagonal runs on
        // through a missing tree, from field edge to field edge.
        for (const num of nums) {
          const own = K.get(num), k = first - (num - 1) * sign;
          const rLo = fullRowSpan ? Math.min(rowKeys[0], fullRowSpan[0]) : rowKeys[0], rHi = fullRowSpan ? Math.max(rowKeys[rowKeys.length - 1], fullRowSpan[1]) : rowKeys[rowKeys.length - 1];
          for (let r = rLo; r <= rHi; r++) {
            if (own.has(r)) continue;
            const p = (k + r * stepDir[0]) * stepDir[1];
            const xy = spotXY(p, r) || (fullRowSpan && phaseAt ? spotOnGrid(p, r) : null);
            if (!xy || !lineFieldAt(xy[0], xy[1])) continue;
            // where the two neighbours' branches (the other colour) close
            // over the empty place, the line crosses the row where there is
            // least of them, close to the place (within a third of a step)
            const fam = Math.abs(num) % 2, half = 0.45 * rowSpacing, u0 = U(xy), v0 = V(xy);
            const otherAcross = (uu) => {
              let c = 0;
              for (let s = -half; s <= half; s += pixel) {
                const [x, y] = toXY(uu, v0 + s), l = labelAt(x, y);
                if (l > 0 && diagOfLabel[l] !== 0 && Math.abs(diagOfLabel[l]) % 2 !== fam) c++;
              }
              return c * pixel;
            };
            let bestU = u0, bestC = otherAcross(u0);
            if (bestC > 0) for (let du = -0.33 * inRow; du <= 0.33 * inRow + 1e-9; du += 0.2) {
              const c = otherAcross(u0 + du) + 0.1 * Math.abs(du);
              if (c < bestC - 1e-9) { bestC = c; bestU = u0 + du; }
            }
            filled.get(num).set(r, { u: bestU, v: v0, w: 1, crown: false, spot: true });
          }
        }
      }
      for (const num of latticeMode ? [] : nums) {
        const own = K.get(num), rs = [...own.keys()].sort((p, q) => p - q);
        if (!rs.length) continue;
        for (const r of rowKeys) {
          if (r <= rs[0] || r >= rs[rs.length - 1] || own.has(r)) continue;
          let lo = null, hi = null;
          for (let d = 1; d <= 4 && (!lo || !hi); d++) {
            if (!lo && K.has(num - d) && K.get(num - d).has(r)) lo = [d, K.get(num - d).get(r)];
            if (!hi && K.has(num + d) && K.get(num + d).has(r)) hi = [d, K.get(num + d).get(r)];
          }
          let pr = null, nx = null;
          for (const r2 of rs) { if (r2 < r) pr = own.get(r2); else if (r2 > r && !nx) nx = own.get(r2); }
          const vv = lo && hi ? (lo[1].v + hi[1].v) / 2 : lo ? lo[1].v : hi ? hi[1].v : vRow.get(r);
          const uOwn = pr.u + ((nx.u - pr.u) * (vv - pr.v)) / (nx.v - pr.v || 1);
          let u;
          if (lo && hi) u = lo[1].u + ((hi[1].u - lo[1].u) * lo[0]) / (lo[0] + hi[0]);
          else if (lo) u = 0.5 * (lo[1].u + sg * perStep * lo[0]) + 0.5 * uOwn;
          else if (hi) u = 0.5 * (hi[1].u - sg * perStep * hi[0]) + 0.5 * uOwn;
          else u = uOwn;
          // where it crosses the row: at a gap between the trees, never
          // through a tree of the other colour if there is any way past
          // (between the lines beside it)
          const fam = Math.abs(num) % 2, half = 0.45 * rowSpacing;
          const uA = lo ? lo[1].u + sg * 0.3 * perStep : u - 0.6 * perStep, uB = hi ? hi[1].u - sg * 0.3 * perStep : u + 0.6 * perStep;
          const ua = Math.min(uA, uB), ub = Math.max(uA, uB);
          let bestU = u, bestC = Infinity;
          for (let uu = ua; uu <= ub + 1e-9; uu += 0.2) {
            let c = 0;
            for (let s = -half; s <= half; s += pixel) {
              const [x, y] = toXY(uu, vv + s), l = labelAt(x, y);
              if (l > 0 && diagOfLabel[l] !== 0) c += Math.abs(diagOfLabel[l]) % 2 === fam ? 0.3 : 1;
            }
            c = c * pixel + 0.15 * Math.abs(uu - u);
            if (c < bestC) { bestC = c; bestU = uu; }
          }
          u = bestU;
          filled.get(num).set(r, { u, v: vv, w: 1, crown: false });
        }
      }
      // in every row the lines keep their order, at least 0.35 tree spacings
      // apart (trees hold their place, the free crossings give way)
      const gapL = 0.35 * perStep;
      for (const r of rowKeys) {
        const at = [];
        for (const num of nums) { const k = filled.get(num).get(r); if (k) at.push([num, k]); }
        if (at.length < 2) continue;
        const blocks = [];
        for (const [num, k] of at) {
          const wi = k.crown ? 100 : k.spot ? 30 : 1;
          blocks.push({ sum: wi * (sg * k.u - gapL * num), w: wi, n: 1 });
          while (blocks.length > 1 && blocks[blocks.length - 2].sum / blocks[blocks.length - 2].w > blocks[blocks.length - 1].sum / blocks[blocks.length - 1].w) {
            const top = blocks.pop(), below = blocks[blocks.length - 1];
            below.sum += top.sum; below.w += top.w; below.n += top.n;
          }
        }
        let idx = 0;
        for (const bl of blocks) { const y = bl.sum / bl.w; for (let q = 0; q < bl.n; q++, idx++) at[idx][1].u = sg * (y + gapL * at[idx][0]); }
      }
      // From a tree to the next one: a smooth curve, a little steeper
      // through the trees and flatter across the grass between the rows.
      const lam = opts.laneBend ?? 0.5, plateau = opts.lanePlateau ?? 0;
      const S = (t) => {
        const tp = Math.max(0, Math.min(1, (t - plateau) / (1 - 2 * plateau)));
        return (1 - lam) * t + lam * tp * tp * (3 - 2 * tp);
      };
      const edgeAlong = (u0, v0, dir) => {
        let d = 0;
        for (let s = 0.5; s < 2000; s += 0.5) { const [x, y] = toXY(u0 + dir * slope * s, v0 + dir * s); if (!lineFieldAt(x, y)) break; d = s; }
        return d + 0.5;
      };
      // Inside a row the line goes straight across it: through its own tree
      // from where it enters it to where it leaves it (so it never slants out
      // through the side into the tree of the other colour next to it), or,
      // in a row without its own tree, straight through the gap or canopy of
      // its own colour where it crosses; the step along the row is made in
      // the open ground between the rows (a wave from row to row).
      const across = opts.laneAcross !== false;
      const bandAt = (u, v, t) => {
        if (t !== undefined && ext.has(t)) { const [lo, hi] = ext.get(t); return [lo, hi]; }
        let lo = v, hi = v;
        const lim = 0.45 * rowSpacing;
        for (let s = pixel / 2; s < lim; s += pixel / 2) { const [x, y] = toXY(u, v - s); if (!(labelAt(x, y) > 0)) break; lo = v - s; }
        for (let s = pixel / 2; s < lim; s += pixel / 2) { const [x, y] = toXY(u, v + s); if (!(labelAt(x, y) > 0)) break; hi = v + s; }
        return [lo, hi];
      };
      for (const num of nums) {
        // (a second tree of the line in the same row, e.g. a young tree
        // beside the planting position: the line visits it too)
        const ks0 = [];
        for (const k of filled.get(num).values()) { ks0.push(k); for (const k2 of k.more || []) ks0.push({ ...k2, extraVisit: true }); }
        ks0.sort((p, q) => p.v - q.v);
        if (!ks0.length) continue;
        for (let q = 1; q < ks0.length; q++) ks0[q].v = Math.max(ks0[q].v, ks0[q - 1].v + 0.5);
        // each knot becomes an entry and an exit point on the same u
        const ks = [];
        for (const k of ks0) {
          if (!across || k.extraVisit) { ks.push({ u: k.u, v: Math.max(k.v, ks.length ? ks[ks.length - 1].v + 0.3 : -Infinity), flat: false }); continue; }
          let [lo, hi] = bandAt(k.u, k.v, k.crown ? k.t : undefined);
          lo = Math.min(k.v, lo + 0.3); hi = Math.max(k.v, hi - 0.3);
          const prevV = ks.length ? ks[ks.length - 1].v : -Infinity;
          if (lo <= prevV + 0.5) lo = Math.min(k.v, prevV + 0.5);
          if (hi - lo > 0.6) { ks.push({ u: k.u, v: lo, flat: true }); ks.push({ u: k.u, v: hi, flat: false }); }
          else ks.push({ u: k.u, v: k.v, flat: false });
        }
        const line = [], f = ks[0], l = ks[ks.length - 1];
        const lenB = Math.max(1.5, edgeAlong(f.u, f.v, -1)), lenE = Math.max(1.5, edgeAlong(l.u, l.v, 1));
        const nb = Math.max(3, Math.ceil(lenB / 0.25));
        for (let s = 0; s < nb; s++) { const d = lenB * (1 - s / nb); line.push([f.u - slope * d, f.v - d]); }
        line.push([f.u, f.v]);
        // In the alley between two rows the line makes its step along the
        // row; it makes it where it crosses least canopy of the other colour
        // (earlier or later, steeper or gentler, among a few smooth S shapes;
        // the plain S unless another one is clearly freer).
        const famL = Math.abs(num) % 2;
        const otherDepth = depthIn[1 - famL];
        const isOther = (u, v) => {
          const [x, y] = toXY(u, v);
          const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
          return c >= 0 && r >= 0 && c < w && r < h && otherDepth[r * w + c] * pixel > edgeTol;
        };
        const sm = (x) => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
        // (among a few smooth S shapes: earlier or later, steeper or gentler;
        // the plain S unless another one crosses clearly less of the other
        // colour)
        const shapes = [[0.5, 1]];
        if (latticeMode && opts.alleyRoute !== false) for (const c of [0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75, 0.85]) for (const wd of [0.3, 0.5, 0.75, 1]) if (c !== 0.5 || wd !== 1) shapes.push([c, wd]);
        for (let q = 0; q + 1 < ks.length; q++) {
          const a0 = ks[q], a1 = ks[q + 1], steps = Math.max(3, Math.ceil((a1.v - a0.v) / 0.25));
          const long = a1.v - a0.v > 1.6 * rowSpacing;
          let shape = shapes[0];
          if (!a0.flat && !long && across && shapes.length > 1 && Math.abs(a1.u - a0.u) > 0.05) {
            let bestC = Infinity;
            for (const [c, wd] of shapes) {
              let cost = 0;
              for (let s = 1; s < 2 * steps; s++) { const t = s / (2 * steps); if (isOther(a0.u + (a1.u - a0.u) * sm((t - c) / wd + 0.5), a0.v + (a1.v - a0.v) * t)) cost += 0.5; }
              cost += 0.3 * (Math.abs(c - 0.5) + Math.abs(wd - 1));
              if (cost < bestC - 1e-9) { bestC = cost; shape = [c, wd]; }
            }
          }
          for (let s = 1; s <= steps; s++) {
            const t = s / steps;
            // straight across inside the row, a smooth S between rows (and a
            // straight line where it crosses rows without image)
            const g = a0.flat ? 0 : long ? t : across ? sm((t - shape[0]) / shape[1] + 0.5) : S(t);
            line.push([a0.u + (a1.u - a0.u) * g, a0.v + (a1.v - a0.v) * t]);
          }
        }
        const ne = Math.max(3, Math.ceil(lenE / 0.25));
        for (let s = 1; s <= ne; s++) { const d = (lenE * s) / ne; line.push([l.u + slope * d, l.v + d]); }
        line.knots = ks0.filter((k) => k.crown || k.spot).map((k) => [k.u, k.v, k.small]);
        uvLines.set(num, line);
      }
    } else for (const [number, members] of [...byDiag.entries()].sort((p, q) => p[0] - q[0])) {
      const crossing = crossingFor(number);
      let separate = new Set();
      let uv = [];
      for (let attempt = 0; attempt < 2; attempt++) {
        uv = wavy(number, members, ext, crossing, separate);
        const hit = new Set();
        for (const [u, v] of uv) { const [x, y] = toXY(u, v); const l = labelAt(x, y); if (l > 0) hit.add(l); }
        separate = new Set(members.filter((t) => !hit.has(t + 1)));
        if (!separate.size) break;
      }
      uvLines.set(number, uv);
    }
    if (opts.debugLines) opts.debugLines("raw", [...uvLines].map(([nb, uv]) => [nb, uv.map(([u, v]) => toXY(u, v))]));   // testing only

    // Lines never cross: at every point across the rows the lines keep the
    // order of their numbers, at least 0.3 tree spacings apart. Where two
    // would cross, both give way the least possible (weighted isotonic
    // regression; a line running through its own crown gives way less).
    const STEP = 0.25, gapU = 0.2 * inRow;
    const samples = new Map();
    let kMin = Infinity, kMax = -Infinity;
    for (const [number, uv] of uvLines) {
      const k0 = Math.ceil(uv[0][1] / STEP), k1 = Math.floor(uv[uv.length - 1][1] / STEP);
      if (k1 < k0) continue;
      const u = new Float64Array(k1 - k0 + 1), wt = new Float64Array(k1 - k0 + 1);
      let j = 0;
      for (let k = k0; k <= k1; k++) {
        const v = k * STEP;
        while (j < uv.length - 2 && uv[j + 1][1] < v) j++;
        const [ua, va] = uv[j], [ub, vb] = uv[Math.min(j + 1, uv.length - 1)];
        const f = vb > va ? Math.min(1, Math.max(0, (v - va) / (vb - va))) : 0;
        u[k - k0] = ua + f * (ub - ua);
        const [x, y] = toXY(u[k - k0], v);
        const l = labelAt(x, y);
        wt[k - k0] = l > 0 && diagOfLabel[l] === number ? 10 : 1;
      }
      samples.set(number, { k0, k1, u, wt });
      kMin = Math.min(kMin, k0); kMax = Math.max(kMax, k1);
    }
    const order = [...samples.keys()].sort((p, q) => p - q);
    let trendSum = 0;
    for (let k = kMin; k <= kMax; k += 4) {
      let prev = null;
      for (const number of order) {
        const s = samples.get(number);
        if (k < s.k0 || k > s.k1) continue;
        const u = s.u[k - s.k0];
        if (prev) trendSum += Math.sign(u - prev[1]) / (number - prev[0]);
        prev = [number, u];
      }
    }
    const sgn = trendSum < 0 ? -1 : 1;
    // one pass: at every point across the rows, the order is restored with
    // the least (weighted) movement (pool adjacent violators on
    // y = sgn·u − gap·number, which must not decrease)
    const untangle = (useWeights) => {
      for (let k = kMin; k <= kMax; k++) {
        const at = [];
        for (const number of order) { const s = samples.get(number); if (k >= s.k0 && k <= s.k1) at.push([number, s]); }
        if (at.length < 2) continue;
        const blocks = [];
        for (const [number, s] of at) {
          const i = k - s.k0, wi = useWeights ? s.w[i] : 1;
          blocks.push({ sum: wi * (sgn * s.u[i] - gapU * number), w: wi, n: 1 });
          while (blocks.length > 1 && blocks[blocks.length - 2].sum / blocks[blocks.length - 2].w > blocks[blocks.length - 1].sum / blocks[blocks.length - 1].w) {
            const top = blocks.pop(), below = blocks[blocks.length - 1];
            below.sum += top.sum; below.w += top.w; below.n += top.n;
          }
        }
        let idx = 0;
        for (const bl of blocks) {
          const y = bl.sum / bl.w;
          for (let q = 0; q < bl.n; q++, idx++) { const [number, s] = at[idx]; s.u[k - s.k0] = sgn * (y + gapU * number); }
        }
      }
    };
    // moving average over ±1 m along the line
    const smooth = (arr) => {
      const out = new Float64Array(arr.length), r = 4;
      for (let i = 0; i < arr.length; i++) {
        let sum = 0, c = 0;
        for (let j = Math.max(0, i - r); j <= Math.min(arr.length - 1, i + r); j++) { sum += arr[j]; c++; }
        out[i] = sum / c;
      }
      return out;
    };
    for (const s of samples.values()) { s.w = smooth(s.wt); s.u0 = Float64Array.from(s.u); }
    untangle(true);
    if (lanes) {
      // lanes are in order already; a light smoothing, order kept
      for (let round = 0; round < (opts.laneSmooth ?? (latticeMode ? 0 : 1)); round++) {
        for (const s of samples.values()) s.u = smooth(s.u);
        untangle(true);
      }
      // A red line keeps off blue crowns and a blue line off red ones: where
      // a line runs over a crown of the other colour it bends around it
      // (to the nearer free side, up to about 0.45 tree spacings), the bend
      // spread smoothly over at least 3 m on each side (a gentle wave); a
      // bend is kept only where it takes the line off the other colour, and
      // the lines never cross (they give way to each other last).
      if (opts.laneAvoid ?? !latticeMode) {
        const otherL = (number, u, v) => {
          const [x, y] = toXY(u, v);
          const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
          if (c < 0 || r < 0 || c >= w || r >= h) return false;
          return depthIn[1 - (Math.abs(number) % 2)][r * w + c] * pixel > edgeTol;
        };
        const reachA = (opts.laneAvoidReach ?? 0.45) * inRow;
        for (const s of samples.values()) s.w = new Float64Array(s.u.length).fill(1);
        for (let round = 0; round < 4; round++) {
          let anyMoved = false;
          for (const [number, s] of samples) {
            const shift = new Float64Array(s.u.length);
            let need = 0;
            for (let i = 0; i < s.u.length; i++) {
              const v = (s.k0 + i) * STEP, u = s.u[i];
              if (!otherL(number, u, v)) continue;
              need++;
              for (let d = pixel / 2; d <= reachA; d += pixel / 2) {
                const freeL = !otherL(number, u - d, v), freeR = !otherL(number, u + d, v);
                if (!freeL && !freeR) continue;
                const sg2 = freeL ? -1 : 1;
                shift[i] = sg2 * (d + (!otherL(number, u + sg2 * (d + 0.3), v) ? 0.3 : 0));
                break;
              }
            }
            if (!need) continue;
            const total2 = new Float64Array(s.u.length);
            for (let i = 0; i < s.u.length; i++) {
              if (!shift[i]) continue;
              const spreadK = Math.round(Math.max(3, 3 * Math.abs(shift[i])) / STEP);
              for (let j = Math.max(0, i - spreadK); j <= Math.min(s.u.length - 1, i + spreadK); j++) {
                const t2 = Math.abs(j - i) / (spreadK + 1), f = shift[i] * (1 - t2 * t2 * (3 - 2 * t2));
                if (Math.abs(f) > Math.abs(total2[j])) total2[j] = f;
              }
            }
            const onOther = (arr) => { let o = 0; for (let i = 0; i < arr.length; i++) if (otherL(number, arr[i], (s.k0 + i) * STEP)) o++; return o; };
            const tried = s.u.map((u, i) => u + total2[i]);
            if (onOther(tried) >= onOther(s.u)) continue;
            anyMoved = true;
            for (let i = 0; i < s.u.length; i++) { s.u[i] = tried[i]; if (shift[i]) s.w[i] = 20; }
          }
          untangle(true);
          if (!anyMoved) break;
        }
      }
      // Lines on the planting grid: only where a line crosses an alley over
      // a crown of the other colour (its branches reaching into the alley),
      // it bends around it, to the nearer free side (up to 0.3 tree
      // spacings). Inside its own trees and at the empty places it stays put
      // (the bend fades out over 1 m before them); a bend is kept only if it
      // takes the line off the other colour and makes no sharp turn.
      if (latticeMode && !straightLines && opts.alleyAvoid !== false) {
        const otherA = (number, u, v) => {
          const [x, y] = toXY(u, v);
          const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
          if (c < 0 || r < 0 || c >= w || r >= h) return false;
          return depthIn[1 - (Math.abs(number) % 2)][r * w + c] * pixel > edgeTol;
        };
        const ownA = (number, u, v) => { const [x, y] = toXY(u, v), l = labelAt(x, y); return l > 0 && diagOfLabel[l] !== 0 && Math.abs(diagOfLabel[l]) % 2 === Math.abs(number) % 2; };
        const sharp = (arr) => { let c = 0; const k = 6; for (let i = k; i + k < arr.length; i++) { const d0 = arr[i] - arr[i - k], d1 = arr[i + k] - arr[i]; if (d0 * d1 < 0 && Math.abs(d0) > 0.5 && Math.abs(d1) > 0.5) c++; } return c; };
        const reachA = 0.3 * inRow;
        for (let round = 0; round < 3; round++) {
          let anyMoved = false;
          for (const [number, s] of samples) {
            const n2 = s.u.length;
            const kv = ((uvLines.get(number) || {}).knots || []).map((k) => k[1]);
            const locked = new Uint8Array(n2);
            for (let i = 0; i < n2; i++) {
              const v = (s.k0 + i) * STEP;
              if (ownA(number, s.u[i], v)) locked[i] = 1;
              else for (const k of kv) if (Math.abs(k - v) <= 0.75) { locked[i] = 1; break; }
            }
            s.w = new Float64Array(n2);
            for (let i = 0; i < n2; i++) s.w[i] = locked[i] ? 30 : 1;
            // distance (m along the line) to the nearest locked point
            const dl = new Float64Array(n2).fill(Infinity);
            for (let i = 0, last = -Infinity; i < n2; i++) { if (locked[i]) last = i; dl[i] = (i - last) * STEP; }
            for (let i = n2 - 1, last = Infinity; i >= 0; i--) { if (locked[i]) last = i; dl[i] = Math.min(dl[i], (last - i) * STEP); }
            const shift = new Float64Array(n2);
            let need = 0;
            for (let i = 0; i < n2; i++) {
              if (locked[i]) continue;
              const v = (s.k0 + i) * STEP, u = s.u[i];
              if (!otherA(number, u, v)) continue;
              need++;
              for (let d = pixel / 2; d <= reachA; d += pixel / 2) {
                const freeL = !otherA(number, u - d, v), freeR = !otherA(number, u + d, v);
                if (!freeL && !freeR) continue;
                shift[i] = (freeL ? -1 : 1) * (d + 0.2);
                break;
              }
            }
            if (!need) continue;
            const total2 = new Float64Array(n2);
            for (let i = 0; i < n2; i++) {
              if (!shift[i]) continue;
              const spreadK = Math.round(Math.max(1.5, 2 * Math.abs(shift[i])) / STEP);
              for (let j = Math.max(0, i - spreadK); j <= Math.min(n2 - 1, i + spreadK); j++) {
                const t2 = Math.abs(j - i) / (spreadK + 1), f = shift[i] * (1 - t2 * t2 * (3 - 2 * t2));
                if (Math.abs(f) > Math.abs(total2[j])) total2[j] = f;
              }
            }
            for (let j = 0; j < n2; j++) { const r = Math.min(1, dl[j] / 1.0); total2[j] *= r * r * (3 - 2 * r); }
            const tried = s.u.map((u, i) => u + total2[i]);
            const onOther = (arr) => { let o = 0; for (let i = 0; i < arr.length; i++) if (otherA(number, arr[i], (s.k0 + i) * STEP)) o++; return o; };
            if (onOther(tried) >= onOther(s.u) || sharp(tried) > sharp(s.u)) continue;
            anyMoved = true;
            for (let i = 0; i < n2; i++) s.u[i] = tried[i];
          }
          untangle(true);
          if (!anyMoved) break;
        }
      }
    } else {
    // the shifts are smoothed along each line (gentle bends, no notches),
    // then a last pass guarantees the order again
    for (const s of samples.values()) {
      const delta = smooth(s.u.map((u, i) => u - s.u0[i]));
      for (let i = 0; i < s.u.length; i++) s.u[i] = s.u0[i] + delta[i];
    }
    untangle(false);
    // A line keeps off the canopy of the other colour (a red line never
    // over a blue crown, a blue line never over a red one): where it is on
    // such a crown it moves sideways (along the row) to the nearest point
    // that is not, then the bend is smoothed; the order of the lines (no
    // crossing) is restored last and always wins.
    // (a line may just touch the edge of such a crown: only where it would
    // run more than edgeTol inside it does it give way, so the lines stay
    // smooth instead of dodging every ragged crown edge)
    const otherAt = (number, u, v) => {
      const [x, y] = toXY(u, v);
      const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
      if (c < 0 || r < 0 || c >= w || r >= h) return false;
      return depthIn[1 - (Math.abs(number) % 2)][r * w + c] * pixel > edgeTol;
    };
    const push = (number, s, margin) => {
      let moved = 0;
      for (let i = 0; i < s.u.length; i++) {
        const v = (s.k0 + i) * STEP, u = s.u[i];
        if (!otherAt(number, u, v)) continue;
        for (let d = pixel / 2; d <= 0.6 * inRow; d += pixel / 2) {
          const free1 = !otherAt(number, u - d, v), free2 = !otherAt(number, u + d, v);
          if (free1 || free2) { s.u[i] = free1 ? u - d - margin : u + d + margin; moved++; break; }
        }
      }
      return moved;
    };
    for (let round = 0; round < (opts.avoidOther === false ? 0 : 2); round++) {
      for (const [number, s] of samples) {
        const before = Float64Array.from(s.u);
        if (!push(number, s, pixel)) continue;
        const delta = smooth(s.u.map((u, i) => u - before[i]));
        for (let i = 0; i < s.u.length; i++) s.u[i] = before[i] + delta[i];
      }
    }
    untangle(false);
    // gentle smoothing of every line (no kinks), order kept
    for (let round = 0; round < 2; round++) {
      for (const s of samples.values()) s.u = smooth(s.u);
      untangle(false);
    }
    // Last word: off the canopy of the other colour. A point on such a crown
    // moves sideways to just past its edge (the nearer side), the move is
    // spread smoothly over 1.5 m on each side, and where lines must give way
    // to each other (no crossing), the moved points hold their place.
    for (const s of samples.values()) s.w = new Float64Array(s.u.length).fill(1);
    for (let round = 0; round < (opts.avoidOther === false ? 0 : 4); round++) {
      let anyMoved = false;
      for (const [number, s] of samples) {
        const shift = new Float64Array(s.u.length);
        for (let i = 0; i < s.u.length; i++) {
          const v = (s.k0 + i) * STEP, u = s.u[i];
          if (!otherAt(number, u, v)) continue;
          // (no free path within 2 m: closed canopy, the line stays)
          for (let d = pixel / 2; d <= Math.min(2.0, 0.35 * inRow); d += pixel / 2) {
            const freeL = !otherAt(number, u - d, v), freeR = !otherAt(number, u + d, v);
            if (!freeL && !freeR) continue;
            const sgn = freeL ? -1 : 1;
            const extra2 = !otherAt(number, u + sgn * (d + 0.3), v) ? 0.3 : 0;
            shift[i] = sgn * (d + extra2);
            break;
          }
        }
        let moved = false;
        const total2 = new Float64Array(s.u.length);
        for (let i = 0; i < s.u.length; i++) {
          if (!shift[i]) continue;
          moved = true;
          const spreadK = Math.round(Math.max(opts.bendMin ?? 3, (opts.bendFactor ?? 3) * Math.abs(shift[i])) / STEP);   // gradual bends (over at least 3 m)
          for (let j = Math.max(0, i - spreadK); j <= Math.min(s.u.length - 1, i + spreadK); j++) {
            const f = shift[i] * (1 - Math.abs(j - i) / (spreadK + 1));
            if (Math.abs(f) > Math.abs(total2[j])) total2[j] = f;
          }
          s.w[i] = 20;
        }
        if (!moved) continue;
        // keep the move only where it clears most of the other colour
        const onOther = (arr) => { let o = 0; for (let i = 0; i < arr.length; i++) if (otherAt(number, arr[i], (s.k0 + i) * STEP)) o++; return o; };
        const tried = s.u.map((u, i) => u + total2[i]);
        if (onOther(tried) > 0.5 * onOther(s.u)) { for (let i = 0; i < s.u.length; i++) if (shift[i]) s.w[i] = 1; continue; }
        anyMoved = true;
        for (let i = 0; i < s.u.length; i++) s.u[i] = tried[i];
      }
      untangle(true);
      if (!anyMoved) break;
    }
    // smooth out small steps, but never onto the other colour
    for (let round = 0; round < 2; round++) {
      for (const [number, s] of samples) {
        const sm = smooth(s.u);
        for (let i = 0; i < s.u.length; i++) {
          const v = (s.k0 + i) * STEP;
          if (!otherAt(number, sm[i], v) || otherAt(number, s.u[i], v)) s.u[i] = sm[i];
        }
      }
      untangle(true);
    }
    // no sharp kinks (where crowns of both colours close the way)
    for (let round = 0; round < 3; round++) {
      for (const s of samples.values()) {
        const sm = smooth(s.u);
        for (let i = 1; i < s.u.length - 1; i++) {
          if (Math.abs(s.u[i - 1] - 2 * s.u[i] + s.u[i + 1]) > 0.15) for (let j = Math.max(0, i - 4); j <= Math.min(s.u.length - 1, i + 4); j++) s.u[j] = sm[j];
        }
      }
      untangle(false);
    }
    // presentable: a wide final smoothing (about ±2 m), where it does not
    // put the line on more canopy of the other colour; order kept
    const wide = (arr, r) => {
      const out = new Float64Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        let s2 = 0, c = 0;
        for (let j = Math.max(0, i - r); j <= Math.min(arr.length - 1, i + r); j++) { s2 += arr[j]; c++; }
        out[i] = s2 / c;
      }
      return out;
    };
    for (let round = 0; round < 3; round++) {
      for (const [number, s] of samples) {
        const sm = wide(wide(s.u, 8), 8);
        let before = 0, after = 0;
        for (let i = 0; i < s.u.length; i++) {
          const v = (s.k0 + i) * STEP;
          if (otherAt(number, s.u[i], v)) before++;
          if (otherAt(number, sm[i], v)) after++;
        }
        if (after <= 1.15 * before + 0.01 * s.u.length) for (let i = 0; i < s.u.length; i++) s.u[i] = sm[i];
      }
      untangle(false);
    }
    }
    // Last of all: every line runs through the middle of each of its own
    // crowns. Where the steps above moved it off, it is pulled back (the
    // pull spread smoothly from tree to tree, fading out past the end trees),
    // and in keeping the lines apart those points hold their place.
    if (opts.pinCentres ?? !latticeMode) {
      for (let round = 0; round < 3; round++) {
        for (const [number, s] of samples) {
          const kn = (uvLines.get(number) || {}).knots || [];
          const at = [];
          // (a crown far from where the line runs, e.g. a young tree beside
          // its planting position, is not worth dragging the line and its
          // neighbours over: only pulls up to pinMax)
          // (a small young crown: up to 0.7 of a tree spacing, else it is
          // missed altogether)
          const pinMax = (opts.pinMax ?? 0.4) * inRow, pinSmall = 0.7 * inRow;
          for (const [ku, kv, small] of kn) {
            const i = Math.round(kv / STEP) - s.k0;
            if (i >= 0 && i < s.u.length && Math.abs(ku - s.u[i]) <= (small ? pinSmall : pinMax)) at.push([i, ku - s.u[i]]);
          }
          s.w = new Float64Array(s.u.length).fill(1);
          if (!at.length) continue;
          at.sort((p, q) => p[0] - q[0]);
          const corr = new Float64Array(s.u.length), fade = Math.round(3 / STEP);
          for (let i = 0; i < s.u.length; i++) {
            if (i <= at[0][0]) corr[i] = at[0][1] * Math.max(0, 1 - (at[0][0] - i) / fade);
            else if (i >= at[at.length - 1][0]) corr[i] = at[at.length - 1][1] * Math.max(0, 1 - (i - at[at.length - 1][0]) / fade);
          }
          // eased from tree to tree (flat at each tree: no corner there)
          const easeS = (x) => x * x * (3 - 2 * x);
          for (let k = 0; k + 1 < at.length; k++) {
            const [i0, d0] = at[k], [i1, d1] = at[k + 1];
            for (let i = i0; i <= i1; i++) corr[i] = i1 > i0 ? d0 + (d1 - d0) * easeS((i - i0) / (i1 - i0)) : d0;
          }
          for (let i = 0; i < s.u.length; i++) {
            if (i < at[0][0]) corr[i] = at[0][1] * easeS(Math.max(0, 1 - (at[0][0] - i) / fade));
            else if (i > at[at.length - 1][0]) corr[i] = at[at.length - 1][1] * easeS(Math.max(0, 1 - (i - at[at.length - 1][0]) / fade));
          }
          const sm = smooth(corr);
          for (let i = 0; i < s.u.length; i++) s.u[i] += sm[i];
          for (const [i] of at) for (let j = Math.max(0, i - 3); j <= Math.min(s.u.length - 1, i + 3); j++) s.w[j] = 30;
        }
        untangle(true);
      }
      // round off the corners left where lines gave way to each other (the
      // points at the crowns hold their place)
      for (let round = 0; round < 3; round++) {
        for (const s of samples.values()) {
          if (!s.w) continue;
          const sm = smooth(s.u);
          for (let i = 0; i < s.u.length; i++) if (s.w[i] < 30) s.u[i] = sm[i];
        }
        untangle(true);
      }
    }
    let linesMoved = 0;
    for (const s of samples.values()) for (let i = 0; i < s.u.length; i++) if (Math.abs(s.u[i] - s.u0[i]) > 0.05) linesMoved++;
    // Last guarantee (the grower: "make sure all the pecan canopy the
    // diagonal will pass through it, no canopy will stay alone with no
    // diagonal passing through it"): a crown its own line still misses gets
    // that line pulled over into it - into the middle of the stretch of the
    // crown nearest the line - as one smooth bump over a row spacing on
    // each side, up to 0.8 of a tree spacing; the lines are kept apart
    // after (the pulled points hold their place).
    // The trees on their places go first. A pull never takes a line off a
    // crown it already runs through (Bennett R16 P9: its line was pulled off
    // the young tree onto a patch of weeds beside its shadow). A crown on no
    // place that no line can be pulled into without that is off the rows -
    // weeds, a bush ("out of row = bushes, never count it") - and is not
    // drawn.
    let lastPulls = 0, lastPullRefused = 0, offRowNoLine = 0, offRowNoLineM2 = 0;
    if (latticeMode && opts.lastPull !== false) {
      // (crossed: the line over a pixel of the crown inside its edge - one
      // only grazing the edge misses the drawn outline)
      const crossedBy = new Map();
      const inner = (x, y, l) => {
        const c = Math.floor(x / pixel), r = h - 1 - Math.floor(y / pixel);
        if (c < 1 || r < 1 || c >= w - 1 || r >= h - 1) return false;
        const i = r * w + c;
        return labels[i - 1] === l && labels[i + 1] === l && labels[i - w] === l && labels[i + w] === l;
      };
      // (a crown too small to have pixels inside its edge - a sapling of a
      // square metre - is crossed when the line runs over it at all)
      const hitAt = (x, y, l) => l > 0 && (area2[l] * area < 2.0 || inner(x, y, l));
      const mapCross = () => {
        crossedBy.clear();
        for (const [number, s] of samples) for (let i = 0; i < s.u.length; i++) {
          const [x, y] = toXY(s.u[i], (s.k0 + i) * STEP), l = labelAt(x, y);
          if (hitAt(x, y, l)) { if (!crossedBy.has(l)) crossedBy.set(l, new Set()); crossedBy.get(l).add(number); }
        }
      };
      const crossSet = (s, uu, j0, j1) => {
        const set = new Set();
        for (let j = j0; j <= j1; j++) {
          const [x, y] = toXY(uu[j], (s.k0 + j) * STEP), l = labelAt(x, y);
          if (hitAt(x, y, l)) set.add(l);
        }
        return set;
      };
      const half = Math.max(2, Math.round(rowSpacing / STEP)), pullMax = (opts.lastPullMax ?? 0.8) * inRow;
      for (const pass of [0, 1]) {
        mapCross();
        let pulledNow = 0;
        for (let t = 0; t < total; t++) {
          if (!aliveAll[t] || !(area2[t + 1] * area >= 2.0 || (young[t] && area2[t + 1] > 0))) continue;
          if (pass === 0 ? !pos[t] : pos[t]) continue;
          const L = t + 1, cr = crossedBy.get(L), bb = box[L];
          // (a crown on its place: by its own line; one on no place: by any)
          if (pos[t] ? !diagonal[t] || (cr && cr.has(diagonal[t])) || !samples.has(diagonal[t]) : cr && cr.size) continue;
          if (!bb || !(bb[2] >= bb[0])) continue;
          const rng = new Map();
          for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
            if (labels[y * w + x] !== L) continue;
            const p = [(x + 0.5) * pixel, (h - y - 0.5) * pixel], k = Math.round(V(p) / STEP), u = U(p), r = rng.get(k);
            if (r) { if (u < r[0]) r[0] = u; if (u > r[1]) r[1] = u; } else rng.set(k, [u, u]);
          }
          const cands = [];
          let chordMax = 0;
          for (const [u0, u1] of rng.values()) chordMax = Math.max(chordMax, u1 - u0);
          const chordMin = Math.min(0.3, 0.5 * chordMax);
          // (a crown on no place is not pulled to: it is off the rows, a line
          // through it only by chance; opts.pullOffRow pulls one)
          for (const [number, s] of pos[t] ? [[diagonal[t], samples.get(diagonal[t])]] : opts.pullOffRow ? samples : []) {
            if (!pos[t] && !byDiag.has(number)) continue;   // (a line that is drawn)
            for (const [k, [u0, u1]] of rng) {
              const i = k - s.k0;
              if (i < 0 || i >= s.u.length || u1 - u0 < chordMin) continue;
              const d = 0.5 * (u0 + u1) - s.u[i];
              if (Math.abs(d) <= pullMax) cands.push({ i, d, s, number });
            }
          }
          cands.sort((p, q) => Math.abs(p.d) - Math.abs(q.d));
          if (opts.debugPull) opts.debugPull(t, pos[t], diagonal[t], cr ? [...cr] : [], cands.length ? [cands[0].i, cands[0].d, cands[0].s.k0, cands[0].number] : null);   // testing only
          let done = false;
          for (const c of cands.slice(0, 8)) {
            const s = c.s, j0 = Math.max(0, c.i - half), j1 = Math.min(s.u.length - 1, c.i + half);
            const nu = Float64Array.from(s.u);
            for (let j = j0; j <= j1; j++) nu[j] += c.d * 0.5 * (1 + Math.cos(Math.PI * Math.abs(j - c.i) / half));
            const after = crossSet(s, nu, j0, j1);
            if (!after.has(L)) continue;
            // (no crown it runs through lost: one of its own, or one on no
            // place that only it runs through)
            let lose = false;
            for (const l of crossSet(s, s.u, j0, j1)) {
              if (after.has(l) || !aliveAll[l - 1]) continue;
              const o = crossedBy.get(l);
              if (pos[l - 1] ? diagonal[l - 1] === c.number : !o || o.size <= 1) { lose = true; break; }
            }
            if (lose) { lastPullRefused++; continue; }
            for (let j = j0; j <= j1; j++) {
              s.u[j] = nu[j];
              if (s.w) s.w[j] = Math.max(s.w[j], 30 * (1 - Math.abs(j - c.i) / half));
            }
            if (!crossedBy.has(L)) crossedBy.set(L, new Set());
            crossedBy.get(L).add(c.number);
            lastPulls++;
            pulledNow++;
            done = true;
            break;
          }
          if (!done && !pos[t] && opts.dropOffRowNoLine !== false) {
            // (off the rows, no line through it: not a pecan)
            const bx = box[L];
            for (let y = bx[1]; y <= bx[3]; y++) for (let x = bx[0]; x <= bx[2]; x++) if (labels[y * w + x] === L) labels[y * w + x] = 0;
            offRowNoLineM2 += area2[L] * area;
            aliveAll[t] = 0;
            offRowNoLine++;
          }
        }
        if (pulledNow) untangle(true);
      }
    }
    // Only the ends of a line are cut at the edge of the field.
    const lines = new Map();
    for (const [number, uv] of uvLines) {
      const s = samples.get(number);
      const pts2 = s ? Array.from(s.u, (u, i) => toXY(u, (s.k0 + i) * STEP)) : uv.map(([u, v]) => toXY(u, v));
      let i0 = 0, i1 = pts2.length - 1;
      while (i0 <= i1 && !lineFieldAt(pts2[i0][0], pts2[i0][1])) i0++;
      while (i1 >= i0 && !lineFieldAt(pts2[i1][0], pts2[i1][1])) i1--;
      // Past its first and last own crown, a line runs on to the field edge
      // (it never starts or ends in the middle of the field). Only with
      // opts.trimTails it stops before a crown of the other colour instead.
      const kind = (p) => {
        const l = labelAt(p[0], p[1]);
        if (!(l > 0) || diagOfLabel[l] === 0) return 0;
        return Math.abs(diagOfLabel[l]) % 2 === Math.abs(number) % 2 ? 1 : -1;
      };
      let f0 = i0;
      while (f0 <= i1 && kind(pts2[f0]) !== 1) f0++;
      let f1 = i1;
      while (f1 >= i0 && kind(pts2[f1]) !== 1) f1--;
      if (opts.trimTails && f0 <= f1) {
        for (let j = f0 - 1; j >= i0; j--) if (kind(pts2[j]) === -1) { i0 = Math.min(f0, j + 3); break; }
        for (let j = f1 + 1; j <= i1; j++) if (kind(pts2[j]) === -1) { i1 = Math.max(f1, j - 3); break; }
      }
      // Where a line is drawn (opts.lineEnds):
      //  "edge" (default, the grower's wish): from the beginning of the
      //    field to its end - from the edge of the analysed field (the
      //    rows chosen, the area chosen) on one side to the edge on the
      //    other, straight on through the places of missing trees. A
      //    diagonal with no pecan on it is not drawn.
      //  "own": only from its first to its last own crown (1.5 m past).
      //  "field": on to the edge of the whole image, every diagonal.
      const ends = opts.lineEnds || "edge";
      if (ends !== "field") {
        const own = (p) => { const l = labelAt(p[0], p[1]); return l > 0 && diagOfLabel[l] === number; };
        const inField0 = ends === "edge"
          ? (p) => { const c = Math.floor(p[0] / pixel), r = h - 1 - Math.floor(p[1] / pixel); return c >= 0 && r >= 0 && c < w && r < h && valid[r * w + c] === 1; }
          : (p) => lineFieldAt(p[0], p[1]);
        // (a block thinned before: the rows where this line's tree moved to
        // the next line - the line is not drawn across them)
        const cuts = cutV.get(number);
        const inField = cuts ? (p) => inField0(p) && !cuts.some((v0) => Math.abs(V(p) - v0) < 0.5 * rowSpacing) : inField0;
        let g0 = i0, g1 = i1;
        while (g0 <= i1 && !own(pts2[g0])) g0++;
        while (g1 >= i0 && !own(pts2[g1])) g1--;
        if (g0 > g1) {
          if (!byDiag.has(number)) { lines.set(number, []); continue; }
        } else if (ends === "own") {
          let d = 0, j = g0;
          while (j > i0 && d < 1.5) { d += Math.hypot(pts2[j][0] - pts2[j - 1][0], pts2[j][1] - pts2[j - 1][1]); j--; }
          i0 = j;
          d = 0; j = g1;
          while (j < i1 && d < 1.5) { d += Math.hypot(pts2[j + 1][0] - pts2[j][0], pts2[j + 1][1] - pts2[j][1]); j++; }
          i1 = j;
        } else {
          let a0 = i0, a1 = i1;
          while (a0 <= a1 && !inField(pts2[a0])) a0++;
          while (a1 >= a0 && !inField(pts2[a1])) a1--;
          if (a0 <= a1) { i0 = a0; i1 = a1; }
        }
        // (and not over ground without image or outside the analysed field:
        // a stretch of more than 2 m outside it splits the line)
        const pieces4 = [];
        let cur = [], gap = [], gapLen = 0;
        for (let k = i0; k <= i1; k++) {
          const p = pts2[k];
          if (inField(p)) {
            if (gap.length) {
              if (gapLen > 2 && cur.length > 1) { pieces4.push(cur); cur = []; } else if (cur.length) for (const g of gap) cur.push(g);
              gap = []; gapLen = 0;
            }
            cur.push(p);
          } else {
            if (gap.length) gapLen += Math.hypot(p[0] - gap[gap.length - 1][0], p[1] - gap[gap.length - 1][1]);
            gap.push(p);
          }
        }
        if (cur.length > 1) pieces4.push(cur);
        // (a short piece without any of its own pecans, cut off by a bend of
        // the field edge, is left out: no line where no pecan is)
        const pieceLen = (pc) => { let L = 0; for (let k = 1; k < pc.length; k++) L += Math.hypot(pc[k][0] - pc[k - 1][0], pc[k][1] - pc[k - 1][1]); return L; };
        lines.set(number, ends === "edge" && pieces4.length > 1 ? pieces4.filter((pc) => pc.some(own) || pieceLen(pc) >= 2 * rowSpacing) : pieces4);
        continue;
      }
      lines.set(number, i1 > i0 ? [pts2.slice(i0, i1 + 1)] : []);
    }

    // Each crown is crossed by its own line only (the grower: "the canopy
    // they pass through 3 diagonals means 3 canopies"). Where a crown
    // reaches over the line of the next diagonal (a big crown spreading
    // toward an empty place, or the edge between two crowns lying off the
    // lines), the part over that line, and within lineClearM (0.3 m) of it,
    // goes to the crown of that line it touches; canopy no such crown
    // touches stays where it is (a crown spreading over an empty place: that
    // line moved off it, above). (A crown that would lose over 40 % is left
    // as it is and counted.)
    const lineClear = { crowns_cut: 0, m2_to_the_crown_of_that_line: 0, m2_cut_off: 0, crowns_left_as_they_are: 0 };
    if (latticeMode && opts.lineClear !== false) {
      const clr = opts.lineClearM ?? 0.3;
      const drawnS = new Map();
      for (const [number, list] of lines) {
        const s = samples.get(number);
        if (!s || !list.length) continue;
        const on = new Uint8Array(s.u.length);
        for (const pc of list) for (const p of pc) { const i = Math.round(V(p) / STEP) - s.k0; if (i >= 0 && i < on.length) on[i] = 1; }
        drawnS.set(number, on);
      }
      const drawnAt = (number, k) => { const s = samples.get(number), on = drawnS.get(number); if (!s || !on) return null; const i = k - s.k0; return i >= 0 && i < on.length && on[i] ? s.u[i] : null; };
      const ownAt = (number, k) => { const s = samples.get(number); if (!s) return null; const i = k - s.k0; return i >= 0 && i < s.u.length ? s.u[i] : null; };
      const cutPx = new Map();   // label -> [pixel, line number]
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !pos[t] || !diagonal[t]) continue;
        const L = t + 1, d = diagonal[t], bb = box[L];
        if (!bb || !(bb[2] >= bb[0])) continue;
        const mine = [];
        let all = 0;
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
          const i = y * w + x;
          if (labels[i] !== L) continue;
          all++;
          const X = (x + 0.5) * pixel, Y = (h - y - 0.5) * pixel, u = U([X, Y]), k = Math.round(V([X, Y]) / STEP);
          const u0 = ownAt(d, k);
          if (u0 === null) continue;
          for (const dir of [-1, 1]) {
            let un = null, nb = 0;
            for (let j = 1; j <= 2 && un === null; j++) { nb = d + dir * j; un = drawnAt(nb, k); }
            if (un === null) continue;
            const side = Math.sign(un - u0);
            if (side && (u - un) * side > -clr) { mine.push([i, nb]); break; }
          }
        }
        if (!mine.length) continue;
        if (mine.length > 0.4 * all) { lineClear.crowns_left_as_they_are++; continue; }
        cutPx.set(L, mine);
      }
      for (const [L, mine] of cutPx) {
        lineClear.crowns_cut++;
        const set = new Map(mine);
        for (const [i] of mine) labels[i] = 0;
        // (to the crown of that line it touches, grown in from its edge)
        const st = [];
        const nb4 = (i) => { const x = i % w; return [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]; };
        for (const [i, nb] of mine) for (const j of nb4(i)) {
          if (j < 0 || j >= n) continue;
          const M = labels[j];
          if (M && M !== L && aliveAll[M - 1] && diagonal[M - 1] === nb) { labels[i] = M; st.push(i); break; }
        }
        while (st.length) {
          const i = st.pop(), M = labels[i];
          for (const j of nb4(i)) if (j >= 0 && j < n && set.has(j) && !labels[j] && set.get(j) === diagonal[M - 1]) { labels[j] = M; st.push(j); }
        }
        // (canopy no crown of that line touches stays with this crown: real
        // canopy is never cut off the map - the grower: "make real
        // segmentation, not imaginary")
        let kept = 0;
        for (const [i] of mine) {
          const M = labels[i];
          if (M) {
            area2[L]--; area2[M]++;
            const x = i % w, y = (i / w) | 0, bt = box[M];
            if (x < bt[0]) bt[0] = x; if (y < bt[1]) bt[1] = y; if (x > bt[2]) bt[2] = x; if (y > bt[3]) bt[3] = y;
            lineClear.m2_to_the_crown_of_that_line += area;
          } else { labels[i] = L; kept++; }
        }
        if (kept) lineClear.crowns_left_as_they_are++;
        if (kept === mine.length) lineClear.crowns_cut--;
      }
      lineClear.m2_to_the_crown_of_that_line = Math.round(lineClear.m2_to_the_crown_of_that_line * 10) / 10;
      delete lineClear.m2_cut_off;
    }

    // Off-grid crowns take the diagonal whose line runs through them.
    const hits = new Map();
    for (const [number, list] of lines) for (const piece of list) for (const [x, y] of piece) {
      const l = labelAt(x, y);
      if (l <= 0) continue;
      const m = hits.get(l) || new Map();
      m.set(number, (m.get(number) || 0) + 1);
      hits.set(l, m);
    }
    for (let t = 0; t < total; t++) {
      if (!aliveAll[t] || pos[t]) continue;
      if (preAssigned[t]) {
        if (latticeMode) continue;   // its planting position decides
        // joined its line before it was drawn; only if that line was pushed
        // off it (to keep the lines apart) and another runs through it, it
        // takes that one
        const m = hits.get(t + 1);
        if (m && m.size && !m.has(diagonal[t])) { diagonal[t] = [...m.entries()].reduce((p, q) => (q[1] > p[1] ? q : p))[0]; preAssigned[t] = 2; }
        continue;
      }
      const m = hits.get(t + 1);
      if (m && m.size) { diagonal[t] = [...m.entries()].reduce((p, q) => (q[1] > p[1] ? q : p))[0]; continue; }
      let best = 0, bestD = Infinity;
      for (const [number, list] of lines) for (const piece of list) for (let s = 0; s < piece.length; s += 4) {
        const d = Math.hypot(piece[s][0] - pts[t][0], piece[s][1] - pts[t][1]);
        if (d < bestD) { bestD = d; best = number; }
      }
      diagonal[t] = best;
    }

    // Off-grid crowns take the colour opposite to the crowns next to them
    // along the row (nearest crown on each side within 1.5 tree spacings).
    const parity = (d) => Math.abs(d) % 2;
    let recoloured = 0;
    if (!latticeMode) {
      const drawnLines = [...lines.entries()].filter(([, list]) => list.length);
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || pos[t] || !diagonal[t] || preAssigned[t]) continue;
        const ut = U(knots[t]), vt = V(knots[t]);
        let left = -1, right = -1, dl = Infinity, dr = Infinity;
        for (let s = 0; s < total; s++) {
          if (s === t || !aliveAll[s] || !diagonal[s]) continue;
          const du = U(knots[s]) - ut, dv = V(knots[s]) - vt;
          if (Math.abs(dv) >= 0.4 * rowSpacing || du === 0 || Math.abs(du) > 1.5 * inRow) continue;
          if (du > 0 && du < dr) { dr = du; right = s; }
          if (du < 0 && -du < dl) { dl = -du; left = s; }
        }
        const sides = [left, right].filter((s) => s >= 0).map((s) => parity(diagonal[s]));
        if (!sides.length || sides.some((p) => p !== sides[0]) || parity(diagonal[t]) !== sides[0]) continue;
        let best = 0, bestD = Infinity;
        for (const [number, list] of drawnLines) {
          if (parity(number) === sides[0]) continue;
          for (const piece of list) for (let s = 0; s < piece.length; s += 2) {
            const d = Math.hypot(piece[s][0] - pts[t][0], piece[s][1] - pts[t][1]);
            if (d < bestD) { bestD = d; best = number; }
          }
        }
        if (best) { diagonal[t] = best; recoloured++; }
      }
    }

    // Check (the planting rule): neighbouring crowns along every row must
    // have opposite colours.
    let rowPairs = 0, rowSame = 0;
    const byRow = new Map();
    for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) {
      if (!byRow.has(pos[t][1])) byRow.set(pos[t][1], []);
      byRow.get(pos[t][1]).push(t);
    }
    for (const list of byRow.values()) {
      list.sort((p, q) => pos[p][0] - pos[q][0]);
      for (let k = 1; k < list.length; k++) {
        // (planting rule: trees on NEIGHBOURING planting positions; across a
        // missing tree the two trees have the same colour by design)
        if (latticeMode && pos[list[k]][0] - pos[list[k - 1]][0] !== 1) continue;
        rowPairs++;
        if (parity(diagonal[list[k]]) === parity(diagonal[list[k - 1]])) rowSame++;
      }
    }
    // Check (the planting grid): two trees near each other must be as many
    // grid steps apart as their numbers say (along the row and across), so
    // no diagonal slips by a tree anywhere.
    let slipPairs = 0, slips = 0, acrossSame = 0, acrossPairs = 0;
    const checkPlace = new Uint8Array(total);
    {
      const Ic = inv2(a, b);
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !pos[t]) continue;
        if (latticeInfo && !young[t] && !inferred[t]) {
          // the middle of the crown must be on its own place (within half a
          // grid step), else it belongs to a neighbouring place
          slipPairs++;
          const phM = phaseAt(mids[t][0], mids[t][1]);
          const fu = Ic[0][0] * mids[t][0] + Ic[0][1] * mids[t][1] - phM[0] - pos[t][0];
          const fv = Ic[1][0] * mids[t][0] + Ic[1][1] * mids[t][1] - phM[1] - pos[t][1];
          if (Math.abs(fu) > 0.5 || Math.abs(fv) > 0.5) slips++;
          // (a crown whose middle is nearly halfway to an EMPTY next place:
          // from the image alone the trunk may stand on either place, so it
          // is marked for a look in the field; toward a place with its own
          // tree there is no doubt)
          // (its top, over the trunk, leaning the same way: a crown that only
          // spread into the gap keeps its top over its own place)
          if (Math.abs(fu) > 0.45 && t < count) {
            const nb = siteT.get((pos[t][0] + Math.sign(fu)) + "," + pos[t][1]);
            const phT = phaseAt(pts[t][0], pts[t][1]);
            const fuT = Ic[0][0] * pts[t][0] + Ic[0][1] * pts[t][1] - phT[0] - pos[t][0];
            if ((nb === undefined || !aliveAll[nb]) && Math.sign(fuT) === Math.sign(fu) && Math.abs(fuT) > 0.3) checkPlace[t] = 1;
          }
        }
        for (const [dp, dq] of [[1, 0], [2, 0], [0, 1], [1, 1], [-1, 1]]) {
          const s = siteT.get((pos[t][0] + dp) + "," + (pos[t][1] + dq));
          if (s === undefined || !aliveAll[s]) continue;
          if (dp === 0 && dq === 1) { acrossPairs++; if (parity(diagonal[t]) === parity(diagonal[s])) acrossSame++; }
          if (latticeInfo || young[t] || young[s] || inferred[t] || inferred[s]) continue;
          slipPairs++;
          const ex = pts[s][0] - pts[t][0] - dp * a[0] - dq * b[0], ey = pts[s][1] - pts[t][1] - dp * a[1] - dq * b[1];
          if (Math.abs(Ic[0][0] * ex + Ic[0][1] * ey) > 0.5 || Math.abs(Ic[1][0] * ex + Ic[1][1] * ey) > 0.5) slips++;
        }
      }
    }
    // Check (equal spacing, as planted): in every row the trees the same
    // distance apart (a straight line fitted along the row), the rows the
    // same distance apart, and which rows were planted shifted along from
    // their neighbours (their places follow their own trees).
    let plantingCheck = null;
    if (latticeInfo) {
      const ah = [a[0] / inRow, a[1] / inRow], ac = [-ah[1], ah[0]];
      const rowsM = new Map();
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !pos[t] || young[t] || inferred[t]) continue;
        const m = mids[t];
        if (!rowsM.has(pos[t][1])) rowsM.set(pos[t][1], []);
        rowsM.get(pos[t][1]).push([pos[t][0], m[0] * ah[0] + m[1] * ah[1], m[0] * ac[0] + m[1] * ac[1]]);
      }
      // straight line y = c0 + c1 x, robust to a few leaning crowns
      const fitLine = (X, Y) => {
        const wt = X.map(() => 1);
        let c0 = 0, c1 = 0;
        for (let it = 0; it < 6; it++) {
          let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
          X.forEach((x, k) => { const ww = wt[k]; sw += ww; sx += ww * x; sy += ww * Y[k]; sxx += ww * x * x; sxy += ww * x * Y[k]; });
          const den = sw * sxx - sx * sx;
          if (!den) break;
          c1 = (sw * sxy - sx * sy) / den; c0 = (sy - c1 * sx) / sw;
          const e = X.map((x, k) => Math.abs(Y[k] - c0 - c1 * x));
          const kk = Math.max(0.4, 1.5 * percentile(e, 50));
          e.forEach((v, k) => { wt[k] = v <= kk ? 1 : kk / v; });
        }
        return [c0, c1, X.map((x, k) => Y[k] - c0 - c1 * x)];
      };
      const spac = [], wob = [], acrossAt = [];
      for (const [q, L] of rowsM) {
        if (L.length < 6) continue;
        spac.push(Math.abs(fitLine(L.map((r) => r[0]), L.map((r) => r[1]))[1]));
        const res = fitLine(L.map((r) => r[1]), L.map((r) => r[2]))[2];
        wob.push(Math.sqrt(res.reduce((s, v) => s + v * v, 0) / res.length));
        acrossAt.push([q, percentile(L.map((r) => r[2]), 50)]);
      }
      acrossAt.sort((x, y) => x[0] - y[0]);
      const gaps = [];
      for (let k = 1; k < acrossAt.length; k++) gaps.push(Math.abs(acrossAt[k][1] - acrossAt[k - 1][1]) / (acrossAt[k][0] - acrossAt[k - 1][0]));
      const ft = (m) => Math.round((m / 0.3048) * 100) / 100;
      const stats = (v) => (v.length ? { median: ft(percentile(v, 50)), min: ft(Math.min(...v)), max: ft(Math.max(...v)) } : null);
      const rs = latticeInfo.rowShift || [];
      const medShift = percentile(rs.map((r) => r.shift), 50) || 0;
      const minJ0 = Math.min(...pos.filter(Boolean).map((p) => p[1]));
      plantingCheck = {
        rows_checked: spac.length,
        in_row_ft: stats(spac),
        row_gap_ft: stats(gaps),
        row_wobble_m: wob.length ? percentile(wob, 50) : null,
        rows_shifted_along: rs.filter((r) => Math.abs(r.shift - medShift) >= 0.25)
          .map((r) => ({ row: r.q - minJ0 + 1, trees: r.trees, shift_ft: ft((r.shift - medShift) * inRow) }))
          .sort((x, y) => x.row - y.row),
        places_set_by_own_row: latticeInfo.placesMovedByRows || 0,
      };
    }
    let crossedOwn = 0, onGrid = 0;
    for (let t = 0; t < total; t++) {
      if (!aliveAll[t] || !pos[t]) continue;
      onGrid++;
      if ((hits.get(t + 1) || new Map()).has(diagonal[t])) crossedOwn++;
    }

    // Tree height (DSM) of every crown.
    let heights = null;
    if (chm) {
      await step("Tree height of every crown …");
      const values = Array.from({ length: total + 1 }, () => []);
      for (let i = 0; i < n; i++) { const l = labels[i]; if (l && Number.isFinite(chm[i])) values[l].push(chm[i]); }
      heights = values.map((v) => (v.length ? {
        median: percentile(v, 50), p90: percentile(v, 90), top: percentile(v, 99),
        mean: v.reduce((s, x) => s + x, 0) / v.length,
      } : null));
    }

    // Empty planting places inside the planted rows (between the first and
    // last tree of each row, in the part analysed), each with the colour of
    // its place: on the map a row then reads ODD, EVEN, ODD ... also across
    // a missing tree (the two trees either side of it share a colour, and
    // the place between them shows the other one).
    const emptyPlaces = [];
    let dotsUnderCanopy = 0;
    if (latticeMode && latticeInfo) {
      const placed = pos.filter(Boolean);
      const minI0 = Math.min(...placed.map((p) => p[0])), minJ0 = Math.min(...placed.map((p) => p[1]));
      const offSites = new Set();
      for (const [t, [pp, qq]] of offPos) if (aliveAll[t]) offSites.add(pp + "," + qq);
      const span = new Map();
      for (let t = 0; t < total; t++) if (aliveAll[t] && pos[t]) {
        const [p, q] = pos[t], r = span.get(q);
        span.set(q, r ? [Math.min(r[0], p), Math.max(r[1], p)] : [p, p]);
      }
      for (const [q, [lo, hi]] of span) for (let p = lo + 1; p < hi; p++) {
        const key = p + "," + q;
        if (siteT.has(key) || offSites.has(key)) continue;
        // (in a block thinned before, the places emptied by that thinning are
        // no missing trees: only its own places without a tree are)
        {
          const zr = zoneRows.get(q);
          const par = Math.abs(numberOf(p * stepDir[1] - q * stepDir[0])) % 2;
          if (zr && zr.some((s) => p > s.lo && p < s.hi && par !== s.par)) continue;
        }
        const xy = spotOnGrid(p, q);
        if (!xy || !validAt(xy[0], xy[1])) continue;
        // (only where its diagonal is drawn: at the very edge of the image a
        // diagonal may start just past the place)
        const dnum = numberOf(p * stepDir[1] - q * stepDir[0]), dl = lines.get(dnum);
        if (!dl || !dl.length) continue;
        // (a dot still under canopy: a pecan there that got no crown of its
        // own - should not happen; counted as a check)
        let tot = 0, cov = 0;
        {
          const rc = Math.max(1.5 * pixel, 0.12 * len(a)), rp = Math.ceil(rc / pixel);
          const c0 = Math.floor(xy[0] / pixel), r0 = h - 1 - Math.floor(xy[1] / pixel);
          for (let dy = -rp; dy <= rp; dy++) for (let dx = -rp; dx <= rp; dx++) {
            if ((dx * dx + dy * dy) * pixel * pixel > rc * rc) continue;
            const yy = r0 + dy, xx = c0 + dx;
            if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
            tot++;
            if (labels[yy * w + xx]) cov++;
          }
        }
        const underCanopy = tot > 0 && cov >= 0.5 * tot;
        if (underCanopy) dotsUnderCanopy++;
        emptyPlaces.push({ x: xy[0], y: xy[1], grid_row: q - minJ0 + 1, grid_tree: p - minI0 + 1, diagonal: numberOf(p * stepDir[1] - q * stepDir[0]), under_canopy: underCanopy });
      }
    }

    // A crown drawn as pieces apart (Register R10 P37: a young tree, and a
    // strip of canopy 5 m off between two grown crowns; R6 P21: a piece in
    // the side of the big tree beside it): a piece apart from the body of
    // the crown - the part at its planting place - that touches another
    // crown is canopy of that tree, and is drawn with it. The canopy stays
    // as it is in the photo. (A piece within 0.5 m of the body stays; so
    // does one its own line runs through when that line misses the body.)
    let piecesGiven = 0, piecesGivenM2 = 0, youngAtDotLeft = 0;
    if (opts.piecesApart !== false) {
      const nearPx = Math.max(1, Math.round(0.5 / pixel));
      for (let t = 0; t < total; t++) {
        if (!aliveAll[t] || !(area2[t + 1] > 0)) continue;
        const L = t + 1, bb = box[L];
        if (!bb || !(bb[2] >= bb[0])) continue;
        const bw = bb[2] - bb[0] + 1, bh = bb[3] - bb[1] + 1;
        const comp = new Int32Array(bw * bh).fill(-1), sizes = [];
        for (let y = bb[1]; y <= bb[3]; y++) for (let x = bb[0]; x <= bb[2]; x++) {
          const li = (y - bb[1]) * bw + (x - bb[0]);
          if (labels[y * w + x] !== L || comp[li] >= 0) continue;
          const id = sizes.length, st = [li];
          let cnt = 0;
          comp[li] = id;
          while (st.length) {
            const c = st.pop(), cx = c % bw, cy = (c - cx) / bw;
            cnt++;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx, ny = cy + dy;
              if (nx < 0 || ny < 0 || nx >= bw || ny >= bh) continue;
              const ni = ny * bw + nx;
              if (comp[ni] >= 0 || labels[(ny + bb[1]) * w + nx + bb[0]] !== L) continue;
              comp[ni] = id;
              st.push(ni);
            }
          }
          sizes.push(cnt);
        }
        if (sizes.length < 2) continue;
        // (the body: the piece at its planting place - nearest its dot -
        // else the biggest)
        let body = sizes.indexOf(Math.max(...sizes)), bodyDotM = Infinity;
        const S = pos[t] ? spotOnGrid(pos[t][0], pos[t][1]) : null;
        if (S) {
          const sc = Math.floor(S[0] / pixel) - bb[0], sr = h - 1 - Math.floor(S[1] / pixel) - bb[1];
          let bestD = Infinity;
          for (let i = 0; i < comp.length; i++) if (comp[i] >= 0) {
            const d = (i % bw - sc) ** 2 + (Math.floor(i / bw) - sr) ** 2;
            if (d < bestD) { bestD = d; body = comp[i]; }
          }
          bodyDotM = Math.sqrt(bestD) * pixel;
        }
        // (pieces within 0.5 m of the body)
        const dist = new Int16Array(bw * bh).fill(-1), qu = [];
        for (let i = 0; i < comp.length; i++) if (comp[i] === body) { dist[i] = 0; qu.push(i); }
        const nearBody = new Set([body]);
        for (let qi = 0; qi < qu.length; qi++) {
          const c = qu[qi], cx = c % bw, cy = (c - cx) / bw;
          if (dist[c] >= nearPx) continue;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx, ny = cy + dy;
            if (nx < 0 || ny < 0 || nx >= bw || ny >= bh) continue;
            const ni = ny * bw + nx;
            if (dist[ni] >= 0) continue;
            dist[ni] = dist[c] + 1;
            if (comp[ni] >= 0) nearBody.add(comp[ni]);
            qu.push(ni);
          }
        }
        if (nearBody.size === sizes.length) continue;
        // (pieces its own line runs through, when it misses the body)
        const lineIn = new Set();
        for (const piece of lines.get(diagonal[t]) || []) for (const [x, y] of piece) {
          const c = Math.floor(x / pixel) - bb[0], r = h - 1 - Math.floor(y / pixel) - bb[1];
          if (c < 0 || r < 0 || c >= bw || r >= bh) continue;
          const id = comp[r * bw + c];
          if (id >= 0) lineIn.add(id);
        }
        if (![...lineIn].some((id) => nearBody.has(id))) for (const id of lineIn) nearBody.add(id);
        const moves = [];
        for (let id = 0; id < sizes.length; id++) {
          if (nearBody.has(id)) continue;
          const border = new Map();
          for (let i = 0; i < comp.length; i++) {
            if (comp[i] !== id) continue;
            const x = bb[0] + (i % bw), y = bb[1] + Math.floor(i / bw);
            for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
              if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
              const l2 = labels[ny * w + nx];
              if (l2 > 0 && l2 !== L && aliveAll[l2 - 1]) border.set(l2, (border.get(l2) || 0) + 1);
            }
          }
          if (border.size) moves.push([id, [...border.entries()].reduce((p, q) => (q[1] > p[1] ? q : p))[0]]);
        }
        if (!moves.length) continue;
        // (what is left a small crown - under 2 m2 - is a young tree when it
        // stands on its dot (Barber R8 P71: a sapling, a lobe of the big
        // tree beside joined to it); else its pieces stay as they are)
        if (!young[t]) {
          let keep = area2[L];
          for (const [id] of moves) keep -= sizes[id];
          if (keep * area < 2.0) {
            if (!(pos[t] && bodyDotM <= 0.25 * inRow)) continue;
            young[t] = 1;
            youngAtDotLeft++;
          }
        }
        for (const [id, to] of moves) {
          const tb = box[to];
          for (let i = 0; i < comp.length; i++) {
            if (comp[i] !== id) continue;
            const x = bb[0] + (i % bw), y = bb[1] + Math.floor(i / bw);
            labels[y * w + x] = to;
            if (x < tb[0]) tb[0] = x;
            if (y < tb[1]) tb[1] = y;
            if (x > tb[2]) tb[2] = x;
            if (y > tb[3]) tb[3] = y;
          }
          area2[to] += sizes[id];
          area2[L] -= sizes[id];
          piecesGiven++;
          piecesGivenM2 += sizes[id] * area;
        }
      }
    }
    if (opts.debugSnap) opts.debugSnap("8 before outlines", labels, w, h, pixel, (l) => [pos[l - 1], aliveAll[l - 1], young[l - 1]]);   // testing only
    // ---------------- polygons
    await step("Outlining the crowns …");
    const crowns = [];
    const minI = Math.min(...pos.filter(Boolean).map((p) => p[0])), minJ = Math.min(...pos.filter(Boolean).map((p) => p[1]));
    for (let t = 0; t < total; t++) {
      if (!aliveAll[t] || !(area2[t + 1] * area >= 2.0 || (young[t] && area2[t + 1] > 0))) continue;
      const polys = tracePolygons(labels, w, t + 1, box[t + 1]).map((poly) =>
        poly.map((ring) => {
          let s = simplifyRing(ring.concat([ring[0]]), 0.6);
          // (rounded off like a real crown edge, not the pixel staircase)
          if (opts.smoothOutlines !== false) s = simplifyRing(smoothRing(s, 2), 0.08);
          return s.map(([cx, cy]) => [Math.round(cx * pixel * 100) / 100, Math.round((h - cy) * pixel * 100) / 100]);
        }));
      if (!polys.length) continue;
      const flags = [];
      if (!pos[t]) flags.push("OFF_GRID");
      if (inferred[t]) flags.push("INFERRED_FROM_SPACING");
      if (young[t]) flags.push("YOUNG_TREE");
      if (t >= count && extra[t - count] && extra[t - count].hidden) flags.push("CUT_FROM_NEIGHBOUR");
      if (pieces[t] > 1) flags.push("MERGED_SPLIT_CROWN");
      if (alt.moved[t]) flags.push("MOVED_ACROSS_GAP");
      if (checkPlace[t]) flags.push("CHECK_PLACE");
      if (thinnedT[t]) flags.push("THINNED_BEFORE");
      const hgt = heights && heights[t + 1];
      crowns.push({
        id: "C" + String(t + 1).padStart(5, "0"),
        polys,
        area: area2[t + 1] * area,
        diagonal: diagonal[t],
        top: knots[t],
        grid_row: pos[t] ? pos[t][1] - minJ + 1 : null,
        grid_tree: pos[t] ? pos[t][0] - minI + 1 : null,
        flags: flags.join(";"),
        height_median_m: hgt ? hgt.median : null,
        height_p90_m: hgt ? hgt.p90 : null,
        height_top_m: hgt ? hgt.top : null,
        height_mean_m: hgt ? hgt.mean : null,
      });
    }
    let fieldPixels = 0, canopyPixels = 0;
    for (let i = 0; i < n; i++) { fieldPixels += valid[i]; canopyPixels += mask[i]; }
    const bearing = (v) => ((Math.atan2(v[0], v[1]) * 180) / Math.PI + 360) % 180;
    // The planting places on each line: where it crosses the middle of each
    // row - the place where the pecan should be by the spacing - with the
    // pecan standing there (none: an empty place).
    // [x, y, grid_row, grid_tree, crown id or null]
    const linePlaces = new Map();
    for (const [number, pieces3] of lines) {
      const sp = placesOf.get(number);
      if (!sp || !pieces3.length || !byDiag.has(number)) continue;
      const out2 = [];
      for (const s of sp) {
        let hit = null;
        for (const pc of pieces3) {
          for (let k = 1; k < pc.length && !hit; k++) {
            const va = V(pc[k - 1]), vb = V(pc[k]);
            if (va === vb || (va - s.v) * (vb - s.v) > 0) continue;
            const f = (s.v - va) / (vb - va);
            hit = [pc[k - 1][0] + f * (pc[k][0] - pc[k - 1][0]), pc[k - 1][1] + f * (pc[k][1] - pc[k - 1][1])];
          }
          if (hit) break;
        }
        if (!hit) continue;
        let t = siteT.get(s.p + "," + s.r);
        if (t === undefined || !aliveAll[t] || diagonal[t] !== number) {
          const l = labelAt(hit[0], hit[1]);
          t = l > 0 && diagOfLabel[l] === number ? l - 1 : undefined;
        }
        // (then the place by the planting grid itself, for checks)
        const gxy = toXY(s.u, s.v);
        out2.push([+hit[0].toFixed(2), +hit[1].toFixed(2), s.r - minJ + 1, s.p - minI + 1, t === undefined ? null : "C" + String(t + 1).padStart(5, "0"), +gxy[0].toFixed(2), +gxy[1].toFixed(2)]);
      }
      linePlaces.set(number, out2);
    }
    return {
      crowns,
      // (guide: a diagonal with no tree in the rows analysed, drawn on through
      // the rows left out so the lines cover the whole field)
      diagonals: [...lines.entries()].map(([number, pieces3]) => (byDiag.has(number) ? { number, pieces: pieces3, places: linePlaces.get(number) || [] } : { number, pieces: pieces3, guide: true })),
      // empty planting places in the planted rows (x, y in metres), each with
      // the diagonal (so the colour) of its place
      empty_places: emptyPlaces,
      settings: {
        in_row_spacing_m: inRow,
        grid_vectors_m: { in_row: a, across: b },
        row_spacing_m: rowSpacing,
        row_bearing_deg: bearing(a),
        diagonal_bearing_deg: bearing(vector),
        diagonal_image_angle_deg: angle(vector),
        diagonal_spacing_m: pitch,
        diagonal_count: lines.size,
        diagonal_style: diagStyle,
        alternate_along_rows: opts.alternateRows !== false,
        crowns_moved_across_gap: alt.moved.reduce((s, v, t) => s + (v && aliveAll[t] ? 1 : 0), 0),
        diagonal_extra_steps_from_moves: alt.extraSteps,
        off_grid_crowns_recoloured_to_alternate: recoloured,
        young_trees_added: crowns.filter((c) => /YOUNG_TREE/.test(c.flags)).length,
        // planting-position search: spots found on / halfway between positions
        young_grid_search: gridSearch && {
          grid_matches_design: gridSearch.gridOk, positions_searched: gridSearch.on, found_on_positions: gridSearch.onFound,
          between_searched: gridSearch.between, found_between: gridSearch.betweenFound, offset_row_trees: gridSearch.runs,
          counted: gridSearch.counted, young_trees_added: gridSearch.added,
        },
        young_row_walk: rowWalk,
        young_dark_search: darkSearch,
        young_dark_walk: darkWalk,
        young_half_shade_walk: midWalk,
        young_leaf_walk: leafWalk,
        overhang_not_split: overhangKept,
        young_on_strip_check: youngStrip,
        young_flat_patches_not_counted: youngFlat,
        young_saplings_on_their_planting_place: youngOnPlace,
        young_saplings_found_right_on_their_dot: saplingsOnDots,
        young_standing_on_their_place: standingYoung,
        small_crowns_settled: smallSettled,
        crowns_cleared_off_the_next_line: lineClear,
        young_with_own_top_beside_big_crowns: youngOwnTop,
        hidden_pecans_cut_out_of_big_crowns: hiddenSplit,
        not_pecan_off_grid: notPecan,
        thinned_before: rowRule,
        grass_at_crown_edges: grassTrim,
        dark_ground_between_crowns_left_out: darkGround,
        crowns_kept_in_their_own_row: rowBand,
        young_slivers_of_big_crowns_not_counted: youngSliver,
        young_tiny_without_height_not_counted: youngTiny,
        young_full_resolution: fineSearch && {
          positions_searched: fineSearch.on, found_on_positions: fineSearch.onFound,
          between_searched: fineSearch.between, found_between: fineSearch.betweenFound, offset_row_trees: fineSearch.runs,
          counted: fineSearch.counted, young_trees_added: fineSearch.added, bare_soil: fineSearch.bare_soil,
        },
        line_points_moved_to_avoid_crossing: linesMoved,
        row_neighbours: rowPairs,
        row_neighbours_same_colour: rowSame,
        colour_rule: latticeMode ? "planting_position" : "alternate_trees",
        across_row_neighbours: acrossPairs,
        across_row_same_colour: acrossSame,
        grid_pairs_checked: slipPairs,
        grid_position_slips: slips,
        design_ft: design,
        line_style: straightLines ? (crownWave ? "centre" : "straight") : "lanes",
        line_bends_to_reach_canopy: bentToCanopy,
        straight_lines_bent_to_reach_a_crown: straightNudged,
        straight_lines_bend_most_m: Math.round(straightBendMost * 100) / 100,
        straight_lines_bent_off_a_crown_at_an_empty_place: emptyAvoided,
        lines_pulled_into_a_crown_they_missed: lastPulls,
        pulls_refused_as_they_would_take_a_line_off_a_crown: lastPullRefused,
        pieces_off_the_rows_with_no_line_not_drawn: offRowNoLine,
        pieces_apart_drawn_with_the_crown_they_touch: piecesGiven,
        m2_of_pieces_apart_drawn_with_the_crown_they_touch: Math.round(piecesGivenM2 * 10) / 10,
        of_them_young_trees_left_on_their_dot: youngAtDotLeft,
        m2_of_pieces_off_the_rows_with_no_line: Math.round(offRowNoLineM2 * 10) / 10,
        straight_lines_step_over_in_rows_planted_shifted: shiftedRowSteps,
        // (rows planted shifted along: the straight lines run on through them
        // at the place where the pecan should be by the spacing)
        rows_planted_shifted_lines_kept_straight: rowsPlantedShifted.map((r) => r - minJ + 1),
        crown_specks_joined_or_left_out: specks,
        line_gates_small_or_leaning_crowns: gateKinds,
        line_stretches_straightened_to_keep_apart: straightened,
        crown_pixels_reassigned_by_planting_place: regrown,
        crown_pixels_given_to_the_next_row: alleyFixed,
        area_analysed: areaUsed,
        rows_analysed: rowsKept,
        lattice_fit: latticeInfo,
        planting_check: plantingCheck,
        // earlier thinning: the family (EVEN / ODD) it took out, which the
        // new thinning continues
        established_thinning: established && {
          bare_positions: established.bare_positions, counts: established.counts,
          style: thinnedClass ? thinnedClass.style : null, share: thinnedClass ? thinnedClass.share : null,
          rows: thinnedClass && !thinnedClass.whole ? thinnedClass.rows : null,
          family: thinnedClass && thinnedClass.style === diagStyle ? (mod2(thinnedClass.cls - first) === 0 ? "ODD" : "EVEN") : null,
        },
        inferred_rejected_bare: bareKept,
        crowns_moved_to_place_of_their_middle: replaced + replacedLate,
        crowns_kept_on_their_own_dot_covering_two_dots: replaceKeptOnOwnDot,
        empty_dots_still_under_canopy: dotsUnderCanopy,
        crowns_cut_between_their_diagonals: diagCells,
        grass_at_the_foot_of_grown_crowns: footGrass,
        scraps_at_the_image_edge_not_counted: edgeScraps,
        crown_parts_apart_in_the_grass_not_counted: apart,
        bush_beside_the_tree_left_out: bushSide,
        tall_sunlit_leaves_added: tallAdded,
        young_off_the_planted_strip_not_counted: youngOffStrip,
        crowns_crossed_by_their_diagonal: onGrid ? crossedOwn / onGrid : null,
      },
      segmentation: {
        rgb_canopy_m2: rgbCanopyM2,
        elevation,
        cast_shadow: { used: opts.removeShadow !== false, shadow_removed_m2: shadowRemoved },
      },
      field_area_m2: fieldPixels * area,
      canopy_area_m2: canopyPixels * area,
      grid: { width: w, height: h, pixel },
      valid,
      mask: opts.returnRasters ? mask : undefined,
      labels: opts.returnRasters ? labels : undefined,
      heights: opts.returnRasters && chm ? chm : undefined,
    };
  }

  window.PecanAnalysis = {
    analyze, groundPixelSize, gridSize, countField, createGrid, sampleSurface, DETAIL_PIXELS,
    VERSION: "2026-12-13d",
  };
})();
