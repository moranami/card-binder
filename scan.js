/* Finds trading cards in a photo and identifies them, entirely on the device.
   1. Card-shaped outlines are proposed from edges at several strengths, plus even grids for cards that touch.
   2. Each outline is flattened, shrunk to a small thumbnail and projected to a short fingerprint.
   3. The fingerprint is compared with every card in scan-index.bin. Outlines that look like no card are dropped.
   Works in a page (window.CardScan) and in node (module.exports). */
(function (root) {
  const W = 32, H = 44, RATIO = 63 / 88;

  /* ---- index file: header JSON, projection, fingerprints ---- */
  function readIndex(buf) {
    const n = new DataView(buf).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const D = W * H * 3, K = head.dims, N = head.ids.length;
    let at = 4 + n;
    const i8 = len => { const a = new Int8Array(buf, at, len); at += len; return a; };
    const Vq = i8(K * D), F = i8(K * N);
    const V = new Float32Array(K * D);
    for (let k = 0; k < K; k++) for (let d = 0; d < D; d++) V[k * D + d] = Vq[k * D + d] * head.vScale[k];
    return { ids: head.ids, offset: head.offset, fScale: head.fScale, limit: head.limit, V, F, K, N, D };
  }

  /* ---- geometry ---- */
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const area = q => { let s = 0; for (let i = 0; i < q.length; i++) { const a = q[i], b = q[(i + 1) % q.length]; s += a[0] * b[1] - b[0] * a[1]; } return s / 2; };
  /* maps the unit square to a quad (projective) */
  function homography(q) {
    const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = q;
    const dx1 = x1 - x2, dx2 = x3 - x2, sx = x0 - x1 + x2 - x3, dy1 = y1 - y2, dy2 = y3 - y2, sy = y0 - y1 + y2 - y3;
    const den = dx1 * dy2 - dx2 * dy1 || 1e-9, g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
    const a = x1 - x0 + g * x1, b = x3 - x0 + h * x3, d = y1 - y0 + g * y1, e = y3 - y0 + h * y3;
    return (u, v) => { const w = g * u + h * v + 1; return [(a * u + b * v + x0) / w, (d * u + e * v + y0) / w]; };
  }
  const grow = (q, m) => { const f = homography(q); return [f(-m, -m), f(1 + m, -m), f(1 + m, 1 + m), f(-m, 1 + m)]; };
  function inside(p, q) { let ok = true; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4]; if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0) ok = false; } return ok; }
  /* share of the smaller quad covered by the other */
  function overlap(a, b) {
    if (Math.abs(area(a)) > Math.abs(area(b))) [a, b] = [b, a];
    const f = homography(a); let n = 0;
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) if (inside(f((i + .5) / 8, (j + .5) / 8), b)) n++;
    return n / 64;
  }

  /* ---- outlines ---- */
  function shrink(img, max) {
    const s = Math.min(1, max / Math.max(img.width, img.height)), w = Math.max(1, Math.round(img.width * s)), h = Math.max(1, Math.round(img.height * s));
    const out = new Float32Array(w * h * 3), d = img.data;
    for (let y = 0; y < h; y++) {
      const y0 = Math.floor(y * img.height / h), y1 = Math.max(y0 + 1, Math.floor((y + 1) * img.height / h));
      for (let x = 0; x < w; x++) {
        const x0 = Math.floor(x * img.width / w), x1 = Math.max(x0 + 1, Math.floor((x + 1) * img.width / w));
        let r = 0, g = 0, b = 0;
        for (let v = y0; v < y1; v++) for (let u = x0; u < x1; u++) { const i = (v * img.width + u) * 4; r += d[i]; g += d[i + 1]; b += d[i + 2]; }
        const n = (y1 - y0) * (x1 - x0), o = (y * w + x) * 3; out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n;
      }
    }
    return { w, h, px: out, s: w / img.width };
  }
  function edges({ w, h, px }) {
    /* light blur, then the strongest colour channel's gradient */
    const bl = new Float32Array(px.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) s += px[(Math.min(h - 1, Math.max(0, y + j)) * w + Math.min(w - 1, Math.max(0, x + i))) * 3 + c] * (2 - Math.abs(i)) * (2 - Math.abs(j));
      bl[(y * w + x) * 3 + c] = s / 16;
    }
    const g = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = (y * w + x) * 3; let m = 0;
      for (let c = 0; c < 3; c++) { const a = bl[i + 3 + c] - bl[i - 3 + c], b = bl[i + w * 3 + c] - bl[i - w * 3 + c]; m = Math.max(m, a * a + b * b); }
      g[y * w + x] = Math.sqrt(m);
    }
    return g;
  }
  function hull(p) {
    p.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const half = pts => { const o = []; for (const q of pts) { while (o.length > 1 && (o[o.length - 1][0] - o[o.length - 2][0]) * (q[1] - o[o.length - 2][1]) - (o[o.length - 1][1] - o[o.length - 2][1]) * (q[0] - o[o.length - 2][0]) <= 0) o.pop(); o.push(q); } o.pop(); return o; };
    return half(p).concat(half(p.slice().reverse()));
  }
  /* Drop hull edges, extending their neighbours, until four sides are left. */
  function toQuad(poly) {
    poly = poly.slice();
    while (poly.length > 4) {
      let best = null;
      for (let i = 0; i < poly.length; i++) {
        const n = poly.length, a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n], d = poly[(i + 2) % n];
        const rx = b[0] - a[0], ry = b[1] - a[1], sx = c[0] - d[0], sy = c[1] - d[1], den = rx * sy - ry * sx;
        if (Math.abs(den) < 1e-6) continue;
        const t = ((d[0] - a[0]) * sy - (d[1] - a[1]) * sx) / den, u = ((d[0] - a[0]) * ry - (d[1] - a[1]) * rx) / den;
        if (t < 1 || u < 1) continue;
        const p = [a[0] + rx * t, a[1] + ry * t], add = Math.abs(area([b, p, c]));
        if (!best || add < best.add) best = { i, p, add };
      }
      if (!best) return null;
      const n = poly.length, j = (best.i + 1) % n;
      poly[best.i] = best.p; poly.splice(j, 1);
    }
    return poly.length === 4 ? poly : null;
  }
  /* Regions closed off from the photo's border by edges of at least strength t. */
  function regions(g, w, h, t, r, invert) {
    const wall = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (g[y * w + x] > t)
      for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) { const X = x + i, Y = y + j; if (X >= 0 && Y >= 0 && X < w && Y < h) wall[Y * w + X] = 1; }
    const seen = new Uint8Array(w * h), stack = new Int32Array(w * h), out = [];
    const flood = (s, open, keep) => {
      let n = 0, top = 0; const pts = keep && []; stack[top++] = s; seen[s] = 1;
      while (top) {
        const p = stack[--top], x = p % w, y = (p / w) | 0; n++;
        let rim = false;
        for (const [a, b] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
          if (a < 0 || b < 0 || a >= w || b >= h) { rim = true; continue; }
          const q = b * w + a; if (!open(q)) { rim = true; continue; }
          if (!seen[q]) { seen[q] = 1; stack[top++] = q; }
        }
        if (rim && keep) pts.push([x, y]);
      }
      return { n, pts };
    };
    if (invert) { /* areas enclosed by edges, such as the inside of one card among touching ones */
      for (let p = 0; p < w * h; p++) if (!seen[p] && !wall[p]) { const f = flood(p, q => !wall[q], true); if (f.n > w * h * .004) out.push({ ...f, pad: r }); }
    } else {      /* whatever the background can't flow into */
      for (let x = 0; x < w; x++) for (const p of [x, (h - 1) * w + x]) if (!wall[p] && !seen[p]) flood(p, q => !wall[q]);
      for (let y = 0; y < h; y++) for (const p of [y * w, y * w + w - 1]) if (!wall[p] && !seen[p]) flood(p, q => !wall[q]);
      const bg = seen.slice();
      for (let p = 0; p < w * h; p++) if (!seen[p]) { const f = flood(p, q => !bg[q], true); if (f.n > w * h * .004) out.push({ ...f, pad: -r }); }
    }
    return out;
  }
  /* turn a quad so that its first side is a short one, going clockwise */
  function upright(q) {
    if (area(q) < 0) q = q.slice().reverse();
    const a = dist(q[0], q[1]) + dist(q[2], q[3]), b = dist(q[1], q[2]) + dist(q[3], q[0]);
    return a > b ? [q[1], q[2], q[3], q[0]] : q;
  }
  function propose(img) {
    const small = shrink(img, 560), { w, h, s } = small, g = edges(small), found = [];
    const sorted = Float32Array.from(g).sort(), pct = p => sorted[Math.floor(p * (sorted.length - 1))];
    const back = q => q.map(p => [(p[0] + .5) / s, (p[1] + .5) / s]);
    const add = (q, kind) => {
      const S = q.map((p, i) => dist(p, q[(i + 1) % 4])), wide = (S[0] + S[2]) / 2, tall = (S[1] + S[3]) / 2;
      if (Math.min(...S) < 18 || Math.min(S[0], S[2]) / Math.max(S[0], S[2]) < .55 || Math.min(S[1], S[3]) / Math.max(S[1], S[3]) < .55) return;
      const ratio = wide / tall;
      const cell = (n, m) => { const f = homography(q); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const c = upright([f(i / n, j / m), f((i + 1) / n, j / m), f((i + 1) / n, (j + 1) / m), f(i / n, (j + 1) / m)]); found.push({ q: back(c), kind: n * m > 1 ? 'grid' : kind }); } };
      const off = (n, m) => { const one = ratio * m / n; return Math.min(Math.abs(Math.log(one / RATIO)), Math.abs(Math.log(one * RATIO))); };
      const single = off(1, 1) < .3, big = wide * tall > w * h * .2, fits = [];
      if (single) cell(1, 1);
      for (let n = 1; n <= 5; n++) for (let m = 1; m <= 5; m++) {
        if (n * m === 1 || n * m > 20 || wide / n < 30 || tall / m < 30) continue;
        if (single ? big && n === m && n < 4 : off(n, m) < .16) fits.push([n, m, off(n, m) + n * m * .004]);
      }
      fits.sort((a, b) => a[2] - b[2]).slice(0, 3).forEach(f => cell(f[0], f[1]));
    };
    for (const t of [8, 14, 24, 40, pct(.8), pct(.9)]) for (const r of [1, 2]) for (const inv of [false, true]) {
      if (t < 5) continue;
      for (const reg of regions(g, w, h, t, r, inv)) {
        const hl = hull(reg.pts); if (hl.length < 4) continue;
        const ha = Math.abs(area(hl)); if (ha < w * h * .006) continue;
        let q = toQuad(hl); if (!q) continue;
        const qa = Math.abs(area(q)); if (ha / qa < .86) continue;
        const side = Math.sqrt(qa); q = grow(upright(q), reg.pad / side);
        add(q, 'outline');
        if (inv) add(grow(q, .05), 'frame'); /* a card's printed frame, when touching cards hide its real edge */
      }
    }
    add([[0, 0], [w, 0], [w, h], [0, h]], 'whole');
    /* Merge near-duplicates. Outlines seen at many edge strengths come first. */
    const keep = [];
    for (const c of found) {
      const size = Math.sqrt(Math.abs(area(c.q))), near = (k, turn) => k.q.every((p, i) => dist(p, c.q[(i + turn) % 4]) < size * .05);
      const k = keep.find(k => near(k, 0) || near(k, 2));
      if (k) k.votes++; else keep.push({ ...c, votes: 1 });
    }
    keep.sort((a, b) => b.votes - a.votes || (a.kind === 'grid') - (b.kind === 'grid'));
    keep.length = Math.min(keep.length, 450);
    return keep;
  }

  /* ---- fingerprints ---- */
  /* The photo at full, half, quarter... size, so that thumbnails need few samples. */
  const levels = new WeakMap();
  function pyramid(img) {
    let l = levels.get(img); if (l) return l;
    l = [img];
    while (l.length < 6 && Math.min(l[l.length - 1].width, l[l.length - 1].height) > 90) {
      const p = l[l.length - 1], w = p.width >> 1, h = p.height >> 1, o = new Uint8ClampedArray(w * h * 4), d = p.data, row = p.width * 4;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * 2 * row + x * 8, j = (y * w + x) * 4; for (let c = 0; c < 3; c++) o[j + c] = (d[i + c] + d[i + 4 + c] + d[i + row + c] + d[i + row + 4 + c] + 2) >> 2; }
      l.push({ width: w, height: h, data: o });
    }
    levels.set(img, l); return l;
  }
  function thumb(full, q) {
    const l = pyramid(full), side = Math.min(dist(q[0], q[1]), dist(q[2], q[3])), lv = Math.min(l.length - 1, Math.max(0, Math.floor(Math.log2(side / (W * 1.7))))), img = l[lv], k = 1 / (1 << lv);
    const f = homography(q), out = new Float32Array(W * H * 3), d = img.data, iw = img.width, ih = img.height;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
        const p = f((x + (i + .5) / 2) / W, (y + (j + .5) / 2) / H);
        const u = Math.min(iw - 1, Math.max(0, Math.floor(p[0] * k))), v = Math.min(ih - 1, Math.max(0, Math.floor(p[1] * k))), o = (v * iw + u) * 4;
        r += d[o]; g += d[o + 1]; b += d[o + 2];
      }
      const o = (y * W + x) * 3; out[o] = r / 4; out[o + 1] = g / 4; out[o + 2] = b / 4;
    }
    const mean = [0, 0, 0]; for (let i = 0; i < out.length; i++) mean[i % 3] += out[i];
    let ss = 0; for (let i = 0; i < out.length; i++) { out[i] -= mean[i % 3] / (W * H); ss += out[i] * out[i]; }
    const sd = Math.sqrt(ss / out.length); for (let i = 0; i < out.length; i++) out[i] /= sd + 4;
    return { v: out, sd };
  }
  function flip(v) { const o = new Float32Array(v.length); for (let i = 0; i < W * H; i++) for (let c = 0; c < 3; c++) o[i * 3 + c] = v[(W * H - 1 - i) * 3 + c]; return o; }
  function match(ix, v, top, only) {
    const { K, D, V, F, N } = ix, z = new Float32Array(K); let len = 0;
    for (let k = 0; k < K; k++) { let s = 0; const o = k * D; for (let d = 0; d < D; d++) s += V[o + d] * v[d]; z[k] = s - ix.offset[k]; len += z[k] * z[k]; }
    len = Math.sqrt(len) * ix.fScale || 1; for (let k = 0; k < K; k++) z[k] /= len; /* unit length, as the stored ones are */
    const best = []; let worst = Infinity;
    for (let n = 0; n < (only ? only.length : N); n++) {
      const i = only ? only[n] : n, p = i * K;
      let e = 0; /* the first dimensions tell cards apart best, so most cards are ruled out early */
      for (let k = 0; k < K && e < worst; k += 8) for (let j = k; j < k + 8; j++) { const t = z[j] - F[p + j]; e += t * t; }
      if (e < worst) { let j = best.length; while (j && best[j - 1].e > e) j--; best.splice(j, 0, { i, e }); if (best.length > top) best.pop(); if (best.length === top) worst = best[top - 1].e; }
    }
    return best.map(b => ({ i: b.i, id: ix.ids[b.i], d: Math.sqrt(Math.max(0, b.e)) * ix.fScale }));
  }
  /* Best match of a quad, either way up; then nudges the outline to sharpen it. */
  function identify(ix, img, q, refine) {
    const look = (q, both, only) => {
      const t = thumb(img, q); if (t.sd < 9) return null;
      const a = match(ix, t.v, 30, only); if (!both) return { q, m: a };
      const b = match(ix, flip(t.v), 30); return b[0].d < a[0].d ? { q: [q[2], q[3], q[0], q[1]], m: b } : { q, m: a };
    };
    let best = look(q, true); if (!best || !refine) return best;
    /* nudging only has to compare with the likeliest cards, then one full look settles it */
    const only = best.m.map(m => m.i);
    for (const step of [.05, .025, .012]) for (let round = 0; round < 3; round++) {
      let moved = false;
      const f = homography(best.q), tries = [];
      for (const m of [-step, step]) tries.push([m, m, m, m], [m, 0, 0, 0], [0, m, 0, 0], [0, 0, m, 0], [0, 0, 0, m], [m, 0, -m, 0], [0, m, 0, -m]);
      for (const [l, t, r, b] of tries) { const c = look([f(-l, -t), f(1 + r, -t), f(1 + r, 1 + b), f(-l, 1 + b)], false, only); if (c && c.m[0].d < best.m[0].d) { best = c; moved = true; } }
      /* single corners, for outlines that came out skewed */
      for (let i = 0; i < 4; i++) for (const [u, v] of [[step, 0], [-step, 0], [0, step], [0, -step]]) {
        const g = homography(best.q), at = [[0, 0], [1, 0], [1, 1], [0, 1]][i], q = best.q.slice(); q[i] = g(at[0] + u, at[1] + v);
        const c = look(q, false, only); if (c && c.m[0].d < best.m[0].d) { best = c; moved = true; }
      }
      if (!moved || (round === 0 && step === .05 && best.m[0].d > ix.limit.maybe * 1.1)) break;
    }
    best = look(best.q, false);
    best.m = best.m.slice(0, 8);
    return best;
  }
  /* Many cards were reprinted with the same picture. A photo can't settle which one it is, so say so. */
  function twins(ix, m) {
    const { K, F, fScale } = ix, same = j => { let s = 0; for (let k = 0; k < K; k++) { const t = (F[m[0].i * K + k] - F[j * K + k]) * fScale; s += t * t; } return s < .57 * .57; };
    const t = m.filter((x, n) => n && same(x.i));
    return { m: [m[0], ...t, ...m.slice(1).filter(x => !t.includes(x))], twin: t.length > 0 };
  }
  /* lets the page redraw; unlike setTimeout, browsers don't slow this down when the page is in the background */
  const tick = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); });
  /* img: {width, height, data} as from getImageData. Resolves to [{q, m:[{id,d}], sure}] in reading order. */
  async function scan(ix, img, onProgress = () => {}, limit = ix.limit) {
    const cands = propose(img), hits = []; let t = Date.now();
    for (let i = 0; i < cands.length; i++) {
      const r = identify(ix, img, cands[i].q, false);
      if (r) hits.push({ ...r, first: r.m[0].d });
      if (Date.now() - t > 60) { onProgress(.5 * i / cands.length); await tick(); t = Date.now(); }
    }
    hits.sort((a, b) => a.first - b.first);
    const out = []; let misses = 0;
    for (const h of hits) {
      if (h.first > limit.maybe * 1.32 || out.length >= 40 || misses > 25) break;
      if (out.some(o => overlap(o.q, h.q) > .35)) continue;
      const r = identify(ix, img, h.q, true); if (!r || r.m[0].d > limit.maybe) { misses++; continue; }
      misses = 0;
      /* cards laid side by side: look one card over in each direction, and on from there */
      const queue = [r];
      while (queue.length && out.length < 40) {
        const a = queue.shift(); if (out.some(o => overlap(o.q, a.q) > .35)) continue;
        out.push({ q: a.q, m: a.m, sure: a.m[0].d < limit.sure });
        const f = homography(a.q);
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          let near = null;
          for (const gap of [1.01, 1.07, 1.13, 1.2, 1.28]) for (const slip of [0, -.07, .07, -.5, .5]) {
            const x = dx * gap + (dx ? 0 : slip), y = dy * (dy ? 1 + (gap - 1) * RATIO : 1) + (dx ? slip * RATIO : 0);
            const q = [f(x, y), f(x + 1, y), f(x + 1, y + 1), f(x, y + 1)], pad = dist(q[0], q[1]) * .06;
            if (q.some(p => p[0] < -pad || p[1] < -pad || p[0] > img.width + pad || p[1] > img.height + pad) || out.some(o => overlap(o.q, q) > .3)) continue;
            const r = identify(ix, img, q, false); if (r && (!near || r.m[0].d < near.m[0].d)) near = r;
          }
          if (!near || near.m[0].d > limit.maybe * 1.32) continue;
          const b = identify(ix, img, near.q, true); if (b && b.m[0].d < limit.maybe) queue.push(b);
        }
      }
      onProgress(.5 + .5 * Math.min(1, out.length / 12)); await tick();
    }
    const mid = q => [q.reduce((s, p) => s + p[0], 0) / 4, q.reduce((s, p) => s + p[1], 0) / 4], tall = out.length ? out.map(o => dist(o.q[0], o.q[3])).sort((a, b) => a - b)[out.length >> 1] : 1;
    return out.map(o => ({ ...o, ...twins(ix, o.m), c: mid(o.q) })).sort((a, b) => Math.round(a.c[1] / tall) - Math.round(b.c[1] / tall) || a.c[0] - b.c[0]);
  }
  const api = { readIndex, propose, identify, scan, homography, W, H };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.CardScan = api;
})(typeof self !== 'undefined' ? self : globalThis);
