// Point-cloud solid: the flame drawn the way a flame renderer draws it (the chaos game with
// the true FORWARD maps), kept as the points themselves, each one a small sphere.
//
// Why: the exact solid (glsl.js) walks the maps backwards and needs every map to SHRINK. A
// flame map may stretch part of space instead (log, spherical, swirl… near their centres);
// there the walk's boxes never get small and the solid shows as stacked boxes, at any depth.
// The chaos game does not care.
//
// No voxel grid: a grid smears the attractor into blobs at its cell size. Instead the points
// go into a balanced k-d tree (median split on the longest axis, LEAF points per leaf), stored
// implicitly as a heap — node n's children are 2n and 2n+1, so the GPU needs no pointers. The
// shader walks the tree to the nearest points (glsl.js buildCloudSource) and the solid is the
// union of spheres of radius r around them: detail down to the spacing of the points.
//
// Texture (RGBA8, width TEX_W, one texel per entry):
//   texels 3c … 3c+2  box of node c (heap index, root 1): lo.xyz, hi.xyz as 16-bit fractions of
//                     the root box, lo floored and hi ceiled — every decoded box holds its points
//   ptBase + 8l + j   point j of leaf l, 8-bit per axis inside the leaf's decoded box; a = colour
//
// Pure module: runs in the worker (volume-worker.js) and in node (tests).

import { resolveFlame } from './flame.js';
import { forwardMap } from './varfwd.js';
import { decodeFlame } from './flamecodec.js';

export const LEAF = 8;
export const TEX_W = 4096;
export const CLOUD_DEPTHS = [17, 18, 19, 20];                // leaves = 2^depth → 1M, 2M, 4M, 8M points
export const CLOUD_LABELS = ['1 million', '2 million', '4 million', '8 million (sharpest)'];

function rng(seed){
  let s = (seed | 0) || 0x9e3779b9;
  return () => { s ^= s << 13; s |= 0; s ^= s >>> 17; s ^= s << 5; s |= 0; return (s >>> 0) / 4294967296; };
}

// The chaos game over the resolved maps, by weight, with the flame colour blend.
function chaos(maps, weights, colors, colSpeed, rnd){
  const cum = []; let acc = 0;
  for(const w of weights){ acc += Math.max(0, w); cum.push(acc); }
  if(!(acc > 0)) return null;
  let p = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], c = 0.5, skip = 20;
  return out => {
    for(;;){
      const r = rnd() * acc;
      let k = 0; while(k < cum.length - 1 && r >= cum[k]) k++;
      const q = forwardMap(maps[k], p, rnd);
      if(!(Number.isFinite(q[0]) && Number.isFinite(q[1]) && Number.isFinite(q[2])) || Math.abs(q[0]) + Math.abs(q[1]) + Math.abs(q[2]) > 1e5){
        p = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]; skip = 20; continue;
      }
      p = q; c += (colors[k] - c) * colSpeed;
      if(skip > 0){ skip--; continue; }
      out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = c;
      return out;
    }
  };
}

// In-place quickselect on idx[a..b) by coordinate axis of P, so idx[m] is the median.
function select(idx, P, axis, a, b, m){
  let lo = a, hi = b - 1;
  while(hi > lo){
    const pv = P[idx[(lo + hi) >> 1] * 3 + axis];
    let i = lo, j = hi;
    while(i <= j){
      while(P[idx[i] * 3 + axis] < pv) i++;
      while(P[idx[j] * 3 + axis] > pv) j--;
      if(i <= j){ const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
    }
    if(m <= j) hi = j; else if(m >= i) lo = i; else break;
  }
}

const Q16 = 65535;
const q16lo = (v, lo, ext) => ext > 0 ? Math.max(0, Math.min(Q16, Math.floor((v - lo) / ext * Q16))) : 0;
const q16hi = (v, lo, ext) => ext > 0 ? Math.max(0, Math.min(Q16, Math.ceil((v - lo) / ext * Q16))) : Q16;

// text: the flame (flamecodec JSON). opts: { depth (CLOUD_DEPTHS entry), size, colSpeed, seed }.
// Returns null for an empty flame.
export function buildCloud(text, opts = {}, progress = () => {}){
  const D = CLOUD_DEPTHS.includes(opts.depth) ? opts.depth : 19;
  const nLeaf = 2 ** D, N = nLeaf * LEAF;
  const size = Math.max(0.1, Math.min(8, opts.size ?? 1));
  const colSpeed = Math.max(0, Math.min(1, opts.colSpeed ?? 0.5));
  const flame = decodeFlame(text);
  const maps = resolveFlame(flame);
  if(!maps.length) return null;
  const weights = maps.map(m => { const x = flame.maps[m.srcIndex] || {}; return Number.isFinite(x.weight) ? x.weight : 1; });
  const colors = maps.map(m => { const x = flame.maps[m.srcIndex] || {}; return Number.isFinite(x.color) ? x.color : 0.5; });
  const rnd = rng(opts.seed ?? 12345);
  const next = chaos(maps, weights, colors, colSpeed, rnd);
  if(!next) return null;
  const pt = [0, 0, 0, 0];

  // 1. bounds that ignore the rare far stray (0.01 / 99.99 percentiles of a warm-up, + margin)
  const W = 100000, sx = new Float32Array(W), sy = new Float32Array(W), sz = new Float32Array(W);
  for(let i = 0; i < W; i++){ next(pt); sx[i] = pt[0]; sy[i] = pt[1]; sz[i] = pt[2]; }
  const pct = (a, q) => { const s = Float32Array.from(a).sort(); return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))]; };
  const blo = [pct(sx, 0.0001), pct(sy, 0.0001), pct(sz, 0.0001)];
  const bhi = [pct(sx, 0.9999), pct(sy, 0.9999), pct(sz, 0.9999)];
  for(let a = 0; a < 3; a++){ const m = (bhi[a] - blo[a]) * 0.1 + 1e-6; blo[a] -= m; bhi[a] += m; }

  // 2. the points (strays outside the bounds are replaced by the next point)
  const P = new Float32Array(N * 3), C = new Float32Array(N);
  for(let i = 0; i < N;){
    next(pt);
    if(pt[0] < blo[0] || pt[1] < blo[1] || pt[2] < blo[2] || pt[0] > bhi[0] || pt[1] > bhi[1] || pt[2] > bhi[2]) continue;
    P[i * 3] = pt[0]; P[i * 3 + 1] = pt[1]; P[i * 3 + 2] = pt[2]; C[i] = pt[3];
    i++;
    if((i & 262143) === 0) progress(0.5 * i / N);
  }

  // 3. the k-d tree: node c (heap index, root 1) owns idx[a..b); its children split it in half
  //    at the median of its longest axis. Boxes are exact here, quantized in step 4.
  const idx = new Uint32Array(N); for(let i = 0; i < N; i++) idx[i] = i;
  const nNode = 2 * nLeaf;                     // heap indices 1 … 2·nLeaf−1
  const box = new Float32Array(nNode * 6);
  const fit = (c, a, b) => {
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for(let i = a; i < b; i++){
      const o = idx[i] * 3, x = P[o], y = P[o + 1], z = P[o + 2];
      if(x < x0) x0 = x; if(x > x1) x1 = x; if(y < y0) y0 = y; if(y > y1) y1 = y; if(z < z0) z0 = z; if(z > z1) z1 = z;
    }
    const o = c * 6; box[o] = x0; box[o + 1] = y0; box[o + 2] = z0; box[o + 3] = x1; box[o + 4] = y1; box[o + 5] = z1;
  };
  fit(1, 0, N);
  for(let level = 0; level < D; level++){
    const first = 2 ** level, span = N >> level;
    for(let c = first; c < 2 * first; c++){
      const a = (c - first) * span, b = a + span, o = c * 6;
      const ex = box[o + 3] - box[o], ey = box[o + 4] - box[o + 1], ez = box[o + 5] - box[o + 2];
      const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      const m = a + (span >> 1);
      select(idx, P, axis, a, b, m);
      fit(2 * c, a, m); fit(2 * c + 1, m, b);
    }
    progress(0.5 + 0.4 * (level + 1) / D);
  }

  // 4. pack the boxes, 16-bit inside the root box (decoded exactly as the shader decodes them)
  const ptBase = 3 * nNode;
  const texels = ptBase + N;
  const w = TEX_W, h = Math.ceil(texels / w);
  const data = new Uint8Array(w * h * 4);
  const dec = new Float32Array(nNode * 6);
  const rlo = [box[6], box[7], box[8]], rext = [box[9] - box[6], box[10] - box[7], box[11] - box[8]];
  for(let c = 1; c < nNode; c++){
    const o = c * 6, t = c * 12;
    for(let a = 0; a < 3; a++){
      const ql = q16lo(box[o + a], rlo[a], rext[a]), qh = Math.max(ql, q16hi(box[o + 3 + a], rlo[a], rext[a]));
      data[t + 2 * a] = ql >> 8; data[t + 2 * a + 1] = ql & 255;
      data[t + 6 + 2 * a] = qh >> 8; data[t + 7 + 2 * a] = qh & 255;
      dec[o + a] = rlo[a] + ql / Q16 * rext[a]; dec[o + 3 + a] = rlo[a] + qh / Q16 * rext[a];
    }
  }
  // points, and their decoded positions (the CPU estimator uses exactly what the GPU sees)
  const Q = new Float32Array(N * 3), QC = new Float32Array(N);
  let extSum = 0;
  for(let l = 0; l < nLeaf; l++){
    const c = nLeaf + l, o = c * 6;
    extSum += Math.max(dec[o + 3] - dec[o], dec[o + 4] - dec[o + 1], dec[o + 5] - dec[o + 2]);
    for(let j = 0; j < LEAF; j++){
      const i = l * LEAF + j, s = idx[i], t = (ptBase + i) * 4;
      for(let a = 0; a < 3; a++){
        const lo = dec[o + a], ext = dec[o + 3 + a] - lo;
        const q = ext > 0 ? Math.max(0, Math.min(255, Math.round((P[s * 3 + a] - lo) / ext * 255))) : 0;
        data[t + a] = q; Q[i * 3 + a] = lo + q / 255 * ext;
      }
      const cq = Math.round(Math.max(0, Math.min(1, C[s])) * 255);
      data[t + 3] = cq; QC[i] = cq / 255;
    }
  }
  progress(1);
  // sphere radius: a fraction of the typical leaf (8 neighbouring points) size
  const spacing = extSum / nLeaf;
  const radius = Math.max(1e-6, spacing * 0.5 * size);
  const ext = Math.max(dec[9] - dec[6], dec[10] - dec[7], dec[11] - dec[8]);
  return {
    w, h, data, pts: Q, cols: QC, boxes: dec,
    meta: { depth: D, leaf: LEAF, ptBase, texW: w, texH: h, rootLo: rlo, rootExt: rext, rootHi: [dec[9], dec[10], dec[11]],
            radius, spacing, ext, points: N },
  };
}

// CPU distance (world units) to the union of spheres: exact best-first search over the same
// decoded boxes and points the GPU uses. Returns { d, col }.
export function sampleCloud(cl, p){
  const { depth, radius } = cl.meta, B = cl.boxes, Q = cl.pts, nLeaf = 2 ** depth;
  const bd = c => {
    const o = c * 6;
    const dx = Math.max(B[o] - p[0], 0, p[0] - B[o + 3]);
    const dy = Math.max(B[o + 1] - p[1], 0, p[1] - B[o + 4]);
    const dz = Math.max(B[o + 2] - p[2], 0, p[2] - B[o + 5]);
    return Math.hypot(dx, dy, dz);
  };
  let best = Infinity, col = 0.5;
  const stack = [1];
  while(stack.length){
    const c = stack.pop();
    if(bd(c) >= best) continue;
    if(c >= nLeaf){
      const l = c - nLeaf;
      for(let j = 0; j < LEAF; j++){
        const i = (l * LEAF + j) * 3;
        const d = Math.hypot(p[0] - Q[i], p[1] - Q[i + 1], p[2] - Q[i + 2]);
        if(d < best){ best = d; col = cl.cols[l * LEAF + j]; }
      }
      continue;
    }
    const a = 2 * c, b = a + 1, da = bd(a), db = bd(b);
    if(da < db){ stack.push(b, a); } else { stack.push(a, b); }
  }
  return { d: best - radius, col };
}

// Does any map stretch part of the attractor (local stretch > 1)? Then the exact solid can't
// shrink its boxes there, and the point cloud is the right solid. Measured on the attractor
// itself, with finite differences of the true forward maps.
const stretchMemo = new Map();
export function stretchesSpace(text){
  if(stretchMemo.has(text)) return stretchMemo.get(text);
  let res = false;
  try {
    const flame = decodeFlame(text), maps = resolveFlame(flame);
    if(maps.length){
      const rnd = rng(777), next = chaos(maps, maps.map(() => 1), maps.map(() => 0.5), 0.5, rnd);
      const pts = [], pt = [0, 0, 0, 0];
      for(let i = 0; i < 4000; i++){ next(pt); if(i % 4 === 0) pts.push([pt[0], pt[1], pt[2]]); }
      const h = 1e-4;
      for(const m of maps){
        if((m.vari | 0) === 0 && !((m.pvari | 0) >= 0)) continue;   // affine: resolveFlame's expand is exact
        let bad = 0;
        for(const q of pts){
          const f0 = forwardMap(m, q, rnd);
          let worst = 0;
          for(let a = 0; a < 3; a++){
            const qq = q.slice(); qq[a] += h;
            const f1 = forwardMap(m, qq, rnd);
            worst = Math.max(worst, Math.hypot(f1[0] - f0[0], f1[1] - f0[1], f1[2] - f0[2]) / h);
          }
          if(worst > 1.0) bad++;
        }
        if(bad > pts.length * 0.01){ res = true; break; }
      }
      if(!res) res = maps.some(m => (m.vari | 0) === 0 && !((m.pvari | 0) >= 0) && m.expand < 1.0);
    }
  } catch(e){ res = false; }
  if(stretchMemo.size > 64) stretchMemo.clear();
  stretchMemo.set(text, res);
  return res;
}
