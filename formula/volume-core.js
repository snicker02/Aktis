// Point-cloud solid: the flame drawn the way a flame renderer draws it (the chaos game with
// the true FORWARD maps), then turned into a distance field the GPU can march.
//
// Why: the exact solid (glsl.js) walks the maps backwards and needs every map to SHRINK. A
// flame map may stretch part of space instead (log, spherical, swirl… near their centres);
// there the walk's boxes never get small and the solid shows as stacked boxes, at any depth.
// The chaos game does not care. Steps:
//   1. bounds from a warm-up run (0.02 / 99.98 percentiles + 5%, so stray far points don't blow it up)
//   2. the chaos game bins points into a grid; a voxel with at least minHits points is solid
//   3. exact Euclidean distance to the nearest solid voxel (Felzenszwalb & Huttenlocher's
//      separable transform), carrying that voxel's flame colour along
//   4. a light blur of the distance (keeps it 1-Lipschitz, removes the voxel ripple)
//   5. packed into an RGBA8 atlas of z-slices: R,G = distance (16 bit), B = colour
// The surface is where distance = radius: the points thickened by that many voxels.
//
// Pure module: runs in the worker (volume-worker.js) and in node (tests).

import { resolveFlame } from './flame.js';
import { forwardMap } from './varfwd.js';
import { decodeFlame } from './flamecodec.js';

export const VOL_MAXD = 24;           // distance range stored, in voxels
// Neighbouring voxels' distances differ by at most 1 voxel (true of the exact transform, and
// kept by the clamp and the blur), so each partial derivative of the trilinear field is at most
// 1 per voxel and its gradient at most √3. Scaling by 1/√3 makes the field a guaranteed safe
// step for the marcher; the surface (distance = radius) doesn't move.
export const VOL_SAFE = 0.57735;
export const VOL_RES = [128, 192, 256];
const INF = 1e10;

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

// 1D squared distance transform of f (length n) into d; ia/oa carry an attribute of the nearest site.
function edt1d(f, n, d, v, z, ia, oa){
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for(let q = 1; q < n; q++){
    let r = v[k];
    let s = ((f[q] + q * q) - (f[r] + r * r)) / (2 * q - 2 * r);
    while(s <= z[k]){ k--; r = v[k]; s = ((f[q] + q * q) - (f[r] + r * r)) / (2 * q - 2 * r); }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for(let q = 0; q < n; q++){
    while(z[k + 1] < q) k++;
    const r = v[k];
    d[q] = (q - r) * (q - r) + f[r];
    oa[q] = ia[r];
  }
}

// Exact squared Euclidean distance (in voxels) to the nearest site (f = 0), with the site's
// attribute carried along. f and attr are modified in place.
export function edt3d(f, attr, nx, ny, nz){
  const n = Math.max(nx, ny, nz);
  const lf = new Float64Array(n), ld = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  const la = new Float32Array(n), lo = new Float32Array(n);
  const pass = (len, count, index) => {
    for(let a = 0; a < count; a++){
      for(let i = 0; i < len; i++){ const id = index(a, i); lf[i] = f[id]; la[i] = attr[id]; }
      edt1d(lf, len, ld, v, z, la, lo);
      for(let i = 0; i < len; i++){ const id = index(a, i); f[id] = ld[i]; attr[id] = lo[i]; }
    }
  };
  pass(nx, ny * nz, (a, i) => a * nx + i);                                             // x
  pass(ny, nx * nz, (a, i) => { const x = a % nx, zz = (a / nx) | 0; return (zz * ny + i) * nx + x; }); // y
  pass(nz, nx * ny, (a, i) => i * nx * ny + a);                                        // z
}

// Separable [1 4 6 4 1]/16 blur along each axis (clamped edges).
function blur3d(f, nx, ny, nz){
  const n = Math.max(nx, ny, nz), line = new Float32Array(n);
  const pass = (len, count, index) => {
    for(let a = 0; a < count; a++){
      for(let i = 0; i < len; i++) line[i] = f[index(a, i)];
      for(let i = 0; i < len; i++){
        const g = j => line[Math.max(0, Math.min(len - 1, j))];
        f[index(a, i)] = (g(i - 2) + 4 * g(i - 1) + 6 * g(i) + 4 * g(i + 1) + g(i + 2)) / 16;
      }
    }
  };
  pass(nx, ny * nz, (a, i) => a * nx + i);
  pass(ny, nx * nz, (a, i) => { const x = a % nx, zz = (a / nx) | 0; return (zz * ny + i) * nx + x; });
  pass(nz, nx * ny, (a, i) => i * nx * ny + a);
}

// text: the flame (flamecodec JSON). Returns null for an empty flame.
export function buildVolume(text, opts = {}, progress = () => {}){
  const N = VOL_RES.includes(opts.res) ? opts.res : 192;
  const total = Math.max(2e5, Math.min(1e8, opts.points || 8e6));
  const minHits = Math.max(1, opts.minHits | 0 || 1);
  const radius = Math.max(0.5, Math.min(8, opts.radius ?? 1.25));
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

  // 1. bounds: 0.1 / 99.9 percentiles of a warm-up run, then a margin
  const W = 60000, sx = new Float32Array(W), sy = new Float32Array(W), sz = new Float32Array(W);
  for(let i = 0; i < W; i++){ next(pt); sx[i] = pt[0]; sy[i] = pt[1]; sz[i] = pt[2]; }
  const pct = (a, q) => { const s = Float32Array.from(a).sort(); return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))]; };
  const lo = [pct(sx, 0.0002), pct(sy, 0.0002), pct(sz, 0.0002)];
  const hi = [pct(sx, 0.9998), pct(sy, 0.9998), pct(sz, 0.9998)];
  for(let a = 0; a < 3; a++){ const m = (hi[a] - lo[a]) * 0.05 + 1e-6; lo[a] -= m; hi[a] += m; }
  const pad = Math.ceil(radius) + 4;
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const cell = span / (N - 2 * pad);
  const dims = [0, 1, 2].map(a => Math.min(N, Math.max(2 * pad + 2, Math.ceil((hi[a] - lo[a]) / cell) + 2 * pad)));
  const org = [0, 1, 2].map(a => (lo[a] + hi[a]) * 0.5 - dims[a] * cell * 0.5);   // centred
  const [nx, ny, nz] = dims, V = nx * ny * nz;

  // 2. bin the chaos game
  const count = new Uint16Array(V), csum = new Float32Array(V);
  const chunk = 250000;
  for(let done = 0; done < total; done += chunk){
    const m = Math.min(chunk, total - done);
    for(let i = 0; i < m; i++){
      next(pt);
      const x = Math.floor((pt[0] - org[0]) / cell), y = Math.floor((pt[1] - org[1]) / cell), z = Math.floor((pt[2] - org[2]) / cell);
      if(x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
      const id = (z * ny + y) * nx + x;
      if(count[id] < 65535){ count[id]++; csum[id] += pt[3]; }
    }
    progress(0.7 * (done + m) / total);
  }

  // 3. distance to the nearest solid voxel, with its colour
  const f = new Float32Array(V), col = new Float32Array(V);
  let solid = 0;
  for(let i = 0; i < V; i++){
    if(count[i] >= minHits){ f[i] = 0; col[i] = csum[i] / count[i]; solid++; }
    else { f[i] = INF; col[i] = 0.5; }
  }
  if(!solid) return null;
  progress(0.75);
  edt3d(f, col, nx, ny, nz);
  progress(0.9);
  for(let i = 0; i < V; i++) f[i] = Math.min(Math.sqrt(f[i]), VOL_MAXD);

  // 4. blur
  blur3d(f, nx, ny, nz);

  // 5. atlas: z-slices in tilesX columns
  const tilesX = Math.max(1, Math.ceil(Math.sqrt(nz * ny / nx)));
  const tilesY = Math.ceil(nz / tilesX);
  const w = tilesX * nx, h = tilesY * ny;
  const data = new Uint8Array(w * h * 4);
  for(let z = 0; z < nz; z++){
    const ox = (z % tilesX) * nx, oy = Math.floor(z / tilesX) * ny;
    for(let y = 0; y < ny; y++) for(let x = 0; x < nx; x++){
      const id = (z * ny + y) * nx + x;
      const q = Math.round(Math.max(0, Math.min(1, f[id] / VOL_MAXD)) * 65535);
      const o = ((oy + y) * w + ox + x) * 4;
      data[o] = q >> 8; data[o + 1] = q & 255;
      data[o + 2] = Math.round(Math.max(0, Math.min(1, col[id])) * 255);
      data[o + 3] = 255;
    }
  }
  progress(1);
  return { w, h, data, dist: f, meta: { lo: org, cell, dims, tilesX, maxd: VOL_MAXD, radius, solid, points: total } };
}

// CPU distance (world units) from a built volume: trilinear, like the shader.
export function sampleVolume(vol, p){
  const { lo, cell, dims, radius } = vol.meta, f = vol.dist;
  const [nx, ny, nz] = dims;
  const g = [0, 1, 2].map(a => (p[a] - lo[a]) / cell - 0.5);
  const gc = g.map((x, a) => Math.max(0, Math.min(dims[a] - 1, x)));
  const out = Math.hypot(g[0] - gc[0], g[1] - gc[1], g[2] - gc[2]) * cell;
  const i0 = gc.map(Math.floor), fr = gc.map((x, a) => x - i0[a]);
  const i1 = i0.map((x, a) => Math.min(x + 1, dims[a] - 1));
  const at = (x, y, z) => f[(z * ny + y) * nx + x];
  const L = (a, b, t) => a + (b - a) * t;
  const d = L(L(L(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), fr[0]), L(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), fr[0]), fr[1]),
              L(L(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), fr[0]), L(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), fr[0]), fr[1]), fr[2]);
  return ((d - radius) * cell + out) * VOL_SAFE;   // outside the grid too: per axis ≤ 1, so |∇| ≤ √3 before scaling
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
