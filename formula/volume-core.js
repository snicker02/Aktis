// Density solid: the flame drawn the way a flame renderer draws it (the chaos game with the
// true FORWARD maps), as a 3D density, and the solid is where that density passes a level.
//
// Why: the exact solid (glsl.js) walks the maps backwards and needs every map to SHRINK. A
// flame map may stretch part of space instead (log, spherical, swirl… near their centres);
// there the walk's boxes never get small and the solid shows as stacked boxes, at any depth.
// The chaos game does not care.
//
// The density is kept SPARSE, as bricks: a coarse grid of G cells along the longest axis, and
// only the cells the flame reaches get a brick of 8×8×8 fine voxels (so 8G voxels across).
// Each brick holds 9×9×9 samples — its faces are shared with the neighbours, so the field is
// continuous — of the log density f (blurred about a voxel) and the flame colour. Every brick
// cell, and every cell in the RING around the bricks, also holds L: a bound on |∇f| over
// everything within RV voxels of any point near that sample (5×5×5 samples per cell).
//
// Distance, t = Surface Level (a uniform: it never rebuilds):
//   brick and ring cells   (t − f) / L, at most RV voxels. Tight, because L only covers the few
//                          voxels around the point; a bound over whole cells is so loose in the
//                          empty parts that rays stop there, on cell-sized blocks. L is
//                          interpolated like f, so normals see one smooth scale.
//   further out            a cell distance transform to the nearest brick
//   everywhere             at least the distance to the nearest cell that can reach the level
//
// Texture (RGBA8, width TEX_W):
//   texel i < nIdx   cell i = x + Gx(y + Gy z): b = 0 brick, 1 ring, else the distance to the
//                    nearest brick cell (1/8 cells, floored); r + 256 g + 65536 a = id (a brick's
//                    id is also its L id)
//   nIdx + 2i (+1)   cell i, per Surface Level bucket k = 0 … 7 (rgba, rgba): the distance to the
//                    nearest cell whose samples reach k/8 (1/8 cells, floored) — far from the
//                    solid at the current level, rays take cell-sized steps even through bricks
//   rows R0 …        brick tiles, TILE_W × TILE_H, TILES_X per row; texel (9k + x, y) = (f, colour)
//                    of sample (x, y, k), then of (x, y, k+1)
//   rows R1 …        L tiles, LTILE_W × LTILE_H, LTILES_X per row; texel (4z + x, y) = L of
//                    (x, y, z), (x+1, y, z), (x, y+1, z), (x+1, y+1, z) on the every-other-voxel
//                    lattice, / √3 per voxel
//
// Pure module: runs in the worker (volume-worker.js), on the main thread (sampleVolume) and in
// node (tests).

import { resolveFlame } from './flame.js';
import { forwardMap } from './varfwd.js';
import { decodeFlame } from './flamecodec.js';

export const TEX_W = 4096;
export const BRICK = 8;
const S = BRICK + 1;                       // samples per brick edge
const S3 = S * S * S;
export const TILE_W = S * BRICK;            // 72: brick tile (f, colour pairs)
export const TILE_H = S;                    // 9
const LS = BRICK / 2 + 1;                   // 5 L samples per axis (every other voxel)
export const LTILE_W = (LS - 1) * LS;       // 20: L tile
export const LTILE_H = LS - 1;              // 4
export const LTILES_X = Math.floor(TEX_W / LTILE_W);
export const MAX_CELLS = 1 << 24;
export const NBUCKET = 8;                  // Surface Level buckets for the far-field distance
export const RV = 2;                        // voxels: how far a brick estimate is trusted
export const TILES_X = Math.floor(TEX_W / TILE_W);
export const VOL_GRIDS = [32, 48, 64, 80];
export const VOL_GRID_LABELS = ['256 (fastest build)', '384', '512', '640 (sharpest)'];
export const VOL_POINTS = [8, 16, 32, 64, 128];
export const VOL_POINT_LABELS = ['8 million', '16 million', '32 million', '64 million', '128 million (smoothest)'];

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

// 1D squared distance transform (Felzenszwalb & Huttenlocher) along a line of a (offset o,
// stride s, length n). Non-sites hold BIG.
const BIG = 1e20;
function dt1(a, o, s, n, f, d, v, z){
  for(let i = 0; i < n; i++) f[i] = a[o + i * s];
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for(let q = 1; q < n; q++){
    let sp = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while(sp <= z[k]){ k--; sp = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
    k++; v[k] = q; z[k] = sp; z[k + 1] = Infinity;
  }
  k = 0;
  for(let q = 0; q < n; q++){
    while(z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
  for(let i = 0; i < n; i++) a[o + i * s] = d[i];
}

function edt3(mask, X, Y, Z){
  const a = new Float64Array(X * Y * Z);
  for(let i = 0; i < a.length; i++) a[i] = mask[i] ? 0 : BIG;
  const n = Math.max(X, Y, Z);
  const f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  for(let zz = 0; zz < Z; zz++) for(let y = 0; y < Y; y++) dt1(a, (zz * Y + y) * X, 1, X, f, d, v, z);
  for(let zz = 0; zz < Z; zz++) for(let x = 0; x < X; x++) dt1(a, zz * X * Y + x, X, Y, f, d, v, z);
  for(let y = 0; y < Y; y++) for(let x = 0; x < X; x++) dt1(a, y * X + x, X * Y, Z, f, d, v, z);
  return a;
}

// text: the flame (flamecodec JSON). opts: { grid (VOL_GRIDS entry), points (millions), colSpeed, seed }.
// Returns null for an empty flame; throws if the flame needs more bricks than fit.
export function buildVolume(text, opts = {}, progress = () => {}, onPartial = null){
  const G = VOL_GRIDS.includes(opts.grid) ? opts.grid : 64;
  const NP = Math.round(Math.max(0.05, Math.min(256, opts.points ?? 32)) * 1e6);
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
  const span = Math.max(bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2], 1e-6);
  for(let a = 0; a < 3; a++){ const m = span * 0.04; blo[a] -= m; bhi[a] += m; }
  const cell = Math.max(bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2]) / G;
  const vox = cell / BRICK;
  const Gd = [0, 1, 2].map(a => Math.max(1, Math.ceil((bhi[a] - blo[a]) / cell - 1e-9)));
  const [Gx, Gy, Gz] = Gd;
  const lo = [0, 1, 2].map(a => (blo[a] + bhi[a]) * 0.5 - Gd[a] * cell * 0.5);
  const VX = Gx * BRICK, VY = Gy * BRICK, VZ = Gz * BRICK;     // last vertex index per axis

  // steps 3–6, on the counts so far (also for the early preview)
  function finish(np, p0){
    const prog = x => { if(p0 !== null) progress(p0 + (1 - p0) * x); };
    // Gather the raw (count, colour sum) of vertices 8c−1 … 8c+9 around cell (cx, cy, cz) into r1
    // (11³ × 2), block by block from the owning slots. Returns false if all zero.
    const R = S + 2, R3 = R * R * R;
    const r1 = new Float32Array(R3 * 2), r2 = new Float32Array(S * R * R * 2), r3 = new Float32Array(S * S * R * 2);
    const gather = (cx, cy, cz) => {
      r1.fill(0);
      let any = false;
      for(let dz = -1; dz <= 1; dz++){
        const sz = cz + dz; if(sz < 0 || sz >= SZ) continue;
        const z0 = dz < 0 ? 7 : 0, z1 = dz > 0 ? 1 : 7, oz = dz < 0 ? -7 : dz > 0 ? 9 : 1;
        for(let dy = -1; dy <= 1; dy++){
          const sy = cy + dy; if(sy < 0 || sy >= SY) continue;
          const y0 = dy < 0 ? 7 : 0, y1 = dy > 0 ? 1 : 7, oy = dy < 0 ? -7 : dy > 0 ? 9 : 1;
          for(let dx = -1; dx <= 1; dx++){
            const sx = cx + dx; if(sx < 0 || sx >= SX) continue;
            const k = slot[sx + SX * (sy + SY * sz)]; if(k < 0) continue;
            any = true;
            const x0 = dx < 0 ? 7 : 0, x1 = dx > 0 ? 1 : 7, ox = dx < 0 ? -7 : dx > 0 ? 9 : 1;
            const base = k * 1024;
            for(let z = z0; z <= z1; z++) for(let y = y0; y <= y1; y++){
              const src = base + 2 * (8 * (y + 8 * z)), dst = 2 * (((z + oz) * R + (y + oy)) * R + ox);
              for(let x = x0; x <= x1; x++){ r1[dst + 2 * x] = pool[src + 2 * x]; r1[dst + 2 * x + 1] = pool[src + 2 * x + 1]; }
            }
          }
        }
      }
      return any;
    };
    // Blurred ([1 2 1]/4 per axis) count F and colour sum C at the 9³ samples of the gathered cell.
    const blur = (F, C) => {
      for(let z = 0; z < R; z++) for(let y = 0; y < R; y++) for(let x = 0; x < S; x++){
        const o = 2 * ((z * R + y) * R + x), t = 2 * ((z * R + y) * S + x);
        r2[t] = (r1[o] + 2 * r1[o + 2] + r1[o + 4]) * 0.25;
        r2[t + 1] = (r1[o + 1] + 2 * r1[o + 3] + r1[o + 5]) * 0.25;
      }
      const sy = 2 * S;
      for(let z = 0; z < R; z++) for(let y = 0; y < S; y++) for(let x = 0; x < S; x++){
        const o = 2 * ((z * R + y) * S + x), t = 2 * ((z * S + y) * S + x);
        r3[t] = (r2[o] + 2 * r2[o + sy] + r2[o + 2 * sy]) * 0.25;
        r3[t + 1] = (r2[o + 1] + 2 * r2[o + sy + 1] + r2[o + 2 * sy + 1]) * 0.25;
      }
      const sz = 2 * S * S;
      for(let j = 0; j < S3; j++){
        const o = 2 * j;
        F[j] = (r3[o] + 2 * r3[o + sz] + r3[o + 2 * sz]) * 0.25;
        C[j] = (r3[o + 1] + 2 * r3[o + sz + 1] + r3[o + 2 * sz + 1]) * 0.25;
      }
    };

    // 3. which cells get a brick: any cell whose 11³ gather sees a count (exactly the cells with
    //    a nonzero sample). A sample of them sets the log-density normalization.
    const nCell = Gx * Gy * Gz;
    const F = new Float32Array(S3), C = new Float32Array(S3);
    const HB = 4096, LMAX = Math.log1p(65535 * 4), hist = new Float64Array(HB);
    const brickOf = new Int32Array(nCell).fill(-1);
    const bricks = [];
    let nz = 0;
    for(let i = 0; i < nCell; i++){
      const x = i % Gx, y = ((i / Gx) | 0) % Gy, z = (i / (Gx * Gy)) | 0;
      if(!gather(x, y, z)) continue;
      let any = false;
      for(let j = 0; j < R3 && !any; j++) if(r1[2 * j] > 0) any = true;
      if(!any) continue;
      brickOf[i] = bricks.length; bricks.push(i);
      if((bricks.length & 7) === 0){
        blur(F, C);
        for(let j = 0; j < S3; j++) if(F[j] > 0){ nz++; hist[Math.min(HB - 1, (Math.log1p(F[j]) / LMAX * HB) | 0)]++; }
      }
      if((i & 4095) === 0) prog(0.3 * i / nCell);
    }
      let acc = 0, Lref = LMAX;
    for(let b = 0; b < HB; b++){ acc += hist[b]; if(acc >= nz * 0.995){ Lref = (b + 1) / HB * LMAX; break; } }
    Lref = Math.max(Lref, 1e-3);

    // 4. per brick: quantized f and colour, and each voxel's gradient bound
    const nB = bricks.length;
    const FQ = new Uint8Array(nB * S3), CQ = new Uint8Array(nB * S3), GV = new Uint8Array(nB * 512);
    for(let b = 0; b < nB; b++){
      const i = bricks[b];
      const x = i % Gx, y = ((i / Gx) | 0) % Gy, z = (i / (Gx * Gy)) | 0;
      gather(x, y, z); blur(F, C);
      let cs = 0, fs = 0;
      for(let j = 0; j < S3; j++){ cs += C[j]; fs += F[j]; }
      const cMean = fs > 0 ? cs / fs : 0.5, o = b * S3;
      for(let j = 0; j < S3; j++){
        FQ[o + j] = Math.max(0, Math.min(255, Math.round(Math.min(1, Math.log1p(F[j]) / Lref) * 255)));
        const cv = F[j] > 1e-6 ? C[j] / F[j] : cMean;
        CQ[o + j] = Math.max(0, Math.min(255, Math.round(cv * 255)));
      }
      // |∇f| ≤ √(Δx² + Δy² + Δz²) per voxel (Δ = the largest step along each axis's 4 edges),
      // stored / √3 so 255 is the steepest possible
      for(let vz = 0; vz < BRICK; vz++) for(let vy = 0; vy < BRICK; vy++) for(let vx = 0; vx < BRICK; vx++){
        let dx = 0, dy = 0, dz = 0;
        for(let c = 0; c < 2; c++) for(let d = 0; d < 2; d++){
          const ax = o + ((vz + c) * S + vy + d) * S + vx;  dx = Math.max(dx, Math.abs(FQ[ax + 1] - FQ[ax]));
          const ay = o + ((vz + c) * S + vy) * S + vx + d;  dy = Math.max(dy, Math.abs(FQ[ay + S] - FQ[ay]));
          const az = o + ((vz) * S + vy + c) * S + vx + d;  dz = Math.max(dz, Math.abs(FQ[az + S * S] - FQ[az]));
        }
        GV[b * 512 + (vz * BRICK + vy) * BRICK + vx] = Math.min(255, Math.ceil(Math.sqrt((dx * dx + dy * dy + dz * dz) / 3)));
      }
      if((b & 1023) === 0) prog(0.3 + 0.3 * b / nB);
    }

    // 5. the ring: every cell next to a brick gets gradient bounds too (its field is 0, but
    //    the solid can be right across its face). Ids: bricks 0 … nB−1, ring nB … nL−1.
    const lidOf = new Int32Array(nCell).fill(-1);
    const lcells = bricks.slice();
    for(let b = 0; b < nB; b++) lidOf[bricks[b]] = b;
    for(let b = 0; b < nB; b++){
      const i = bricks[b], x = i % Gx, y = ((i / Gx) | 0) % Gy, z = (i / (Gx * Gy)) | 0;
      for(let dz = -1; dz <= 1; dz++) for(let dy = -1; dy <= 1; dy++) for(let dx = -1; dx <= 1; dx++){
        const X = x + dx, Y = y + dy, Z = z + dz;
        if(X < 0 || Y < 0 || Z < 0 || X >= Gx || Y >= Gy || Z >= Gz) continue;
        const c = X + Gx * (Y + Gy * Z);
        if(lidOf[c] < 0){ lidOf[c] = lcells.length; lcells.push(c); }
      }
    }
    const nL = lcells.length;
    if(nL > MAX_CELLS) throw new Error(`this flame needs ${nL} cells of detail, more than ${MAX_CELLS} — pick a lower Density Detail`);

    // 6. the texture
    const nIdx = nCell;
    const R0 = Math.ceil(3 * nIdx / TEX_W);                               // first brick row
    const R1 = R0 + Math.ceil(nB / TILES_X) * TILE_H;                     // first L row
    const texH = Math.max(1, R1 + Math.ceil(nL / LTILES_X) * LTILE_H);
    const data = new Uint8Array(TEX_W * texH * 4);
    for(let b = 0; b < nB; b++){
      const tx = (b % TILES_X) * TILE_W, ty = R0 + Math.floor(b / TILES_X) * TILE_H, o = b * S3;
      for(let k = 0; k < BRICK; k++) for(let y = 0; y < S; y++) for(let x = 0; x < S; x++){
        const t = ((ty + y) * TEX_W + tx + k * S + x) * 4, o0 = o + (k * S + y) * S + x, o1 = o0 + S * S;
        data[t] = FQ[o0]; data[t + 1] = CQ[o0]; data[t + 2] = FQ[o1]; data[t + 3] = CQ[o1];
      }
    }
    // L at every other sample (0, 2, … 8 per axis): the largest voxel bound in [s−4, s+3]³. A point
    // is within 2 voxels of each of its cell's L corners on every axis; with RV = 2 around it,
    // everything it may step over lies in those voxels.
    const gvAt = (vx, vy, vz) => {
      if(vx < 0 || vy < 0 || vz < 0) return 0;
      const cx = vx >> 3, cy = vy >> 3, cz = vz >> 3;
      if(cx >= Gx || cy >= Gy || cz >= Gz) return 0;
      const b = brickOf[cx + Gx * (cy + Gy * cz)];
      return b < 0 ? 0 : GV[b * 512 + ((vz & 7) * BRICK + (vy & 7)) * BRICK + (vx & 7)];
    };
    const W16 = 16, w1 = new Uint8Array(W16 * W16 * W16), w2 = new Uint8Array(LS * W16 * W16), w3 = new Uint8Array(LS * LS * W16), LQ = new Uint8Array(LS * LS * LS);
    for(let li = 0; li < nL; li++){
      const i = lcells[li];
      const x0 = (i % Gx) * BRICK - 4, y0 = (((i / Gx) | 0) % Gy) * BRICK - 4, z0 = ((i / (Gx * Gy)) | 0) * BRICK - 4;
      let any = 0;
      for(let z = 0; z < W16; z++) for(let y = 0; y < W16; y++) for(let x = 0; x < W16; x++){ const g = gvAt(x0 + x, y0 + y, z0 + z); w1[(z * W16 + y) * W16 + x] = g; any |= g; }
      if(any){
        for(let z = 0; z < W16; z++) for(let y = 0; y < W16; y++) for(let x = 0; x < LS; x++){
          const o = (z * W16 + y) * W16 + 2 * x; let m = 0; for(let k = 0; k < 8; k++) m = Math.max(m, w1[o + k]);
          w2[(z * W16 + y) * LS + x] = m;
        }
        for(let z = 0; z < W16; z++) for(let y = 0; y < LS; y++) for(let x = 0; x < LS; x++){
          const o = (z * W16 + 2 * y) * LS + x; let m = 0; for(let k = 0; k < 8; k++) m = Math.max(m, w2[o + k * LS]);
          w3[(z * LS + y) * LS + x] = m;
        }
        for(let z = 0; z < LS; z++) for(let y = 0; y < LS; y++) for(let x = 0; x < LS; x++){
          const o = (2 * z * LS + y) * LS + x; let m = 0; for(let k = 0; k < 8; k++) m = Math.max(m, w3[o + k * LS * LS]);
          LQ[(z * LS + y) * LS + x] = m;
        }
      } else LQ.fill(0);
      // tile: texel (4z + x, y) for x, y < 4, z ≤ 4 holds the 2×2 corners (x, y) … (x+1, y+1) of layer z
      const tx = (li % LTILES_X) * LTILE_W, ty = R1 + Math.floor(li / LTILES_X) * LTILE_H;
      for(let z = 0; z < LS; z++) for(let y = 0; y < LS - 1; y++) for(let x = 0; x < LS - 1; x++){
        const t = ((ty + y) * TEX_W + tx + z * (LS - 1) + x) * 4, o = (z * LS + y) * LS + x;
        data[t] = LQ[o]; data[t + 1] = LQ[o + 1]; data[t + 2] = LQ[o + LS]; data[t + 3] = LQ[o + LS + 1];
      }
      if((li & 1023) === 0) prog(0.6 + 0.35 * li / nL);
    }

    // 7. index: kind and id, and the distance (cells, centre to centre) to the nearest brick cell
    const mask = new Uint8Array(nCell);
    for(let i = 0; i < nCell; i++) mask[i] = brickOf[i] >= 0 ? 1 : 0;
    const d2 = nB ? edt3(mask, Gx, Gy, Gz) : null;
    for(let i = 0; i < nCell; i++){
      const t = i * 4, li = lidOf[i];
      if(li >= 0){
        data[t] = li & 255; data[t + 1] = (li >> 8) & 255; data[t + 3] = li >> 16;
        data[t + 2] = li < nB ? 0 : 1;
      } else {
        data[t + 2] = d2 ? Math.max(2, Math.min(255, Math.floor(Math.sqrt(d2[i]) * 8))) : 255;
      }
    }
    // 8. per Surface Level bucket k (level ≥ k/8): the distance to the nearest cell that can hold
    //    solid at that level (its largest sample reaches k/8 — trilinear f never exceeds its
    //    corners). Texels nIdx + 2i, nIdx + 2i + 1 hold buckets 0–3 and 4–7 of cell i.
    const maxF = new Uint8Array(nB);
    for(let b = 0; b < nB; b++){ let mf = 0; const o = b * S3; for(let j = 0; j < S3; j++) if(FQ[o + j] > mf) mf = FQ[o + j]; maxF[b] = mf; }
    for(let k = 0; k < NBUCKET; k++){
      const qk = Math.ceil(255 * k / NBUCKET);
      mask.fill(0);
      let anyK = false;
      for(let b = 0; b < nB; b++) if(maxF[b] >= qk){ mask[bricks[b]] = 1; anyK = true; }
      const dk = anyK ? edt3(mask, Gx, Gy, Gz) : null;
      for(let i = 0; i < nCell; i++){
        const t = (nIdx + 2 * i + (k >> 2)) * 4 + (k & 3);
        data[t] = dk ? Math.min(255, Math.floor(Math.sqrt(dk[i]) * 8)) : 255;
      }
    }
    prog(1);
    return {
      w: TEX_W, h: texH, data,
      meta: { grid: [Gx, Gy, Gz], lo, cell, voxel: vox, nIdx, R0, R1, texW: TEX_W, texH,
              bricks: nB, ring: nL - nB, points: np, lref: Lref },
    };
  }

  const preview = Math.min(NP, Math.max(2e6, Math.round(NP / 8)));
  // 2. splat: every point counts at its nearest vertex. Vertices are stored by the cell that
  //    owns them (one extra layer owns the far faces), allocated when first hit.
  const SX = Gx + 1, SY = Gy + 1, SZ = Gz + 1;
  const slot = new Int32Array(SX * SY * SZ).fill(-1);
  // one pool, (count, colour sum) interleaved per vertex: a point touches one cache line
  let pool = new Float32Array(1024 * 1024), nSlot = 0;
  const ih = 1 / vox;
  for(let i = 0; i < NP; i++){
    next(pt);
    const gx = Math.round((pt[0] - lo[0]) * ih), gy = Math.round((pt[1] - lo[1]) * ih), gz = Math.round((pt[2] - lo[2]) * ih);
    if(gx < 0 || gy < 0 || gz < 0 || gx > VX || gy > VY || gz > VZ) continue;
    const s = (gx >> 3) + SX * ((gy >> 3) + SY * (gz >> 3));
    let k = slot[s];
    if(k < 0){
      k = slot[s] = nSlot++;
      if(nSlot * 1024 > pool.length){ const np = new Float32Array(pool.length * 2); np.set(pool); pool = np; }
    }
    const o = k * 1024 + 2 * ((gx & 7) + 8 * ((gy & 7) + 8 * (gz & 7)));
    pool[o]++; pool[o + 1] += pt[3];
    if((i & 1048575) === 0) progress(0.7 * i / NP);
    if(onPartial && preview < NP && i + 1 === preview) onPartial(finish(i + 1, null));
  }
  return finish(NP, 0.7);
}

// ── CPU mirror of the shader (glsl.js buildVolumeSource) ─────────────────────
// vol = { meta, data }. Returns { d, f, col } for Surface Level t.
export function sampleVolume(vol, p, t){
  const m = vol.meta, D = vol.data, [Gx, Gy, Gz] = m.grid, cell = m.cell, vox = m.voxel;
  const tex = (x, y) => (y * m.texW + x) * 4;
  const g = [0, 1, 2].map(a => (p[a] - m.lo[a]) / cell);
  const Gv = [Gx, Gy, Gz];
  const q = g.map((v, a) => Math.max(0, Math.min(Gv[a], v)));
  const out = Math.hypot(g[0] - q[0], g[1] - q[1], g[2] - q[2]) * cell;
  const ci = q.map((v, a) => Math.min(Math.floor(v), Gv[a] - 1));
  const l = q.map((v, a) => v - ci[a]);
  const ii = ci[0] + Gx * (ci[1] + Gy * ci[2]);
  const e = tex(ii % m.texW, Math.floor(ii / m.texW));
  const kind = D[e + 2];
  let f = 0, col = 0.5, de;
  if(kind <= 1){
    const id = D[e] + D[e + 1] * 256 + D[e + 3] * 65536;
    const mx = (u, v, w) => u.map((x, k) => x + (v[k] - x) * w);
    if(kind === 0){
      const row = Math.floor((id + 0.5) / TILES_X), tx = (id - row * TILES_X) * TILE_W, ty = m.R0 + row * TILE_H;
      const s = l.map(v => v * BRICK), s0 = s.map(v => Math.min(Math.floor(v), BRICK - 1)), fr = s.map((v, a) => v - s0[a]);
      const T = (dx, dy) => { const o = tex(tx + s0[2] * S + s0[0] + dx, ty + s0[1] + dy); return [D[o] / 255, D[o + 1] / 255, D[o + 2] / 255, D[o + 3] / 255]; };
      const mm = mx(mx(T(0, 0), T(1, 0), fr[0]), mx(T(0, 1), T(1, 1), fr[0]), fr[1]);
      f = mm[0] + (mm[2] - mm[0]) * fr[2]; col = mm[1] + (mm[3] - mm[1]) * fr[2];
    }
    const row = Math.floor((id + 0.5) / LTILES_X), tx = (id - row * LTILES_X) * LTILE_W, ty = m.R1 + row * LTILE_H;
    const s = l.map(v => v * (LS - 1)), s0 = s.map(v => Math.min(Math.floor(v), LS - 2)), fr = s.map((v, a) => v - s0[a]);
    const T = dz => { const o = tex(tx + (s0[2] + dz) * (LS - 1) + s0[0], ty + s0[1]); return [D[o] / 255, D[o + 1] / 255, D[o + 2] / 255, D[o + 3] / 255]; };
    const bl = v => { const a = v[0] + (v[1] - v[0]) * fr[0], b = v[2] + (v[3] - v[2]) * fr[0]; return a + (b - a) * fr[1]; };
    const L0 = bl(T(0)), L1 = bl(T(1)), L = L0 + (L1 - L0) * fr[2];
    const Lw = Math.sqrt(3) * L / vox;
    de = Lw > 1e-6 ? Math.max(-RV * vox, Math.min(RV * vox, (t - f) / Lw)) : RV * vox;
  } else {
    de = (kind / 8 - Math.sqrt(3)) * cell;
  }
  const k = Math.max(0, Math.min(NBUCKET - 1, Math.floor(t * NBUCKET)));
  const bk = tex((m.nIdx + 2 * ii + (k >> 2)) % m.texW, Math.floor((m.nIdx + 2 * ii + (k >> 2)) / m.texW)) + (k & 3);
  de = Math.max(de, (D[bk] / 8 - Math.sqrt(3)) * cell);
  const d = out > 0 ? Math.hypot(out, Math.max(de, 0)) : de;
  return { d, f, col };
}

// The field alone (trilinear f at p, 0 outside every brick) — for tests.
export function fieldAt(vol, p){ return sampleVolume(vol, p, 0.5).f; }

// Does any map stretch part of the attractor (local stretch > 1)? Then the exact solid can't
// shrink its boxes there, and the density solid is the right one. Measured on the attractor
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
