// Baked exact solid: the exact distance estimate (glsl.js) sampled once on the GPU (bake.js)
// into a sparse grid, then drawn from that grid at texture speed.
//
// The grid is the density solid's (volume-core.js): G cells along the hull's longest axis, a
// brick of 8×8×8 voxels (9×9×9 samples, faces shared) only in the cells near the surface.
// Two passes: the estimate at every cell centre picks the cells that can hold surface (within
// NEAR_VOX voxels of a cell); then every sample of those bricks.
//
// Texture (RGBA8, width TEX_W):
//   texel i < nIdx   cell i = x + Gx(y + Gy z): b = 0 → a brick, r + 256 g + 65536 a = its id;
//                    0 < b < 255 → no brick, the estimate at the centre is (b − 1) / C_Q cells or
//                    more; b = 255 → deep inside the solid
//   rows R0 …        brick tiles exactly as the density's: texel (9k + x, y) of a tile =
//                    (d, colour) of sample (x, y, k), then of (x, y, k+1); d byte = (d/voxel − D_LO)·D_Q
//
// Pure module: runs on the main thread and in node (tests).

import { BRICK, TEX_W, TILES_X, TILE_W, TILE_H } from './volume-core.js';

const S = BRICK + 1, S3 = S * S * S;
export const SAMPLES_PER_BRICK = S3;
export const D_LO = -4;          // brick distances, in voxels: −4 … +11.9
export const D_Q = 16;
export const C_Q = 16;           // cell-centre distances, in cells: 0 … 15.9
export const NEAR_VOX = 3;       // a cell gets a brick if the surface can come this close to it
export const ENC_LO = -8, ENC_SPAN = 64;   // bake shader → CPU: d / unit in [−8, 56), 16 bits

// The grid over the hull (a little margin), G cells along its longest axis.
export function bakeGrid(hull, G){
  const span = Math.max(hull.hi[0] - hull.lo[0], hull.hi[1] - hull.lo[1], hull.hi[2] - hull.lo[2], 1e-6);
  const lo0 = hull.lo.map(x => x - span * 0.03), hi0 = hull.hi.map(x => x + span * 0.03);
  const cell = Math.max(hi0[0] - lo0[0], hi0[1] - lo0[1], hi0[2] - lo0[2]) / G;
  const grid = [0, 1, 2].map(a => Math.max(1, Math.ceil((hi0[a] - lo0[a]) / cell - 1e-9)));
  const lo = [0, 1, 2].map(a => (lo0[a] + hi0[a]) * 0.5 - grid[a] * cell * 0.5);
  return { lo, cell, voxel: cell / BRICK, grid };
}

// Decode the bake shader's output (RGBA8: d high, d low, colour, –) at texel i.
export function decodeSample(px, i, unit){
  const u = (px[i * 4] * 256 + px[i * 4 + 1]) / 65535;
  return (u * ENC_SPAN + ENC_LO) * unit;
}

// Cells whose centre estimate leaves room for surface within NEAR_VOX voxels of the cell (deep
// inside the solid counts as no surface too).
export function nearCells(g, dCentre){
  const out = [];
  const lim = Math.sqrt(3) * 0.5 * g.cell + NEAR_VOX * g.voxel;
  for(let i = 0; i < dCentre.length; i++) if(Math.abs(dCentre[i]) < lim) out.push(i);
  return out;
}

// The texture. bricks: cell ids; d: Float32Array (bricks × 729, sample (x, y, z) at
// (z·9 + y)·9 + x) in world units; col: Uint8Array, same order.
export function assemble(g, dCentre, bricks, d, col){
  const [Gx, Gy, Gz] = g.grid, nCell = Gx * Gy * Gz, nB = bricks.length;
  const R0 = Math.ceil(nCell / TEX_W);
  const texH = Math.max(1, R0 + Math.ceil(nB / TILES_X) * TILE_H);
  const data = new Uint8Array(TEX_W * texH * 4);
  const brickOf = new Int32Array(nCell).fill(-1);
  bricks.forEach((c, b) => { brickOf[c] = b; });
  for(let i = 0; i < nCell; i++){
    const t = i * 4, b = brickOf[i];
    if(b >= 0){ data[t] = b & 255; data[t + 1] = (b >> 8) & 255; data[t + 3] = b >> 16; data[t + 2] = 0; }
    else data[t + 2] = dCentre[i] < 0 ? 255 : 1 + Math.min(253, Math.floor(dCentre[i] / g.cell * C_Q));
  }
  const dq = v => Math.max(0, Math.min(255, Math.round((v / g.voxel - D_LO) * D_Q)));
  for(let b = 0; b < nB; b++){
    const tx = (b % TILES_X) * TILE_W, ty = R0 + Math.floor(b / TILES_X) * TILE_H, o = b * S3;
    for(let k = 0; k < BRICK; k++) for(let y = 0; y < S; y++) for(let x = 0; x < S; x++){
      const t = ((ty + y) * TEX_W + tx + k * S + x) * 4, o0 = o + (k * S + y) * S + x, o1 = o0 + S * S;
      data[t] = dq(d[o0]); data[t + 1] = col[o0]; data[t + 2] = dq(d[o1]); data[t + 3] = col[o1];
    }
  }
  return { w: TEX_W, h: texH, data, meta: { ...g, nIdx: nCell, R0, texW: TEX_W, texH, bricks: nB } };
}

// CPU mirror of the render shader (glsl.js buildBakeSource). off: the surface offset (world units).
export function sampleBake(bake, p, off){
  const m = bake.meta, D = bake.data, [Gx, Gy, Gz] = m.grid, cell = m.cell, vox = m.voxel;
  const tex = (x, y) => (y * m.texW + x) * 4;
  const Gv = [Gx, Gy, Gz];
  const g = [0, 1, 2].map(a => (p[a] - m.lo[a]) / cell);
  const q = g.map((v, a) => Math.max(0, Math.min(Gv[a], v)));
  const out = Math.hypot(g[0] - q[0], g[1] - q[1], g[2] - q[2]) * cell;
  const ci = q.map((v, a) => Math.min(Math.floor(v), Gv[a] - 1));
  const l = q.map((v, a) => v - ci[a]);
  const ii = ci[0] + Gx * (ci[1] + Gy * ci[2]);
  const e = tex(ii % m.texW, Math.floor(ii / m.texW));
  let de, col = 0.5;
  if(D[e + 2] === 255) de = -cell;
  else if(D[e + 2] > 0){
    de = (D[e + 2] - 1) / C_Q * cell - Math.hypot(l[0] - 0.5, l[1] - 0.5, l[2] - 0.5) * cell;
  } else {
    const id = D[e] + D[e + 1] * 256 + D[e + 3] * 65536;
    const row = Math.floor((id + 0.5) / TILES_X), tx = (id - row * TILES_X) * TILE_W, ty = m.R0 + row * TILE_H;
    const s = l.map(v => v * BRICK), s0 = s.map(v => Math.min(Math.floor(v), BRICK - 1)), fr = s.map((v, a) => v - s0[a]);
    const T = (dx, dy) => { const o = tex(tx + s0[2] * S + s0[0] + dx, ty + s0[1] + dy); return [D[o] / 255, D[o + 1] / 255, D[o + 2] / 255, D[o + 3] / 255]; };
    const mx = (u, v, w) => u.map((x, k) => x + (v[k] - x) * w);
    const mm = mx(mx(T(0, 0), T(1, 0), fr[0]), mx(T(0, 1), T(1, 1), fr[0]), fr[1]);
    const dv = mm[0] + (mm[2] - mm[0]) * fr[2];
    col = mm[1] + (mm[3] - mm[1]) * fr[2];
    de = (dv * 255 / D_Q + D_LO) * vox;
  }
  de -= off;
  return { d: out > 0 ? Math.hypot(out, Math.max(de, 0)) : de, col };
}
