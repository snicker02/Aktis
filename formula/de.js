// Aktis formula: uniforms from the state, and the CPU side of the estimator.

import { effectiveIterations } from '../core/engine/params.js';
import { objectTransform, mat3ToColumnMajor } from '../core/engine/vec.js';
import { resolveFlame } from './flame.js';
import { forwardMap } from './varfwd.js';
import { decodeFlame, joinFlame } from './flamecodec.js';
import { MAX_ITERS } from './glsl.js';
import { usesVolume, volumeFor, volumeDE } from './volume.js';
import { usesBake, bakeFor, bakeDE, bakeOffset } from './bake.js';

// The flame text → resolved transforms (with hull and image boxes), cached on the text.
let memoText = null, memoMaps = null, memoFlame = null;
export function flameOf(v){
  const text = joinFlame(v);
  if(text === memoText) return { flame: memoFlame, maps: memoMaps };
  let flame;
  try { flame = decodeFlame(text); } catch(e){ flame = { name: 'flame', maps: [], final: null }; }
  const maps = resolveFlame(flame);
  memoText = text; memoFlame = flame; memoMaps = maps;
  return { flame, maps };
}

const colMajor = M => [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];

function primPad(prim, size, hull){
  if((prim | 0) === 0) return 0;
  let e2 = 0;
  for(let a = 0; a < 3; a++){
    const e = Math.max(0, size - hull.hi[a], hull.lo[a] + size);
    e2 += e * e;
  }
  return Math.sqrt(e2);
}

function exactUniforms(v){
  const { flame, maps } = flameOf(v);
  const n = Math.max(1, maps.length);
  const src = flame.maps || [];
  // no transforms: put the (empty) hull far away, so nothing is drawn
  const hull = maps.length && maps.hull ? maps.hull : { lo: [1e5, 1e5, 1e5], hi: [1e5 + 1, 1e5 + 1, 1e5 + 1] };
  const size = Math.max(hull.hi[0] - hull.lo[0], hull.hi[1] - hull.lo[1], hull.hi[2] - hull.lo[2], 1e-6);
  const trim = v.boxTrim ?? 1;
  const arr = (per, pick) => {
    const out = new Array(n * per).fill(0);
    for(let i = 0; i < maps.length; i++) pick(maps[i], i).forEach((x, k) => { out[i * per + k] = x; });
    return out;
  };
  const box = (m, hi) => {
    const lo = m.blo || [0, 0, 0], h = m.bhi || [0, 0, 0];
    return [0, 1, 2].map(a => { const c = (lo[a] + h[a]) * 0.5; return c + ((hi ? h : lo)[a] - c) * trim; });
  };
  const lod = (v.depthMode ?? 1) === 1;
  const objT = objectTransform(v);
  const it = Math.max(1, Math.min(MAX_ITERS, effectiveIterations(lod ? { ...v, iterations: v.maxDepth ?? 40 } : v) | 0));
  return {
    __f: {
      n, vars: maps.length ? maps.map(m => m.vari) : [0], post: maps.length ? maps.map(m => m.pvari) : [-1],
      beam: (v.beam | 0) + 1, prim: v.prim | 0,
    },
    'u_fMi[0]': arr(9, m => colMajor(m.Mi)),
    'u_fTE[0]': arr(4, m => [...m.Ti, m.expand]),
    'u_fA[0]': arr(4, m => { const x = src[m.srcIndex] || {}; return [m.vamt, Number.isFinite(x.color) ? x.color : 0.5, m.pamt, 0]; }),
    'u_fBLo[0]': arr(3, m => box(m, false)),
    'u_fBHi[0]': arr(3, m => box(m, true)),
    'u_fVP[0]': arr(4, m => m.vp.slice(0, 4)), 'u_fVQ[0]': arr(4, m => m.vp.slice(4, 8)), 'u_fVR[0]': arr(4, m => m.vp.slice(8, 12)),
    'u_fPP[0]': arr(4, m => m.pvp.slice(0, 4)), 'u_fPQ[0]': arr(4, m => m.pvp.slice(4, 8)), 'u_fPR[0]': arr(4, m => m.pvp.slice(8, 12)),
    u_hullLo: hull.lo, u_hullHi: hull.hi,
    u_fIters: maps.length ? it : 0,
    u_primSize: v.primSize ?? 0.5,
    u_primPad: primPad(v.prim, v.primSize ?? 0.5, hull),
    u_colSpeed: v.colSpeed ?? 0.5,
    u_early: (v.earlyOut ?? 1) > 0 ? v.earlyOut * Math.hypot(hull.hi[0] - hull.lo[0], hull.hi[1] - hull.lo[1], hull.hi[2] - hull.lo[2]) : 1e30,
    u_restFloor: size * 2e-3,
    u_leafSize: (v.prim | 0) === 0 ? size : Math.max(2 * (v.primSize ?? 0.5), 1e-6),
    u_lodPix: lod ? Math.max(0.05, v.leafPx ?? 1) : 0,
    u_akNormPix: Math.max(0, v.normPx ?? 2),
    u_akObjInv: mat3ToColumnMajor(objT.inv), u_akObjPos: objT.pos, u_akObjScale: objT.s,
  };
}

export function uniforms(v){
  const U = exactUniforms(v);
  if(usesBake(v)){
    const m = bakeFor(v, { ...U }, flameOf(v).maps);
    for(const k of Object.keys(U)) if(k.endsWith('[0]')){ const per = U[k].length / Math.max(1, U.__f.n); U[k] = U[k].slice(0, per); }
    return {
      ...U,
      __f: { ...U.__f, bake: 1 },
      u_fTex: 4,
      u_vReady: m ? 1 : 0,
      u_vTex: m ? [m.texW, m.texH] : [1, 1],
      u_vLo: m ? m.lo : [0, 0, 0],
      u_vG: m ? m.grid : [1, 1, 1],
      u_vCell: m ? m.cell : 1,
      u_vR0: m ? m.R0 : 0,
      u_vOff: bakeOffset(m),
      u_vNormMin: m ? m.voxel : 0,
    };
  }
  if(!usesVolume(v)) return U;
  // Density: the walk's arrays are declared for one transform in this shader
  for(const k of Object.keys(U)) if(k.endsWith('[0]')){ const per = U[k].length / Math.max(1, U.__f.n); U[k] = U[k].slice(0, per); }
  const m = volumeFor(v).meta;
  return {
    ...U,
    __f: { ...U.__f, vol: 1 },
    u_fTex: 4,
    u_vReady: m ? 1 : 0,
    u_vTex: m ? [m.texW, m.texH] : [1, 1],
    u_vLo: m ? m.lo : [0, 0, 0],
    u_vG: m ? m.grid : [1, 1, 1],
    u_vCell: m ? m.cell : 1,
    u_vR0: m ? m.R0 : 0,
    u_vR1: m ? m.R1 : 0,
    u_vLevel: v.dnLevel ?? 0.3,
    u_vNormMin: m ? m.voxel : 0,
  };
}

// ── CPU estimator ────────────────────────────────────────────────────────────
// Organon uses the CPU estimator for double-click focus, Rebirth's visibility check,
// Auto-fix Cut-offs and Auto Shell. Porting all 35 variation inverses to JS would be
// a second copy of the hardest code to keep in step, so instead the CPU side measures
// the attractor itself: the chaos game with the true FORWARD maps fills a hashed grid
// of points, and the distance is to the nearest one, less half a cell. That is the
// shape the GPU draws, to within a cell (the hull's 1/96) — plenty for aiming a
// camera, and it is the same code for every variation.
const cloudMemo = new Map();
function cloud(v){
  const { maps } = flameOf(v);
  const key = memoText + '|' + (v.prim | 0) + '|' + (v.primSize ?? 0.5);
  if(cloudMemo.has(key)) return cloudMemo.get(key);
  if(cloudMemo.size > 6) cloudMemo.clear();
  const hull = maps.hull || { lo: [-1, -1, -1], hi: [1, 1, 1] };
  const span = Math.max(hull.hi[0] - hull.lo[0], hull.hi[1] - hull.lo[1], hull.hi[2] - hull.lo[2], 1e-6);
  const cell = span / 96;
  const grid = new Map();
  const pts = [];
  if(maps.length){
    let seed = 0x9e3779b9;
    const rnd = () => { seed ^= seed << 13; seed |= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed |= 0; return (seed >>> 0) / 4294967296; };
    let p = [0, 0, 0];
    for(let i = 0; i < 60000; i++){
      const m = maps[(rnd() * maps.length) | 0];
      const q = forwardMap(m, p, rnd);
      if(!q.every(Number.isFinite) || Math.abs(q[0]) + Math.abs(q[1]) + Math.abs(q[2]) > 1e6){ p = [0, 0, 0]; continue; }
      p = q;
      if(i < 50) continue;
      const k = [0, 1, 2].map(a => Math.floor(p[a] / cell));
      const id = k[0] + ',' + k[1] + ',' + k[2];
      if(!grid.has(id)){ grid.set(id, pts.length); pts.push(p.slice()); }
    }
  }
  const c = { cell, grid, pts, hull, empty: !pts.length };
  cloudMemo.set(key, c);
  return c;
}

export function localDE(v){
  if(usesBake(v)){ const f = bakeDE(); if(f) return f; }
  if(usesVolume(v)){ const f = volumeDE(v.dnLevel ?? 0.3); if(f) return f; }
  const c = cloud(v);
  const prim = v.prim | 0, r = prim === 0 ? c.cell * 0.5 : Math.max(c.cell * 0.5, (v.primSize ?? 0.5) * 0.02);
  return p => {
    if(c.empty) return { d: 1e3, trap: 0 };
    // far away: the hull box is a fine (and cheap) lower bound
    const h = c.hull;
    const qb = [0, 1, 2].map(a => Math.max(h.lo[a] - p[a], 0, p[a] - h.hi[a]));
    const out = Math.hypot(qb[0], qb[1], qb[2]);
    if(out > c.cell * 4) return { d: out, trap: 1 };
    // near: nearest attractor sample in the surrounding cells
    const k = [0, 1, 2].map(a => Math.floor(p[a] / c.cell));
    let best = Infinity;
    for(let R = 1; R <= 6; R++){
      for(let x = -R; x <= R; x++) for(let y = -R; y <= R; y++) for(let z = -R; z <= R; z++){
        const i = c.grid.get((k[0] + x) + ',' + (k[1] + y) + ',' + (k[2] + z));
        if(i === undefined) continue;
        const q = c.pts[i];
        const d = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
        if(d < best) best = d;
      }
      if(best <= R * c.cell) break;      // nothing outside this cube can be nearer
    }
    if(best === Infinity) return { d: Math.max(out, c.cell * 6), trap: 1 };
    return { d: Math.max(best - r, 0), trap: 1 };
  };
}

// Camera values that frame a flame (its hull centre, and a distance for the default 40°-ish
// view): used by presets, import and Rebirth.
export function frameFor(text){
  let maps;
  try { maps = resolveFlame(decodeFlame(text)); } catch(e){ return {}; }
  if(!maps.length) return {};
  // the attractor's own extent (chaos game), not the hull: a rotated map's hull box is much
  // bigger than what it holds
  let seed = 0x51ed27, p = [0, 0, 0];
  const rnd = () => { seed ^= seed << 13; seed |= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed |= 0; return (seed >>> 0) / 4294967296; };
  const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30];
  for(let i = 0; i < 6000; i++){
    const q = forwardMap(maps[(rnd() * maps.length) | 0], p, rnd);
    if(!q.every(Number.isFinite) || Math.abs(q[0]) + Math.abs(q[1]) + Math.abs(q[2]) > 1e6){ p = [0, 0, 0]; continue; }
    p = q;
    if(i < 50) continue;
    for(let a = 0; a < 3; a++){ lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
  }
  if(lo[0] > hi[0]) return {};
  const c = [0, 1, 2].map(a => (lo[a] + hi[a]) * 0.5);
  const r = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  return { targetX: c[0], targetY: c[1], targetZ: c[2], dist: Math.max(0.05, r * 3.0) };
}
