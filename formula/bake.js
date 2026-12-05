// Baked exact solid, main thread: samples the exact distance estimate on the GPU — its own small
// WebGL context, not Organon's — into the sparse grid of bake-core.js, and hands the result to
// the formula texture. A new bake starts when the flame or anything that changes the exact
// solid changes (debounced); a stale one is dropped between batches.
//
// Each batch draws one DE per pixel, no marching, so it costs far less than a frame; batches
// are kept small and the page gets a turn between them, so the GPU never stalls long.

import * as G from './glsl.js';
import { joinFlame } from './flamecodec.js';
import { VOL_GRIDS } from './volume-core.js';
import { bakeGrid, nearCells, assemble, decodeSample, sampleBake, SAMPLES_PER_BRICK, ENC_LO, ENC_SPAN } from './bake-core.js';
import { upload, ensure } from './texture.js';

const BW = 1024, BH = 512;               // samples per batch: one 1024×512 draw
const listeners = new Set();
let cur = null;                          // { key, bake, meta, ms } — on the GPU now
let wantKey = null, wantJob = null, timer = 0, runId = 0, busy = false, live = false;
let glc = null;                          // { gl, progs: Map, list }
let ctx = null;                          // Organon setupUI ctx

export const usesBake = v => (v.solid | 0) === 3;
export const onBakeStatus = fn => { listeners.add(fn); return () => listeners.delete(fn); };
const status = s => listeners.forEach(fn => { try { fn(s); } catch(e){ console.error(e); } });
export function setupBake(c){ ctx = c; live = !!c && typeof c.setFormulaTexture === 'function'; }

// The surface sits this far out of the baked estimate (in voxels). The live exact solid hits
// wherever its estimate drops under about a pixel — inside a branch the beam dropped, too,
// where the estimate is 0 — so the bake keeps those (rest floor 0) and draws the level set
// half a voxel out, where the interpolation is smooth.
const OFF_VOX = 0.5;
export const bakeOffset = m => m ? m.voxel * OFF_VOX : 0;

// Called from uniforms() with the exact solid's uniforms: cheap when nothing changed.
export function bakeFor(v, U, maps){
  const grid = VOL_GRIDS[Math.max(0, Math.min(VOL_GRIDS.length - 1, v.bkGrid ?? 2))];
  const f = U.__f;
  const key = JSON.stringify([joinFlame(v), f.n, f.vars, f.post, f.beam, f.prim, v.primSize ?? 0.5, v.boxTrim ?? 1, v.colSpeed ?? 0.5, v.earlyOut ?? 1, grid]);
  if(live && key !== wantKey){
    wantKey = key; wantJob = { U, maps, grid };
    clearTimeout(timer);
    timer = setTimeout(() => run(++runId), 400);
  }
  if(cur) ensure('bake', cur.tex);
  return cur ? cur.meta : null;
}

export function bakeDE(){
  if(!cur) return null;
  const b = cur.bake, off = bakeOffset(b.meta);
  return p => ({ d: sampleBake(b, p, off).d, trap: 1 });
}

// ── GPU ─────────────────────────────────────────────────────────────────────
function context(){
  if(glc) return glc;
  const cv = document.createElement('canvas');
  cv.width = BW; cv.height = BH;
  const gl = cv.getContext('webgl', { antialias: false, depth: false, stencil: false, preserveDrawingBuffer: true });
  if(!gl) throw new Error('no WebGL for the bake');
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  glc = { gl, progs: new Map(), list: gl.createTexture() };
  return glc;
}

const VS = 'attribute vec2 a; void main(){ gl_Position = vec4(a, 0.0, 1.0); }';
export function fragment(s){
  return `precision highp float;
${G.defines(s)}
float g_boxCol; float g_sphCol; float g_colOn;
uniform int u_colorSource; uniform vec3 u_camPos; uniform float u_lens; uniform vec2 u_resolution; uniform float u_detail;
${G.UNIFORMS}
${G.source(s)}
uniform float u_bMode;        // 0: cell centres, 1: brick samples
uniform float u_bBase;        // first cell (mode 0) or brick (mode 1) of this batch
uniform float u_bCount;       // samples in this batch
uniform float u_bUnit;        // d is written in these units
uniform vec3 u_bLo; uniform vec3 u_bG; uniform float u_bCell;
uniform sampler2D u_bList; uniform float u_bListW; uniform float u_bListH;
void main(){
  float local = floor(gl_FragCoord.y) * ${BW}.0 + floor(gl_FragCoord.x);
  if (local >= u_bCount) { gl_FragColor = vec4(0.0); return; }
  vec3 p;
  if (u_bMode < 0.5) {
    float i = u_bBase + local;
    float z = floor((i + 0.5) / (u_bG.x * u_bG.y));
    float r = i - z * u_bG.x * u_bG.y;
    float y = floor((r + 0.5) / u_bG.x);
    p = u_bLo + (vec3(r - y * u_bG.x, y, z) + 0.5) * u_bCell;
  } else {
    float b = floor((local + 0.5) / ${SAMPLES_PER_BRICK}.0);
    float j = local - b * ${SAMPLES_PER_BRICK}.0;
    b += u_bBase;
    float ly = floor((b + 0.5) / u_bListW);
    vec3 c = floor(texture2D(u_bList, vec2(b - ly * u_bListW + 0.5, ly + 0.5) / vec2(u_bListW, u_bListH)).rgb * 255.0 + 0.5);
    float sz = floor((j + 0.5) / 81.0);
    float sr = j - sz * 81.0;
    float sy = floor((sr + 0.5) / 9.0);
    p = u_bLo + (c + vec3(sr - sy * 9.0, sy, sz) / 8.0) * u_bCell;
  }
  float trap;
  float d = mapLocal(p, trap);
  float u = clamp((d / u_bUnit - (${ENC_LO}.0)) / ${ENC_SPAN}.0, 0.0, 1.0) * 65535.0;
  float hi = floor(u / 256.0);
  gl_FragColor = vec4(hi / 255.0, (u - hi * 256.0) / 255.0, clamp(trap * 0.4, 0.0, 1.0), 1.0);
}`;
}

function program(s){
  const { gl, progs } = context();
  const key = G.specKey(s);
  if(progs.has(key)) return progs.get(key);
  const sh = (t, src) => {
    const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o);
    if(!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error('bake shader: ' + gl.getShaderInfoLog(o));
    return o;
  };
  const pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fragment(s)));
  gl.bindAttribLocation(pr, 0, 'a');
  gl.linkProgram(pr);
  if(!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error('bake link: ' + gl.getProgramInfoLog(pr));
  const n = gl.getProgramParameter(pr, gl.ACTIVE_UNIFORMS), info = new Map();
  for(let i = 0; i < n; i++){ const u = gl.getActiveUniform(pr, i); info.set(u.name, { type: u.type, loc: gl.getUniformLocation(pr, u.name) }); }
  const P = { pr, info };
  progs.set(key, P);
  return P;
}

function setUniforms(P, all){
  const { gl } = glc;
  for(const [name, { type, loc }] of P.info){
    let val = all[name];
    if(val === undefined) continue;
    val = [].concat(val);
    if(type === gl.FLOAT) gl.uniform1fv(loc, val);
    else if(type === gl.FLOAT_VEC2) gl.uniform2fv(loc, val);
    else if(type === gl.FLOAT_VEC3) gl.uniform3fv(loc, val);
    else if(type === gl.FLOAT_VEC4) gl.uniform4fv(loc, val);
    else if(type === gl.FLOAT_MAT3) gl.uniformMatrix3fv(loc, false, val);
    else if(type === gl.INT || type === gl.BOOL || type === gl.SAMPLER_2D) gl.uniform1iv(loc, val.map(x => x | 0));
  }
}

function draw(P, all, count){
  const { gl } = glc;
  gl.useProgram(P.pr);
  setUniforms(P, { ...all, u_bCount: count });
  gl.viewport(0, 0, BW, BH);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const px = new Uint8Array(BW * BH * 4);
  gl.readPixels(0, 0, BW, BH, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return px;
}

const tick = () => new Promise(r => setTimeout(r, 0));

async function run(id){
  if(!wantJob) return;
  const key = wantKey, { U, maps, grid } = wantJob;
  busy = true;
  const t0 = performance.now();
  try {
    if(!maps.length || !maps.hull){ status({ state: 'empty' }); return; }
    const g = bakeGrid(maps.hull, grid);
    const [Gx, Gy, Gz] = g.grid, nCell = Gx * Gy * Gz;
    // depth: leaves of the slowest-shrinking branch under half a voxel
    const span = Math.max(...[0, 1, 2].map(a => maps.hull.hi[a] - maps.hull.lo[a]), 1e-6);
    const r = Math.min(0.995, Math.max(0.05, ...maps.map(m => Math.abs(m.vamt ?? 1) / Math.max(m.expand || 1, 1e-6))));
    const iters = Math.max(6, Math.min(G.MAX_ITERS, Math.ceil(Math.log(g.voxel * 0.5 / span) / Math.log(r))));
    const s = G.spec(U.__f);
    const P = program(s);
    const all = {
      ...U, u_lodPix: 0, u_fIters: iters, u_restFloor: 0,
      u_colorSource: 0, u_camPos: [0, 0, 0], u_lens: 1, u_resolution: [BW, BH], u_detail: 1,
      u_bLo: g.lo, u_bG: g.grid, u_bCell: g.cell, u_bList: 5,
    };
    const { gl } = glc;
    // pass 1: cell centres
    const dCentre = new Float32Array(nCell);
    for(let base = 0; base < nCell; base += BW * BH){
      if(id !== runId) return;
      const count = Math.min(BW * BH, nCell - base);
      const px = draw(P, { ...all, u_bMode: 0, u_bBase: base, u_bUnit: g.cell }, count);
      for(let i = 0; i < count; i++) dCentre[base + i] = decodeSample(px, i, g.cell);
      status({ state: 'building', progress: 0.1 * (base + count) / nCell });
      await tick();
    }
    // pass 2: every sample of the bricks near the surface
    const bricks = nearCells(g, dCentre);
    const nB = bricks.length;
    const LW = 4096, LH = Math.max(1, Math.ceil(nB / LW));
    const list = new Uint8Array(LW * LH * 4);
    bricks.forEach((c, b) => { list[b * 4] = c % Gx; list[b * 4 + 1] = Math.floor(c / Gx) % Gy; list[b * 4 + 2] = Math.floor(c / (Gx * Gy)); });
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, glc.list);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, LW, LH, 0, gl.RGBA, gl.UNSIGNED_BYTE, list);
    for(const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const d = new Float32Array(nB * SAMPLES_PER_BRICK), col = new Uint8Array(nB * SAMPLES_PER_BRICK);
    const per = Math.floor(BW * BH / SAMPLES_PER_BRICK);
    for(let b0 = 0; b0 < nB; b0 += per){
      if(id !== runId) return;
      const nb = Math.min(per, nB - b0), count = nb * SAMPLES_PER_BRICK;
      const px = draw(P, { ...all, u_bMode: 1, u_bBase: b0, u_bUnit: g.voxel, u_bListW: LW, u_bListH: LH }, count);
      const o = b0 * SAMPLES_PER_BRICK;
      for(let i = 0; i < count; i++){ d[o + i] = decodeSample(px, i, g.voxel); col[o + i] = px[i * 4 + 2]; }
      status({ state: 'building', progress: 0.1 + 0.85 * (b0 + nb) / nB });
      await tick();
    }
    if(id !== runId) return;
    const bake = assemble(g, dCentre, bricks, d, col);
    const tex = { w: bake.w, h: bake.h, data: bake.data };
    if(upload('bake', tex) === false){
      status({ state: 'error', message: `bake texture ${bake.w}×${bake.h} is too big for this GPU — pick a lower Bake Detail` });
      return;
    }
    const ms = performance.now() - t0;
    cur = { key, bake, meta: { ...bake.meta, iters }, tex, ms };
    status({ state: 'ready', meta: cur.meta, ms });
    ctx.redraw();
  } catch(e){
    console.error(e);
    status({ state: 'error', message: String(e && e.message || e).slice(0, 200) });
  } finally {
    if(id === runId) busy = false;
  }
}

export const bakeBusy = () => busy;
// for tests: the bake on the GPU now
export const bakeCurrent = () => cur;
