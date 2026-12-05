// Aktis formula GLSL: the solid IFS distance estimator, for Organon (GLSL ES 1.00).
//
// The estimator runs the IFS BACKWARDS. The attractor satisfies A = ∪ f_k(A), so a
// point near A lies near some f_k(A), and f_k⁻¹ carries it back one level. After
// `iterations` levels the point is compared with the primitive, and the distance is
// divided by the accumulated expansion s.
//
// FIXED COST, BY DESIGN. Where the transforms' images overlap, a point has several
// valid preimages and the right answer is the minimum over all of them. Searching the
// whole tree (Aktis's exact search) has a cost that changes wildly from point to point;
// on a GPU that reset the driver. Here every point does the same amount of work, as
// Kyma's and Eidos's formulas do: a BEAM of the `Search Width` best branches is kept at
// every level (best = nearest image box). The branches the beam drops are not lost —
// each one's box distance is a lower bound on everything below it, so it stays in the
// answer as `rest`. Only a branch dropped while the point is INSIDE its box (several
// overlapping boxes contain it, more than the beam holds) can't be bounded; that is the
// one place a fin can appear, and a wider beam removes it.
//
// Everything structural (the number of transforms, each one's variation and post
// variation, the beam width, the primitive) is compiled in; matrices, amounts,
// parameters, colours and the depth are uniforms, so dragging never recompiles.

import { V_INV, CPLX } from './vinv.js';
import { FLAME_VARIATIONS } from './flame.js';
import { TILES_X, TILE_W, LTILES_X, LTILE_W, RV } from './volume-core.js';
import { C_Q, D_Q, D_LO } from './bake-core.js';

export const MAX_ITERS = 64;

// Per-transform data, packed into vec4 / vec3 / mat3 arrays (Organon uploads those).
export const UNIFORMS = `
uniform mat3  u_fMi[FLAME_N];   // inverse affine (without the variation amount)
uniform vec4  u_fTE[FLAME_N];   // xyz: inverse translation, w: the inverse's operator norm
uniform vec4  u_fA[FLAME_N];    // x: variation amount, y: colour, z: post amount
uniform vec3  u_fBLo[FLAME_N];  // image box of the transform (box trim applied)
uniform vec3  u_fBHi[FLAME_N];
#ifdef HAS_VP
uniform vec4  u_fVP[FLAME_N];
uniform vec4  u_fVQ[FLAME_N];
uniform vec4  u_fVR[FLAME_N];
#endif
#ifdef HAS_PVP
uniform vec4  u_fPP[FLAME_N];
uniform vec4  u_fPQ[FLAME_N];
uniform vec4  u_fPR[FLAME_N];
#endif
uniform vec3  u_hullLo;
uniform vec3  u_hullHi;
uniform int   u_fIters;
uniform float u_primSize;
uniform float u_primPad;        // how far the primitive reaches outside the hull
uniform float u_colSpeed;
uniform float u_early;          // far-field early-out, attractor units (1e30 = off)
uniform float u_restFloor;      // smallest step a dropped branch may hold the ray to
uniform float u_leafSize;       // size of the primitive at level 0 (attractor units)
uniform float u_lodPix;         // 0 = fixed depth; else a branch stops once its leaf is this many pixels
uniform mat3  u_akObjInv;       // Organon's object transform (its own uniforms come later in the shader)
uniform vec3  u_akObjPos;
uniform float u_akObjScale;
uniform float u_akNormPix;      // Normal Smoothing, in pixels (Organon NORMAL_PIX)
// Density solid (volume.js, volume-core.js): the sparse brick volume on Organon's formula
// texture unit
uniform sampler2D u_fTex;
uniform vec2  u_vTex;           // texture size in texels
uniform vec3  u_vLo;            // grid corner
uniform vec3  u_vG;             // cells per axis
uniform float u_vCell;          // cell size (8 voxels)
uniform float u_vR0;            // first row of bricks
uniform float u_vR1;            // first row of L tiles
uniform float u_vLevel;         // Surface Level
uniform float u_vReady;         // 0 while the first volume is being built
uniform float u_vNormMin;       // normals over at least this many world units (one voxel)
uniform float u_vOff;           // baked exact solid: the surface this far out of the baked estimate
`;

const PRIM_SRC = [
  `float ak_prim(vec3 p){
  vec3 c = (u_hullLo + u_hullHi) * 0.5, h = (u_hullHi - u_hullLo) * 0.5;
  vec3 q = abs(p - c) - h;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}`,
  `float ak_prim(vec3 p){ return length(p) - u_primSize; }`,
  `float ak_prim(vec3 p){
  vec3 q = abs(p) - vec3(u_primSize);
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}`,
  `float ak_prim(vec3 p){ vec3 q = abs(p); return (q.x + q.y + q.z - u_primSize) * 0.57735027; }`,
];

// The Aktis inverse reads uFlameVAmt[k] / uFlameVP[k] …; here they are the walk's locals for
// the transform being undone (fetched once from the arrays by a constant index).
function inverseCode(v, post){
  let c = V_INV[v]('K');
  c = c.replace(/uFlameVAmt\[K\]/g, post ? 'fA.z' : 'fA.x')
       .replace(/uFlameVP\[K\]/g, post ? 'fPP' : 'fVP')
       .replace(/uFlameVQ\[K\]/g, post ? 'fPQ' : 'fVQ')
       .replace(/uFlameVR\[K\]/g, post ? 'fPR' : 'fVR')
       .replace(/\brotE3inv\(/g, 'ak_rotE3inv(')
       .replace(/\bPI\b/g, 'AK_PI');
  return c;
}
const hyper = s => s.replace(/\bsinh\(/g, 'ak_sinh(').replace(/\bcosh\(/g, 'ak_cosh(');

// Undo transform k's variations (post first: it was applied last), then its affine.
function chain(v, pv){
  const main = inverseCode(v, false);
  if(pv < 0) return main;
  return `${inverseCode(pv, true)}
      float veP = ve;
      if(veP < 1e11){
${main}
        ve *= veP;
      } else { q = vec3(1e12); ve = 1e12; }`;
}

// Density solid: (Surface Level − f) / L in brick and ring cells (f and L trilinear), at least
// the distance to the nearest cell that can reach the level, a cell distance transform further
// out (volume-core.js has the layout; sampleVolume is the same code in JS).
function buildVolumeSource(){
  return `
vec4 ak_vt(vec2 t){ return texture2D(u_fTex, (t + 0.5) / u_vTex); }

float ak_vde(vec3 q, out float f, out float col){
  vec3 ci = min(floor(q), u_vG - 1.0);
  vec3 l = q - ci;
  float ii = ci.x + u_vG.x * (ci.y + u_vG.y * ci.z);
  float iy = floor((ii + 0.5) / u_vTex.x);
  vec4 e = floor(ak_vt(vec2(ii - iy * u_vTex.x, iy)) * 255.0 + 0.5);
  f = 0.0; col = 0.5;
  // the nearest cell that can reach this Surface Level (bucket k of NBUCKET)
  float k = floor(clamp(u_vLevel, 0.0, 0.999) * 8.0);
  float bi = u_vG.x * u_vG.y * u_vG.z + 2.0 * ii + step(3.5, k);
  float by = floor((bi + 0.5) / u_vTex.x);
  vec4 bt = floor(ak_vt(vec2(bi - by * u_vTex.x, by)) * 255.0 + 0.5);
  float kk = k - 4.0 * step(3.5, k);
  float far = (dot(bt, vec4(equal(vec4(kk), vec4(0.0, 1.0, 2.0, 3.0)))) * 0.125 - 1.7320508) * u_vCell;
  if (e.b > 1.5) return max(far, (e.b * 0.125 - 1.7320508) * u_vCell);
  float vox = u_vCell * 0.125;
  float rv = ${RV}.0 * vox;
  if (far >= rv) return far;      // the brick estimate is never above rv
  float id = e.r + e.g * 256.0 + e.a * 65536.0;
  if (e.b < 0.5) {
    float row = floor((id + 0.5) / ${TILES_X}.0);
    vec3 s = l * 8.0;
    vec3 s0 = min(floor(s), 7.0);
    vec3 fr = s - s0;
    vec2 X = vec2((id - row * ${TILES_X}.0) * ${TILE_W}.0 + s0.z * 9.0 + s0.x, u_vR0 + row * 9.0 + s0.y);
    vec4 m = mix(mix(ak_vt(X), ak_vt(X + vec2(1.0, 0.0)), fr.x),
                 mix(ak_vt(X + vec2(0.0, 1.0)), ak_vt(X + vec2(1.0, 1.0)), fr.x), fr.y);
    f = mix(m.r, m.b, fr.z);
    col = mix(m.g, m.a, fr.z);
  }
  float row = floor((id + 0.5) / ${LTILES_X}.0);
  vec3 s = l * 4.0;
  vec3 s0 = min(floor(s), 3.0);
  vec3 fr = s - s0;
  vec2 X = vec2((id - row * ${LTILES_X}.0) * ${LTILE_W}.0 + s0.z * 4.0 + s0.x, u_vR1 + row * 4.0 + s0.y);
  vec4 a = ak_vt(X), b = ak_vt(X + vec2(4.0, 0.0));
  float L = mix(mix(mix(a.r, a.g, fr.x), mix(a.b, a.a, fr.x), fr.y),
                mix(mix(b.r, b.g, fr.x), mix(b.b, b.a, fr.x), fr.y), fr.z);
  float Lw = 1.7320508 * L / vox;
  return max(far, Lw > 1e-6 ? clamp((u_vLevel - f) / Lw, -rv, rv) : rv);
}

float mapLocal(vec3 p, out float trap){
#ifdef HAS_MAT
  g_texDone = false;
#endif
  g_boxCol = 0.0;
  g_sphCol = 0.0;
  g_colOn = 1.0;
  if (u_vReady < 0.5) { trap = 0.0; return 1e3; }
  vec3 g = (p - u_vLo) / u_vCell;
  vec3 q = clamp(g, vec3(0.0), u_vG);
  float outside = length(g - q) * u_vCell;
  float f, col;
  float de = ak_vde(q, f, col);
  // outside the grid box: everything is inside it, so the box distance and the distance from
  // the nearest box point combine (that point is the projection: the two legs are at right angles)
  float d = outside > 0.0 ? length(vec2(outside, max(de, 0.0))) : de;
  g_boxCol = col * 8.0;
#ifdef HAS_MAT
  g_orbit = dot(p, p);
  if (g_texProbe && !g_texDone) { g_texZ = p; g_texDone = true; }
#endif
  if (u_colorSource == 1) trap = dot(p, p);
  else if (u_colorSource == 2) trap = f * 2.0;
  else trap = col * 2.5;     // palette(trap * 0.4) → the flame colour itself
  return d;
}`;
}

// Baked exact solid (bake.js, bake-core.js): the exact estimate sampled into the density's
// brick layout. In a brick: trilinear distance and colour; elsewhere the centre estimate less
// the distance to the centre (bake-core.js sampleBake is the same code in JS).
function buildBakeSource(){
  return `
vec4 ak_vt(vec2 t){ return texture2D(u_fTex, (t + 0.5) / u_vTex); }

float ak_bde(vec3 q, out float col){
  vec3 ci = min(floor(q), u_vG - 1.0);
  vec3 l = q - ci;
  float ii = ci.x + u_vG.x * (ci.y + u_vG.y * ci.z);
  float iy = floor((ii + 0.5) / u_vTex.x);
  vec4 e = floor(ak_vt(vec2(ii - iy * u_vTex.x, iy)) * 255.0 + 0.5);
  col = 0.5;
  if (e.b > 254.5) return -u_vCell;
  if (e.b > 0.5) return (e.b - 1.0) / ${C_Q}.0 * u_vCell - length(l - 0.5) * u_vCell - u_vOff;
  float id = e.r + e.g * 256.0 + e.a * 65536.0;
  float row = floor((id + 0.5) / ${TILES_X}.0);
  vec3 s = l * 8.0;
  vec3 s0 = min(floor(s), 7.0);
  vec3 fr = s - s0;
  vec2 X = vec2((id - row * ${TILES_X}.0) * ${TILE_W}.0 + s0.z * 9.0 + s0.x, u_vR0 + row * 9.0 + s0.y);
  vec4 m = mix(mix(ak_vt(X), ak_vt(X + vec2(1.0, 0.0)), fr.x),
               mix(ak_vt(X + vec2(0.0, 1.0)), ak_vt(X + vec2(1.0, 1.0)), fr.x), fr.y);
  col = mix(m.g, m.a, fr.z);
  return (mix(m.r, m.b, fr.z) * ${255 / D_Q} + ${D_LO}.0) * u_vCell * 0.125 - u_vOff;
}

float mapLocal(vec3 p, out float trap){
#ifdef HAS_MAT
  g_texDone = false;
#endif
  g_boxCol = 0.0;
  g_sphCol = 0.0;
  g_colOn = 1.0;
  if (u_vReady < 0.5) { trap = 0.0; return 1e3; }
  vec3 g = (p - u_vLo) / u_vCell;
  vec3 q = clamp(g, vec3(0.0), u_vG);
  float outside = length(g - q) * u_vCell;
  float col;
  float de = ak_bde(q, col);
  float d = outside > 0.0 ? length(vec2(outside, max(de, 0.0))) : de;
  g_boxCol = col * 8.0;
#ifdef HAS_MAT
  g_orbit = dot(p, p);
  if (g_texProbe && !g_texDone) { g_texZ = p; g_texDone = true; }
#endif
  if (u_colorSource == 1) trap = dot(p, p);
  else trap = col * 2.5;     // palette(trap * 0.4) → the flame colour itself
  return d;
}`;
}

// spec → straight-line source
function build(spec){
  const { n, vars, post, beam: K, prim } = spec;
  const needVP = vars.some(v => FLAME_VARIATIONS[v].params.length);
  const needPVP = post.some(v => v >= 0 && FLAME_VARIATIONS[v].params.length);
  const L = [];

  L.push(`
#ifndef AK_PI
#define AK_PI 3.14159265359
#endif
float ak_sinh(float x){ return 0.5 * (exp(x) - exp(-x)); }
float ak_cosh(float x){ return 0.5 * (exp(x) + exp(-x)); }
vec3 ak_rotX(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(p.x, c*p.y - s*p.z, s*p.y + c*p.z); }
vec3 ak_rotY(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(c*p.x + s*p.z, p.y, -s*p.x + c*p.z); }
vec3 ak_rotZ(vec3 p, float a){ float c = cos(a), s = sin(a); return vec3(c*p.x - s*p.y, s*p.x + c*p.y, p.z); }
vec3 ak_rotE3inv(vec3 p, vec3 d){ const float DG = 0.01745329252; return ak_rotX(ak_rotY(ak_rotZ(p, -d.z*DG), -d.y*DG), -d.x*DG); }
float ak_sdBox(vec3 p, vec3 lo, vec3 hi){
  vec3 c = (lo + hi) * 0.5, h = (hi - lo) * 0.5;
  vec3 q = abs(p - c) - h;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}
float ak_hull(vec3 p){ return ak_sdBox(p, u_hullLo, u_hullHi) - u_primPad; }`);
  L.push(hyper(CPLX).replace(/\bPI\b/g, 'AK_PI'));
  L.push(PRIM_SRC[prim]);

  // Undo transform k at point q: returns the preimage, ex = the inverse's expansion.
  // Data for k comes out of the arrays with constant indices (GLSL ES 1.00 asks for those).
  const fetch = k => `    if(k == ${k}){ Mi = u_fMi[${k}]; TE = u_fTE[${k}]; fA = u_fA[${k}];${needVP ? ` fVP = u_fVP[${k}]; fVQ = u_fVQ[${k}]; fVR = u_fVR[${k}];` : ''}${needPVP ? ` fPP = u_fPP[${k}]; fPQ = u_fPQ[${k}]; fPR = u_fPR[${k}];` : ''} }`;
  const groups = new Map();
  vars.forEach((v, k) => { const key = v + '/' + post[k]; if(!groups.has(key)) groups.set(key, { v, pv: post[k], ks: [] }); groups.get(key).ks.push(k); });
  const G = [...groups.values()];
  const inv = G.length === 1 ? chain(G[0].v, G[0].pv) : G.map((g, gi) => {
    const cond = g.ks.map(k => `k == ${k}`).join(' || ');
    return `    ${gi ? 'else ' : ''}${gi === G.length - 1 ? '' : `if(${cond})`}{
${chain(g.v, g.pv)}
    }`;
  }).join('\n');
  L.push(`
vec3 ak_undo(vec3 q, int k, out float ex, out float col){
  mat3 Mi = mat3(1.0); vec4 TE = vec4(0.0); vec4 fA = vec4(1.0, 0.5, 1.0, 0.0);
  ${needVP ? 'vec4 fVP = vec4(0.0), fVQ = vec4(0.0), fVR = vec4(0.0);' : ''}
  ${needPVP ? 'vec4 fPP = vec4(0.0), fPQ = vec4(0.0), fPR = vec4(0.0);' : ''}
${Array.from({ length: n }, (_, k) => fetch(k)).join('\n')}
  float ve = 1.0;
${inv}
  col = fA.y;
  if(ve > 1e11){ ex = 1e12; return vec3(1e12); }
  ex = ve * TE.w;
  return Mi * q + TE.xyz;
}`);

  // Bound of child k from a node at q with expansion s.
  L.push(`
float ak_childBound(vec3 q, int k, float s){
  vec3 lo = u_fBLo[0], hi = u_fBHi[0];
${Array.from({ length: n - 1 }, (_, i) => `  if(k == ${i + 1}){ lo = u_fBLo[${i + 1}]; hi = u_fBHi[${i + 1}]; }`).join('\n')}
  return (ak_sdBox(q, lo, hi) - u_primPad) / s;
}`);

  // ── the walk ── K slots kept in scalars (no dynamic indexing anywhere)
  const S = [...Array(K).keys()];
  // Keep the K smallest candidate bounds in c{j}s (ascending); a dropped bound goes to rest.
  const insert = (bnd, k, b) => {
    const lines = [];
    const shift = j => `c${j}s = c${j - 1}s; c${j}k = c${j - 1}k; c${j}b = c${j - 1}b;`;
    const put = j => `c${j}s = ${bnd}; c${j}k = ${k}; c${j}b = ${b};`;
    // position search from the bottom
    let code = '';
    for(let j = K - 1; j >= 0; j--){
      if(j === K - 1) code = `if(${bnd} < c${j}s){\n          if(c${j}s < 1e19 && c${j}s > 0.0) ak_rest(rest, rcol, c${j}s, (${pick(j, 'a')}) + kp * (${pick(j, 'l')}));\n`;
      if(j > 0) code += `          if(${bnd} < c${j - 1}s){ ${shift(j)}\n`;
      else code += `          ${put(0)}\n`;
    }
    for(let j = 1; j < K; j++) code += `          } else { ${put(j)} }\n`;
    code += `        } else if(${bnd} > 0.0) ak_rest(rest, rcol, ${bnd}, a${b} + kp * u_fA[${k}].y);`;
    lines.push(code);
    return lines.join('\n');
  };

  const pick = (j, what) => K === 1 ? `${what}0` :
    S.map(b => b === K - 1 ? `${what}${b}` : `c${j}b == ${b} ? ${what}${b} : `).join('');

  L.push(`
void ak_rest(inout float rest, inout float rcol, float v, float c){ if (v < rest) { rest = v; rcol = c; } }

float mapLocal(vec3 p, out float trap) {
#ifdef HAS_MAT
  g_texDone = false;
#endif
  g_boxCol = 0.0;
  g_sphCol = 0.0;
  g_colOn = 1.0;
${S.map(b => `  vec3 q${b} = p; float s${b} = 1.0; float a${b} = 0.0; float l${b} = 0.5; float t${b} = 1e10; bool on${b} = ${b === 0 ? 'true' : 'false'};`).join('\n')}
  float rest = 1e10;        // smallest bound of a branch the beam closed or dropped
  float rcol = 0.5;         // … and that branch's colour
  float best = 1e10; float fcol = 0.5; float orb = 1e10; float sBest = 1.0; vec3 qBest = p;
  // Depth to pixel size: a branch whose leaf has shrunk below u_lodPix pixels (seen from the
  // camera) stops there. Its leaf is within one leaf of the true surface, so nothing finer
  // would show — and branches near the camera keep going, so the steps stay below a pixel.
  float pix = 0.0;
  if (u_lodPix > 0.0) {
    vec3 camL = u_akObjInv * (u_camPos - u_akObjPos) / u_akObjScale;
    pix = max(length(p - camL), 1e-4) * u_lodPix / (u_lens * min(u_resolution.x, u_resolution.y) * u_detail);
  }
  float kp = 1.0;           // (1 - colour speed)^level
  float keep = 1.0 - u_colSpeed;
  for (int i = 0; i < ${MAX_ITERS}; i++) {
    if (i >= u_fIters) break;
${S.map(j => `    float c${j}s = 1e20; int c${j}k = 0; int c${j}b = 0;`).join('\n')}
${S.map(b => `    if (on${b} && u_leafSize < pix * s${b}) {
      float v = ak_prim(q${b}) / s${b};
      if (v < best) { best = v; fcol = a${b} + kp * l${b}; orb = t${b}; sBest = s${b}; qBest = q${b}; }
      on${b} = false;
    }
    if (on${b}) {
      float hp = ak_hull(q${b});
      if (hp > u_early) { ak_rest(rest, rcol, hp / s${b}, a${b} + kp * l${b}); on${b} = false; }
      else {
${Array.from({ length: n }, (_, k) => `        { float bd = ak_childBound(q${b}, ${k}, s${b});
        ${insert('bd', k, b)} }`).join('\n')}
      }
    }`).join('\n')}
    if (c0s > 1e19) break;  // nothing left to follow
${S.map(j => `    vec3 nq${j} = vec3(0.0); float ns${j} = 1.0; float na${j} = 0.0; float nl${j} = 0.5; float nt${j} = 1e10; bool non${j} = false;
    if (c${j}s < 1e19) {
      vec3 sq = ${pick(j, 'q')}; float ss = ${pick(j, 's')};
      float sa = ${pick(j, 'a')}; float st = ${pick(j, 't')};
      float ex, col;
      vec3 r = ak_undo(sq, c${j}k, ex, col);
      if (ex < 1e11) {
        nq${j} = r; ns${j} = ss * ex; na${j} = sa + kp * u_colSpeed * col; nl${j} = col;
        nt${j} = min(st, dot(r, r)); non${j} = true;
      } else if (c${j}s > 0.0) ak_rest(rest, rcol, c${j}s, sa + kp * (${pick(j, 'l')}));
    }`).join('\n')}
${S.map(j => `    q${j} = nq${j}; s${j} = ns${j}; a${j} = na${j}; l${j} = nl${j}; t${j} = nt${j}; on${j} = non${j};`).join('\n')}
    kp *= keep;
  }
  // leaves: the primitive at the deepest level reached
${S.map(b => `  if (on${b}) { float v = ak_prim(q${b}) / s${b}; if (v < best) { best = v; fcol = a${b} + kp * l${b}; orb = t${b}; sBest = s${b}; qBest = q${b}; } }`).join('\n')}
  // A dropped branch's bound is a true lower bound, but a ray that reaches its box face with
  // nothing there must not stop on it: the floor keeps it creeping through.
  float d = min(best, max(rest, u_restFloor));
  // a ray can stop on a dropped branch's bound before any branch reaches a leaf (always, near
  // enough, with a fixed depth): colour it as that branch, not as the 0.5 the walk starts with
  if (best > max(rest, u_restFloor)) fcol = rcol;
  g_boxCol = fcol * 8.0;
#ifdef HAS_MAT
  g_orbit = orb;
  if (g_texProbe && !g_texDone) { g_texZ = qBest; g_texDone = true; }
#endif
  if (u_colorSource == 1) trap = orb;
  else if (u_colorSource == 2) trap = log(max(sBest, 1.0)) * 0.25;
  else trap = fcol * 2.5;     // palette(trap * 0.4) → the flame colour itself
  return d;
}`);
  return L.join('\n');
}

// ── spec ─────────────────────────────────────────────────────────────────────
export function spec(raw){
  const r = raw || DEFAULT_SPEC;
  const n = Math.max(1, Math.min(24, r.n | 0));
  const fix = v => Math.max(0, Math.min(FLAME_VARIATIONS.length - 1, v | 0));
  const vars = Array.from({ length: n }, (_, k) => fix((r.vars || [])[k]));
  const post = Array.from({ length: n }, (_, k) => { const v = (r.post || [])[k]; return v === undefined || v === null || (v | 0) < 0 ? -1 : fix(v); });
  const beam = Math.max(1, Math.min(4, r.beam | 0 || 1));
  if(r.vol) return { n: 1, vars: [0], post: [-1], beam: 1, prim: 0, vol: true };
  if(r.bake) return { n: 1, vars: [0], post: [-1], beam: 1, prim: 0, vol: false, bake: true };
  return { n, vars, post, beam, prim: Math.max(0, Math.min(3, r.prim | 0)), vol: false };
}
export const specKey = s => s.vol ? 'akdensity' : s.bake ? 'akbake' : `ak${s.n}|${s.vars.join('.')}|${s.post.join('.')}|b${s.beam}|p${s.prim}`;
export const DEFAULT_SPEC = { n: 4, vars: [0, 0, 0, 0], post: [-1, -1, -1, -1], beam: 2, prim: 0 };

const cache = new Map();
export function source(s){
  const key = specKey(s);
  if(!cache.has(key)) cache.set(key, s.vol ? buildVolumeSource() : s.bake ? buildBakeSource() : build(s));
  return cache.get(key);
}
export function defines(s){
  const vp = s.vars.some(v => FLAME_VARIATIONS[v].params.length);
  const pvp = s.post.some(v => v >= 0 && FLAME_VARIATIONS[v].params.length);
  // Away from the solid this DE is only a bound — box distances, divided by the Lipschitz bound
  // of every warp (swirl and the like) on the way down — often far below the true distance.
  // Rays crawl through those regions and run out of steps, and anything that reads the DE's
  // size sees the bound's shape. Organon's opt-ins for that:
  //   STRANDED_AS_MISS  a ray out of steps found no surface: finish it on the ground / sky
  //   VOL_BY_LENGTH     volumetric haze by path length, not weighted toward small DE values
  //   SHADOW_HARD       shadows from occlusion only (the soft penumbra term is k·DE/t)
  //   NORMAL_PIX k      normals over k pixels, and
  //   HIT_PIX k/2       hits on the level set k/2 pixels out (Smoothing). The surface is a
  //                     staircase of leaf boxes; hit exactly and seen at a grazing angle it
  //                     aliases into moiré fringes that crawl as the view turns. A pixel out,
  //                     the staircase has merged into one smooth offset surface.
  //   NORMAL_MIN        (density) normals over at least a voxel: the trilinear field's
  //                     gradient jumps at voxel faces
  // The density solid has no HIT_PIX: its estimate is capped at a couple of voxels near the
  // flame, so a hit threshold of a pixel would stop rays anywhere near it once a voxel is
  // smaller than a pixel. The field is smooth, so the exact hit doesn't alias.
  if(s.bake) return `#define FLAME_N 1\n#define STRANDED_AS_MISS\n#define VOL_BY_LENGTH\n#define VOL_LEN_K 0.15\n#define SHADOW_HARD\n#define NORMAL_PIX u_akNormPix\n#define NORMAL_MIN u_vNormMin\n`;
  if(s.vol) return `#define FLAME_N 1\n#define AK_VOLUME\n#define STRANDED_AS_MISS\n#define VOL_BY_LENGTH\n#define VOL_LEN_K 0.15\n#define SHADOW_HARD\n#define NORMAL_PIX u_akNormPix\n#define NORMAL_MIN u_vNormMin\n`;
  return `#define FLAME_N ${s.n}\n#define STRANDED_AS_MISS\n#define VOL_BY_LENGTH\n#define VOL_LEN_K 0.15\n#define SHADOW_HARD\n#define NORMAL_PIX u_akNormPix\n#define HIT_PIX (0.5 * u_akNormPix)\n` + (vp ? '#define HAS_VP\n' : '') + (pvp ? '#define HAS_PVP\n' : '');
}
