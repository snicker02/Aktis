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
// Point-cloud solid (volume.js, volume-core.js): the k-d tree of chaos-game points on
// Organon's formula texture unit
uniform sampler2D u_fTex;
uniform vec2  u_cTex;           // texture size in texels
uniform vec3  u_cRootLo;        // root box corner
uniform vec3  u_cRootExt;       // root box size
uniform float u_cDepth;         // tree levels (leaves = 2^depth)
uniform float u_cLeafBase;      // 2^depth: heap index of the first leaf
uniform float u_cPtBase;        // texel of the first point
uniform float u_cR;             // sphere radius around each point
uniform float u_cStop;          // stop descending once the nearest box is this many box sizes away
uniform float u_cExact;         // a skipped box this close (less the radius) → exact search
uniform float u_cReady;         // 0 while the first cloud is being built
uniform float u_cNormMin;       // normals over at least this many world units (Organon NORMAL_MIN)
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

// Point-cloud solid: distance to the union of spheres around the points (volume-core.js layout).
// Two passes:
//  1. a BEAM walk down the implicit k-d tree keeping the B nearest boxes per level. Every
//     decoded box holds all the points under it, so a box's distance is a lower bound for them;
//     boxes the beam drops go to `rest`. Far from the cloud it stops as soon as the nearest box
//     is far compared with its own size — that distance is a good, safe step.
//  2. if a dropped box is nearer than the points the beam found and the ray is close to it, the
//     beam's answer can't be trusted (a ray would stop on that box's face): an EXACT nearest-
//     point search, a stackless depth-first walk of the heap (parent = n/2, so no stack is
//     needed), seeded with the beam's best point so it prunes hard. If it runs out of steps
//     the pending boxes along its path give a safe lower bound.
function buildCloudSource(B){
  const S = [...Array(B).keys()];
  const shift = j => `c${j}s = c${j - 1}s; c${j}n = c${j - 1}n; c${j}lo = c${j - 1}lo; c${j}hi = c${j - 1}hi;`;
  const put = j => `c${j}s = bd; c${j}n = cn; c${j}lo = clo; c${j}hi = chi;`;
  let ins = '';
  for(let j = B - 1; j >= 0; j--){
    if(j === B - 1) ins = `if(bd < c${j}s){\n          if(c${j}s < 1e19) rest = min(rest, c${j}s);\n`;
    if(j > 0) ins += `          if(bd < c${j - 1}s){ ${shift(j)}\n`;
    else ins += `          ${put(0)}\n`;
  }
  for(let j = 1; j < B; j++) ins += `          } else { ${put(j)} }\n`;
  ins += `        } else rest = min(rest, bd);`;
  const leafTest = (n, lo, hi) => `{
      float base = u_cPtBase + (${n} - u_cLeafBase) * 8.0;
      vec3 e = (${hi} - ${lo}) / 255.0;
      for (int j = 0; j < 8; j++) {
        vec4 t = ak_ct(base + float(j));
        float dd = length(p - (${lo} + floor(t.rgb * 255.0 + 0.5) * e));
        if (dd < best) { best = dd; col = t.a; }
      }
    }`;
  return `
vec4 ak_ct(float i){
  float y = floor((i + 0.5) / u_cTex.x);
  float x = i - y * u_cTex.x;
  return texture2D(u_fTex, (vec2(x, y) + 0.5) / u_cTex);
}
float ak_u16(vec2 v){ return (floor(v.x * 255.0 + 0.5) * 256.0 + floor(v.y * 255.0 + 0.5)) / 65535.0; }
void ak_cbox(float n, out vec3 lo, out vec3 hi){
  vec4 a = ak_ct(3.0 * n), b = ak_ct(3.0 * n + 1.0), c = ak_ct(3.0 * n + 2.0);
  lo = u_cRootLo + vec3(ak_u16(a.rg), ak_u16(a.ba), ak_u16(b.rg)) * u_cRootExt;
  hi = u_cRootLo + vec3(ak_u16(b.ba), ak_u16(c.rg), ak_u16(c.ba)) * u_cRootExt;
}
float ak_cbd(vec3 p, vec3 lo, vec3 hi){ return length(max(max(lo - p, p - hi), 0.0)); }

float mapLocal(vec3 p, out float trap){
#ifdef HAS_MAT
  g_texDone = false;
#endif
  g_boxCol = 0.0;
  g_sphCol = 0.0;
  g_colOn = 1.0;
  if (u_cReady < 0.5) { trap = 0.0; return 1e3; }
  // ── 1. beam
${S.map(b => `  float n${b} = 1.0; vec3 lo${b} = u_cRootLo; vec3 hi${b} = u_cRootLo + u_cRootExt; bool on${b} = ${b === 0 ? 'true' : 'false'};`).join('\n')}
  float rest = 1e10;
  float early = -1.0;
  for (int L = 0; L < 24; L++) {
    if (float(L) >= u_cDepth) break;
${S.map(j => `    float c${j}s = 1e20; float c${j}n = 0.0; vec3 c${j}lo = vec3(0.0); vec3 c${j}hi = vec3(0.0);`).join('\n')}
${S.map(b => `    if (on${b}) {
      for (int ch = 0; ch < 2; ch++) {
        float cn = 2.0 * n${b} + float(ch);
        vec3 clo, chi;
        ak_cbox(cn, clo, chi);
        float bd = ak_cbd(p, clo, chi);
        ${ins}
      }
    }`).join('\n')}
${S.map(j => `    n${j} = c${j}n; lo${j} = c${j}lo; hi${j} = c${j}hi; on${j} = c${j}s < 1e19;`).join('\n')}
    if (c0s > u_cStop * length(c0hi - c0lo)) { early = c0s; break; }
  }
  float best = 1e10, col = 0.5;
  if (early < 0.0) {
${S.map(b => `    if (on${b}) ${leafTest(`n${b}`, `lo${b}`, `hi${b}`)}`).join('\n')}
  } else rest = min(rest, early);
  // ── 2. exact search when a skipped box is the nearest thing and the ray is close to it
  // close = within the radius, or within a few pixels (rays stop that far out: Smoothing)
  vec3 camL = u_akObjInv * (u_camPos - u_akObjPos) / u_akObjScale;
  float pix = max(length(p - camL), 1e-4) / (u_lens * min(u_resolution.x, u_resolution.y) * u_detail);
  if (rest < best && rest - u_cR < u_cExact + pix * (2.0 + 2.0 * u_akNormPix)) {
    float cur = 1.0, prev = 0.0;
    bool done = false;
    for (int it = 0; it < 768; it++) {
      if (cur >= u_cLeafBase) {
        vec3 lo, hi; ak_cbox(cur, lo, hi);
        ${leafTest('cur', 'lo', 'hi')}
        prev = cur; cur = floor(cur * 0.5);
        continue;
      }
      vec3 alo, ahi, blo, bhi;
      ak_cbox(2.0 * cur, alo, ahi); ak_cbox(2.0 * cur + 1.0, blo, bhi);
      float da = ak_cbd(p, alo, ahi), db = ak_cbd(p, blo, bhi);
      float nearN = da <= db ? 2.0 * cur : 2.0 * cur + 1.0;
      float farN = da <= db ? 2.0 * cur + 1.0 : 2.0 * cur;
      float dn = min(da, db), df = max(da, db);
      float next = -1.0;
      if (prev == floor(cur * 0.5)) { if (dn < best) next = nearN; }      // came down into cur
      else if (prev == nearN) { if (df < best) next = farN; }             // back from the near child
      if (next > 0.0) { prev = cur; cur = next; continue; }
      if (cur <= 1.0) { done = true; break; }
      prev = cur; cur = floor(cur * 0.5);
    }
    rest = 1e10;
    if (!done) {
      // out of steps: everything not yet searched lies in boxes pending along the path
      if (prev == floor(cur * 0.5) || cur >= u_cLeafBase) { vec3 lo, hi; ak_cbox(cur, lo, hi); rest = ak_cbd(p, lo, hi); }
      float c = cur;
      for (int k = 0; k < 24; k++) {
        if (c <= 1.0) break;
        float par = floor(c * 0.5), sib = c == 2.0 * par ? c + 1.0 : c - 1.0;
        vec3 clo, chi, slo, shi;
        ak_cbox(c, clo, chi); ak_cbox(sib, slo, shi);
        float dc = ak_cbd(p, clo, chi), ds = ak_cbd(p, slo, shi);
        bool cNear = dc < ds || (dc == ds && c == 2.0 * par);
        if (cNear) rest = min(rest, ds);   // the far sibling is still to come
        c = par;
      }
    }
  }
  float d = min(best, rest) - u_cR;
  g_boxCol = col * 8.0;
#ifdef HAS_MAT
  g_orbit = dot(p, p);
  if (g_texProbe && !g_texDone) { g_texZ = p; g_texDone = true; }
#endif
  if (u_colorSource == 1) trap = dot(p, p);
  else if (u_colorSource == 2) trap = best / max(u_cR, 1e-6) * 0.05;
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
      if(j === K - 1) code = `if(${bnd} < c${j}s){\n          if(c${j}s < 1e19 && c${j}s > 0.0) rest = min(rest, c${j}s);\n`;
      if(j > 0) code += `          if(${bnd} < c${j - 1}s){ ${shift(j)}\n`;
      else code += `          ${put(0)}\n`;
    }
    for(let j = 1; j < K; j++) code += `          } else { ${put(j)} }\n`;
    code += `        } else if(${bnd} > 0.0) rest = min(rest, ${bnd});`;
    lines.push(code);
    return lines.join('\n');
  };

  const pick = (j, what) => K === 1 ? `${what}0` :
    S.map(b => b === K - 1 ? `${what}${b}` : `c${j}b == ${b} ? ${what}${b} : `).join('');

  L.push(`
float mapLocal(vec3 p, out float trap) {
#ifdef HAS_MAT
  g_texDone = false;
#endif
  g_boxCol = 0.0;
  g_sphCol = 0.0;
  g_colOn = 1.0;
${S.map(b => `  vec3 q${b} = p; float s${b} = 1.0; float a${b} = 0.0; float l${b} = 0.5; float t${b} = 1e10; bool on${b} = ${b === 0 ? 'true' : 'false'};`).join('\n')}
  float rest = 1e10;        // smallest bound of a branch the beam closed or dropped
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
      if (hp > u_early) { rest = min(rest, hp / s${b}); on${b} = false; }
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
      } else if (c${j}s > 0.0) rest = min(rest, c${j}s);
    }`).join('\n')}
${S.map(j => `    q${j} = nq${j}; s${j} = ns${j}; a${j} = na${j}; l${j} = nl${j}; t${j} = nt${j}; on${j} = non${j};`).join('\n')}
    kp *= keep;
  }
  // leaves: the primitive at the deepest level reached
${S.map(b => `  if (on${b}) { float v = ak_prim(q${b}) / s${b}; if (v < best) { best = v; fcol = a${b} + kp * l${b}; orb = t${b}; sBest = s${b}; qBest = q${b}; } }`).join('\n')}
  // A dropped branch's bound is a true lower bound, but a ray that reaches its box face with
  // nothing there must not stop on it: the floor keeps it creeping through.
  float d = min(best, max(rest, u_restFloor));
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
  if(r.vol) return { n: 1, vars: [0], post: [-1], beam, prim: 0, vol: true };
  return { n, vars, post, beam, prim: Math.max(0, Math.min(3, r.prim | 0)), vol: false };
}
export const specKey = s => s.vol ? `akcloud|b${s.beam}` : `ak${s.n}|${s.vars.join('.')}|${s.post.join('.')}|b${s.beam}|p${s.prim}`;
export const DEFAULT_SPEC = { n: 4, vars: [0, 0, 0, 0], post: [-1, -1, -1, -1], beam: 2, prim: 0 };

const cache = new Map();
export function source(s){
  const key = specKey(s);
  if(!cache.has(key)) cache.set(key, s.vol ? buildCloudSource(s.beam) : build(s));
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
  //   NORMAL_MIN        (point cloud) normals over at least half a sphere: the union of
  //                     spheres has creases between neighbouring points
  if(s.vol) return `#define FLAME_N 1\n#define AK_VOLUME\n#define STRANDED_AS_MISS\n#define VOL_BY_LENGTH\n#define VOL_LEN_K 0.15\n#define SHADOW_HARD\n#define NORMAL_PIX u_akNormPix\n#define HIT_PIX (0.5 * u_akNormPix)\n#define NORMAL_MIN u_cNormMin\n`;
  return `#define FLAME_N ${s.n}\n#define STRANDED_AS_MISS\n#define VOL_BY_LENGTH\n#define VOL_LEN_K 0.15\n#define SHADOW_HARD\n#define NORMAL_PIX u_akNormPix\n#define HIT_PIX (0.5 * u_akNormPix)\n` + (vp ? '#define HAS_VP\n' : '') + (pvp ? '#define HAS_PVP\n' : '');
}
