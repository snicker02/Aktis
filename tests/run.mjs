// Aktis tests: `node tests/run.mjs` (no dependencies; needs core/ — the Organon submodule).
// The GPU side (every variation compiled, every preset rendered) is tests/browser.mjs.

import { readFileSync } from 'node:fs';

let pass = 0, fail = 0;
const ok = (c, m) => { if(c) pass++; else { fail++; console.log('  FAIL', m); } };
const section = s => console.log('•', s);

const formula = (await import('../formula/index.js')).default;
const P = await import('../formula/params.js');
const { F } = await import('../core/engine/formula.js');
const { fractalFrag } = await import('../core/engine/glsl.js');
const { sceneUniforms, specOf } = await import('../core/engine/renderer.js');
const { makeDE } = await import('../core/engine/de.js');
const G = await import('../formula/glsl.js');
const D = await import('../formula/de.js');
const C = await import('../formula/flamecodec.js');
const { FLAME_VARIATIONS, parseFlame, resolveFlame } = await import('../formula/flame.js');
const { PRESET_FLAMES } = await import('../formula/presets-data.js');

section('contract');
ok(F === formula && F.id === 'aktis', 'formula installed');
const gids = new Set(P.GROUPS.map(g => g.id));
ok(gids.has('presets') && gids.has('iter') && gids.has('xforms'), 'presets / iter / xforms groups');
const ids = new Set();
for(const p of P.PARAMS){ ok(!ids.has(p.id), 'duplicate id ' + p.id); ids.add(p.id); ok(P.coerce(p, p.def) === p.def, p.id + ' default survives coerce'); }

section('flame codec');
for(const pf of PRESET_FLAMES){
  const f = C.decodeFlame(pf.flame);
  ok(C.encodeFlame(f) === pf.flame, pf.label + ': encode(decode(x)) === x');
  ok(pf.flame.length < 4000, pf.label + ' fits one slot');
  ok(resolveFlame(f).length === f.maps.length, pf.label + ': every transform resolves');
}
{
  const big = C.decodeFlame(PRESET_FLAMES.find(p => /jerusalem/i.test(p.key)).flame);
  big.maps = big.maps.concat(big.maps.slice(0, 4)).slice(0, 24);
  const s = C.encodeFlame(big), parts = C.splitFlame(s);
  ok(C.joinFlame(parts) === s, 'split / join round trip (' + s.length + ' chars)');
  ok(C.FLAME_KEYS.every(k => (parts[k] || '').length < 4000), 'every slot under the 4000-character text limit');
}
for(const file of ['sierpinski-tetrahedron', 'checker-weave', 'fractal-relief']){
  const f = parseFlame(readFileSync(new URL('../tools/flames/' + file + '.flame', import.meta.url), 'utf8'));
  ok(C.decodeFlame(C.encodeFlame(f)).maps.length === f.maps.length, 'import ' + file);
}

section('shader source');
const leftovers = /uFlame|(^|[^_])rotE3inv\(|(^|[^_a-z])sinh\(|(^|[^_a-z])cosh\(/;
for(let v = 0; v < FLAME_VARIATIONS.length; v++){
  for(const pv of [-1, v]){
    for(const beam of [1, 4]){
      const sp = G.spec({ n: 3, vars: [v, 0, v], post: [pv, -1, -1], beam, prim: 0 });
      const src = G.defines(sp) + G.UNIFORMS + G.source(sp);
      ok(/float mapLocal\(vec3 p, out float trap\)/.test(src), `var ${v} post ${pv} beam ${beam}: mapLocal`);
      ok(!leftovers.test(src.replace(/ak_sinh|ak_cosh/g, '')), `var ${v} post ${pv} beam ${beam}: no Aktis uniform / ES3 built-in left`);
      ok(!/\[\s*c\d[kb]\s*\]|\[\s*k\s*\]/.test(src), `var ${v}: no dynamic array index`);
    }
  }
}
for(let prim = 0; prim < 4; prim++) ok(/ak_prim/.test(G.source(G.spec({ n: 2, vars: [0, 0], beam: 2, prim }))), 'prim ' + prim);
{
  const d = G.defines(G.spec({ n: 2, vars: [0, 0], beam: 1 }));
  ok(['STRANDED_AS_MISS', 'VOL_BY_LENGTH', 'VOL_LEN_K', 'SHADOW_HARD', 'NORMAL_PIX', 'HIT_PIX'].every(k => d.includes('#define ' + k)), 'loose-bound opt-ins defined (Organon 1.3.0)');
  ok(/#if defined\(HIT_PIX\)/.test(fractalFrag({ f: G.spec({ n: 2, vars: [0, 0], beam: 1 }), mode: 0 })), 'engine supports the opt-ins (1.5.0)');
}
ok(G.specKey(G.spec({ n: 2, vars: [0, 1], beam: 2 })) !== G.specKey(G.spec({ n: 2, vars: [1, 0], beam: 2 })), 'spec key tells variation order apart');

section('uniforms');
for(const pf of PRESET_FLAMES){
  const v = { ...P.defaults(), flame: pf.flame, flame2: '', flame3: '', flame4: '', iterations: pf.iterations, beam: pf.beam };
  const U = sceneUniforms(v);
  const n = U.__f.n;
  ok(U['u_fMi[0]'].length === n * 9 && U['u_fTE[0]'].length === n * 4 && U['u_fBLo[0]'].length === n * 3, pf.label + ': array sizes');
  ok(Object.values(U).every(x => typeof x !== 'number' || Number.isFinite(x)), pf.label + ': finite scalars');
  const src = fractalFrag(specOf(U));
  ok(src.includes('#define FLAME_N ' + n), pf.label + ': FLAME_N');
  const fr = D.frameFor(pf.flame);
  ok(['targetX', 'targetY', 'targetZ', 'dist'].every(k => Number.isFinite(fr[k])) && fr.dist > 0, pf.label + ': frameFor');
}

section('depth');
{
  const d = P.defaults();
  ok(d.depthMode === 1, 'default depth is down to pixel size');
  const U1 = sceneUniforms({ ...d, flame: PRESET_FLAMES[0].flame });
  ok(U1.u_lodPix > 0 && U1.u_fIters === d.maxDepth, 'pixel depth: LOD on, Max Depth used');
  const U0 = sceneUniforms({ ...d, flame: PRESET_FLAMES[0].flame, depthMode: 0, iterations: 9 });
  ok(U0.u_lodPix === 0 && U0.u_fIters === 9, 'fixed depth: LOD off, Iterations used');
  ok(U1.u_akNormPix === 2 && sceneUniforms({ ...d, flame: PRESET_FLAMES[0].flame, normPx: 0 }).u_akNormPix === 0, 'Normal Smoothing uniform');
  ok(U1.u_akObjInv.length === 9 && U1.u_akObjScale > 0, 'object transform for the LOD');
  ok(Object.values(formula.presets).every(p => p.v.depthMode === 0), 'presets keep their fixed depth');
  ok(/u_leafSize < pix \* s0/.test(G.source(G.spec({ n: 2, vars: [0, 0], beam: 1 }))), 'leaf freeze in the walk');
}

section('point cloud');
{
  const VC = await import('../formula/volume-core.js');
  let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  // stretch detection: presets shrink everywhere; a log-variation map stretches
  ok(PRESET_FLAMES.every(p => !VC.stretchesSpace(p.flame)), 'presets: every map shrinks (Auto keeps the exact solid)');
  const logFlame = C.decodeFlame(PRESET_FLAMES[0].flame); logFlame.maps[0].vari = FLAME_VARIATIONS.findIndex(v => v.name === 'log'); logFlame.maps[0].vamt = 0.5; logFlame.maps[0].scale = 1.5;
  const logText = C.encodeFlame(logFlame);
  ok(VC.stretchesSpace(logText), 'a log map stretches space (Auto uses the point cloud)');
  // every point count fits a 4096-wide texture no taller than 4096
  ok(VC.CLOUD_DEPTHS.every(D => Math.ceil((3 * 2 ** (D + 1) + 2 ** D * VC.LEAF) / VC.TEX_W) <= 4096), 'every Points setting fits 4096²');
  ok(VC.CLOUD_LABELS.length === VC.CLOUD_DEPTHS.length, 'a label per Points setting');
  for(const [name, text] of [['preset', PRESET_FLAMES[0].flame], ['log flame', logText]]){
    const cl = VC.buildCloud(text, { depth: 15 });
    const m = cl.meta, nLeaf = 2 ** m.depth, B = cl.boxes, Q = cl.pts;
    ok(cl.data.length === cl.w * cl.h * 4 && cl.w === VC.TEX_W && m.ptBase === 3 * 2 * nLeaf && cl.w * cl.h >= m.ptBase + m.points, name + ': texture layout');
    // decoded boxes hold their children and their points (the shader's lower bounds rest on it)
    let badBox = 0, badPt = 0;
    const inside = (c, x, y, z, e) => x >= B[c * 6] - e && y >= B[c * 6 + 1] - e && z >= B[c * 6 + 2] - e && x <= B[c * 6 + 3] + e && y <= B[c * 6 + 4] + e && z <= B[c * 6 + 5] + e;
    for(let c = 2; c < 2 * nLeaf; c++){
      const p = c >> 1;
      if(!inside(p, B[c * 6], B[c * 6 + 1], B[c * 6 + 2], 1e-6) || !inside(p, B[c * 6 + 3], B[c * 6 + 4], B[c * 6 + 5], 1e-6)) badBox++;
    }
    for(let i = 0; i < m.points; i++) if(!inside(nLeaf + ((i / VC.LEAF) | 0), Q[i * 3], Q[i * 3 + 1], Q[i * 3 + 2], 1e-6)) badPt++;
    ok(badBox === 0, name + ': every box holds its children (' + badBox + ' bad)');
    ok(badPt === 0, name + ': every leaf box holds its points (' + badPt + ' bad)');
    // the texture decodes to the same boxes and points
    const t = cl.data, u16 = o => (t[o] * 256 + t[o + 1]) / 65535;
    let dec = 0;
    for(let k = 0; k < 200; k++){
      const c = 1 + Math.floor(rnd() * (2 * nLeaf - 1)), o = c * 12;
      const lo = [0, 1, 2].map(a => m.rootLo[a] + u16(o + 2 * a) * m.rootExt[a]);
      const hi = [0, 1, 2].map(a => m.rootLo[a] + u16(o + 6 + 2 * a) * m.rootExt[a]);
      for(let a = 0; a < 3; a++) dec = Math.max(dec, Math.abs(lo[a] - B[c * 6 + a]), Math.abs(hi[a] - B[c * 6 + 3 + a]));
      const i = Math.floor(rnd() * m.points), l = nLeaf + ((i / VC.LEAF) | 0), po = (m.ptBase + i) * 4;
      for(let a = 0; a < 3; a++) dec = Math.max(dec, Math.abs(B[l * 6 + a] + t[po + a] / 255 * (B[l * 6 + 3 + a] - B[l * 6 + a]) - Q[i * 3 + a]));
    }
    ok(dec < 1e-5 * Math.max(...m.rootExt), name + ': texture decodes to the CPU tree (' + dec.toExponential(1) + ')');
    // CPU search = brute force
    const brute = p => { let b = Infinity; for(let i = 0; i < Q.length; i += 3) b = Math.min(b, Math.hypot(p[0] - Q[i], p[1] - Q[i + 1], p[2] - Q[i + 2])); return b - m.radius; };
    const pts = Array.from({ length: 150 }, (_, k) => {
      if(k % 3 === 0) return [0, 1, 2].map(a => m.rootLo[a] + (rnd() * 1.6 - 0.3) * m.rootExt[a]);
      const i = Math.floor(rnd() * m.points), s = m.radius * (rnd() * 6);   // near the surface
      return [0, 1, 2].map(a => Q[i * 3 + a] + (rnd() - 0.5) * s);
    });
    ok(pts.every(p => Math.abs(VC.sampleCloud(cl, p).d - brute(p)) < 1e-6), name + ': CPU search is exact');
    // the shader's algorithm, mirrored step for step: never above the true distance (safe to
    // march), and exact wherever it does the exact search
    for(const beam of [1, 2, 4]){
      let over = 0, inexact = 0, nEx = 0;
      for(const p of pts){
        const pix = 0.002 * m.radius;
        const r = mirrorCloud(cl, p, beam, m.radius * 3 + pix * 6), tr = brute(p);
        if(r.d > tr + 1e-6) over++;
        if(r.exact){ nEx++; if(Math.abs(r.d - tr) > 1e-6) inexact++; }
      }
      ok(over === 0 && inexact === 0 && nEx > 5, `${name}: shader walk, beam ${beam}: never over the true distance (${over}), exact search exact (${inexact} of ${nEx})`);
    }
  }
  // uniforms switch to the point shader
  const U = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '' });
  ok(U.__f.vol === 1 && U.u_fTex === 4 && U['u_fMi[0]'].length === 9 && U.u_cReady === 0, 'point-cloud uniforms (one-transform arrays, texture unit 4, not ready before the build)');
  const src = fractalFrag(specOf(U));
  ok(/#define AK_VOLUME/.test(src) && /ak_cbox\(/.test(src) && /#define NORMAL_MIN/.test(src) && /it < 768/.test(src), 'point-cloud shader (beam + exact search)');
  const U1 = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '', solid: 1 });
  ok(!U1.__f.vol, 'Solid From: Exact overrides Auto');
}

// The GLSL of glsl.js buildCloudSource, in JS (same order, same tie-breaks, same fallbacks).
function mirrorCloud(cl, p, B, exactAt){
  const m = cl.meta, Bx = cl.boxes, Q = cl.pts, nLeaf = 2 ** m.depth, r = m.radius;
  const box = n => [[Bx[n * 6], Bx[n * 6 + 1], Bx[n * 6 + 2]], [Bx[n * 6 + 3], Bx[n * 6 + 4], Bx[n * 6 + 5]]];
  const bd = (lo, hi) => Math.hypot(...[0, 1, 2].map(a => Math.max(lo[a] - p[a], p[a] - hi[a], 0)));
  let slots = [{ n: 1, ...(([lo, hi]) => ({ lo, hi }))(box(1)) }], rest = 1e10, early = -1, best = 1e10;
  for(let L = 0; L < m.depth; L++){
    const cand = [];
    for(const s of slots) for(let ch = 0; ch < 2; ch++){
      const cn = 2 * s.n + ch, [lo, hi] = box(cn), d = bd(lo, hi);
      cand.push({ n: cn, lo, hi, d });
    }
    // stable insertion like the shader: strictly smaller moves up
    const kept = [];
    for(const c of cand){
      let j = kept.length;
      while(j > 0 && c.d < kept[j - 1].d) j--;
      kept.splice(j, 0, c);
      if(kept.length > B) rest = Math.min(rest, kept.pop().d);
    }
    slots = kept;
    const c0 = kept[0];
    if(c0.d > 1.0 * Math.hypot(c0.hi[0] - c0.lo[0], c0.hi[1] - c0.lo[1], c0.hi[2] - c0.lo[2])){ early = c0.d; break; }
  }
  const leaf = n => { for(let j = 0; j < 8; j++){ const i = ((n - nLeaf) * 8 + j) * 3; best = Math.min(best, Math.hypot(p[0] - Q[i], p[1] - Q[i + 1], p[2] - Q[i + 2])); } };
  if(early < 0) for(const s of slots) leaf(s.n); else rest = Math.min(rest, early);
  let exact = false;
  if(rest < best && rest - r < exactAt){
    exact = true;
    let cur = 1, prev = 0, done = false;
    for(let it = 0; it < 768; it++){
      if(cur >= nLeaf){ leaf(cur); prev = cur; cur = Math.floor(cur / 2); continue; }
      const da = bd(...box(2 * cur)), db = bd(...box(2 * cur + 1));
      const nearN = da <= db ? 2 * cur : 2 * cur + 1, farN = da <= db ? 2 * cur + 1 : 2 * cur;
      const dn = Math.min(da, db), df = Math.max(da, db);
      let next = -1;
      if(prev === Math.floor(cur / 2)){ if(dn < best) next = nearN; }
      else if(prev === nearN){ if(df < best) next = farN; }
      if(next > 0){ prev = cur; cur = next; continue; }
      if(cur <= 1){ done = true; break; }
      prev = cur; cur = Math.floor(cur / 2);
    }
    rest = 1e10;
    if(!done){
      exact = false;
      if(prev === Math.floor(cur / 2) || cur >= nLeaf) rest = bd(...box(cur));
      let c = cur;
      for(let k = 0; k < 24 && c > 1; k++){
        const par = Math.floor(c / 2), sib = c === 2 * par ? c + 1 : c - 1;
        const dc = bd(...box(c)), ds = bd(...box(sib));
        if(dc < ds || (dc === ds && c === 2 * par)) rest = Math.min(rest, ds);
        c = par;
      }
    }
  }
  return { d: Math.min(best, rest) - r, exact };
}

section('CPU estimator');
for(const pf of PRESET_FLAMES.slice(0, 4)){
  const v = { ...P.defaults(), flame: pf.flame, flame2: '', flame3: '', flame4: '' };
  const map = makeDE(v);
  const fr = D.frameFor(pf.flame);
  const c = [fr.targetX, fr.targetY, fr.targetZ];
  const far = map([c[0] + 20, c[1], c[2]]).d;
  const near = map([c[0] + fr.dist * 0.6, c[1], c[2]]).d;
  ok(far > 15 && Number.isFinite(near) && near < far, pf.label + ': distance falls toward the solid');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
