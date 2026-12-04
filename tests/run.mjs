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
