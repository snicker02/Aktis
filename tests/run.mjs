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
  // exact distance transform vs brute force
  const nx = 9, ny = 7, nz = 8, n = nx * ny * nz, f = new Float32Array(n), at = new Float32Array(n), sites = [];
  let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for(let i = 0; i < n; i++){ const s = rnd() < 0.05 || i === 17; f[i] = s ? 0 : 1e10; at[i] = s ? i : -1; if(s) sites.push(i); }
  VC.edt3d(f, at, nx, ny, nz);
  let bad = 0, badAttr = 0;
  const xyz = i => [i % nx, ((i / nx) | 0) % ny, (i / nx / ny) | 0];
  for(let i = 0; i < n; i++){
    const [x, y, z] = xyz(i); let b = Infinity;
    for(const s of sites){ const [a, c, e] = xyz(s); b = Math.min(b, (x - a) ** 2 + (y - c) ** 2 + (z - e) ** 2); }
    if(Math.abs(b - f[i]) > 1e-6) bad++;
    const [a, c, e] = xyz(at[i]); if(Math.abs((x - a) ** 2 + (y - c) ** 2 + (z - e) ** 2 - b) > 1e-6) badAttr++;
  }
  ok(bad === 0, 'EDT exact (' + bad + ' mismatches)');
  ok(badAttr === 0, 'EDT carries the nearest site (' + badAttr + ' mismatches)');
  // stretch detection: presets shrink everywhere; a log-variation map stretches
  ok(PRESET_FLAMES.every(p => !VC.stretchesSpace(p.flame)), 'presets: every map shrinks (Auto keeps the exact solid)');
  const logFlame = C.decodeFlame(PRESET_FLAMES[0].flame); logFlame.maps[0].vari = FLAME_VARIATIONS.findIndex(v => v.name === 'log'); logFlame.maps[0].vamt = 0.5; logFlame.maps[0].scale = 1.5;
  const logText = C.encodeFlame(logFlame);
  ok(VC.stretchesSpace(logText), 'a log map stretches space (Auto uses the point cloud)');
  // build: layout, atlas size, field sanity
  const vol = VC.buildVolume(PRESET_FLAMES[0].flame, { res: 128, points: 1e6 });
  const m = vol.meta;
  ok(m.dims.every(d => d >= 8 && d <= 128) && vol.w === m.tilesX * m.dims[0] && vol.h === Math.ceil(m.dims[2] / m.tilesX) * m.dims[1], 'atlas layout');
  ok(vol.data.length === vol.w * vol.h * 4 && vol.w <= 4096 && vol.h <= 4096, 'atlas fits 4096²');
  ok(m.solid > 100, 'solid voxels (' + m.solid + ')');
  // the field is (close to) 1-Lipschitz along random segments, so marching is safe
  let worst = 0;
  for(let i = 0; i < 400; i++){
    const p = [0, 1, 2].map(a => m.lo[a] + (rnd() * 1.4 - 0.2) * m.dims[a] * m.cell), dq = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
    const L = Math.hypot(...dq), s = m.cell * 0.37 / L, q = p.map((x, a) => x + dq[a] * s);
    worst = Math.max(worst, Math.abs(VC.sampleVolume(vol, p) - VC.sampleVolume(vol, q)) / (m.cell * 0.37));
    if(i === 0) ok(/outD\) \* 0\.57735/.test(G.source(G.spec({ vol: 1 }))) && VC.VOL_SAFE === 0.57735, 'shader and CPU use the same safety factor');
  }
  ok(worst <= 1.0, 'distance field Lipschitz ≤ 1 (' + worst.toFixed(3) + ')');
  // uniforms switch to the volume shader
  const U = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '' });
  ok(U.__f.vol === 1 && U.u_fTex === 4 && U['u_fMi[0]'].length === 9, 'point-cloud uniforms (one-transform arrays, texture unit 4)');
  const src = fractalFrag(specOf(U));
  ok(/#define AK_VOLUME/.test(src) && /ak_vt\(/.test(src) && /#define NORMAL_MIN/.test(src), 'point-cloud shader');
  const U1 = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '', solid: 1 });
  ok(!U1.__f.vol, 'Solid From: Exact overrides Auto');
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
