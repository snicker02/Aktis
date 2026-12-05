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

section('density solid');
{
  const VC = await import('../formula/volume-core.js');
  let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  // stretch detection: presets shrink everywhere; a log-variation map stretches
  ok(PRESET_FLAMES.every(p => !VC.stretchesSpace(p.flame)), 'presets: every map shrinks (Auto keeps the exact solid)');
  const logFlame = C.decodeFlame(PRESET_FLAMES[0].flame); logFlame.maps[0].vari = FLAME_VARIATIONS.findIndex(v => v.name === 'log'); logFlame.maps[0].vamt = 0.5; logFlame.maps[0].scale = 1.5;
  const logText = C.encodeFlame(logFlame);
  ok(VC.stretchesSpace(logText), 'a log map stretches space (Auto uses the density)');
  ok(VC.VOL_GRID_LABELS.length === VC.VOL_GRIDS.length && VC.VOL_POINT_LABELS.length === VC.VOL_POINTS.length, 'a label per Detail and Points setting');
  ok(VC.TILES_X * VC.TILE_W <= VC.TEX_W, 'brick tiles fit the texture width');
  for(const [name, text] of [['preset', PRESET_FLAMES[0].flame], ['log flame', logText]]){
    let previews = 0;
    const vol = VC.buildVolume(text, { grid: 32, points: 3 }, () => {}, () => previews++);
    const m = vol.meta;
    ok(previews === 1 && m.points === 3e6, name + ': one early preview, then the full build');
    ok(vol.data.length === vol.w * vol.h * 4 && vol.w === VC.TEX_W && m.R0 * VC.TEX_W >= m.nIdx
       && m.R1 === m.R0 + Math.ceil(m.bricks / VC.TILES_X) * VC.TILE_H && vol.h === m.R1 + Math.ceil((m.bricks + m.ring) / VC.LTILES_X) * VC.LTILE_H && m.bricks > 0 && m.ring > 0, name + ': texture layout');
    // brick faces are shared: the field is continuous across every cell face
    let jump = 0;
    for(let k = 0; k < 3000; k++){
      const c = [0, 1, 2].map(a => Math.floor(rnd() * m.grid[a]));
      const ax = Math.floor(rnd() * 3); if(c[ax] === 0) continue;
      const p = [0, 1, 2].map(a => m.lo[a] + (c[a] + (a === ax ? 0 : rnd())) * m.cell);
      const e = m.cell * 1e-7;
      const pa = p.slice(), pb = p.slice(); pa[ax] -= e; pb[ax] += e;
      jump = Math.max(jump, Math.abs(VC.fieldAt(vol, pa) - VC.fieldAt(vol, pb)));
    }
    ok(jump < 1e-4, name + ': field continuous across cells (' + jump.toExponential(1) + ')');
    // the estimate is a true lower bound: nothing inside its ball reaches Surface Level
    for(const level of [0.05, 0.3, 0.7]){
      let bad = 0, near = 0, tested = 0;
      for(let i = 0; i < 4000; i++){
        const p = [0, 1, 2].map(a => m.lo[a] + (rnd() * 1.4 - 0.2) * m.grid[a] * m.cell);
        const d = VC.sampleVolume(vol, p, level).d;
        if(d <= 0) continue;
        tested++; if(d < m.voxel * 2) near++;
        for(let k = 0; k < 25; k++){
          const u = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], n = Math.hypot(...u), r = d * Math.cbrt(rnd()) * 0.999;
          if(VC.fieldAt(vol, p.map((x, a) => x + u[a] / n * r)) >= level){ bad++; break; }
        }
      }
      ok(bad === 0 && near > 20 && tested > 1000, `${name}, level ${level}: estimate never reaches past the surface (${bad} of ${tested}, ${near} near)`);
    }
    // and it gets there: inside points exist and a ray from outside converges
    let inside = 0;
    for(let i = 0; i < 4000; i++){ const p = [0, 1, 2].map(a => m.lo[a] + rnd() * m.grid[a] * m.cell); if(VC.sampleVolume(vol, p, 0.3).d < 0) inside++; }
    ok(inside > 0, name + ': the solid has an inside');
  }
  // uniforms switch to the density shader
  const U = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '' });
  ok(U.__f.vol === 1 && U.u_fTex === 4 && U['u_fMi[0]'].length === 9 && U.u_vReady === 0 && U.u_vLevel === 0.3, 'density uniforms (one-transform arrays, texture unit 4, not ready before the build)');
  const src = fractalFrag(specOf(U));
  ok(/#define AK_VOLUME/.test(src) && /ak_vde\(/.test(src) && /#define NORMAL_MIN u_vNormMin/.test(src), 'density shader');
  const U1 = sceneUniforms({ ...P.defaults(), flame: logText, flame2: '', flame3: '', flame4: '', solid: 1 });
  ok(!U1.__f.vol, 'Solid From: Exact overrides Auto');
}

section('baked exact solid (layout)');
{
  const BC = await import('../formula/bake-core.js');
  // bake a sphere of radius 0.6 the way bake.js does, and read it back
  const g = BC.bakeGrid({ lo: [-0.7, -0.7, -0.7], hi: [0.7, 0.7, 0.7] }, 32);
  const [Gx, Gy, Gz] = g.grid, sd = p => Math.hypot(p[0], p[1], p[2]) - 0.6;
  const dC = new Float32Array(Gx * Gy * Gz);
  for(let i = 0; i < dC.length; i++){ const x = i % Gx, y = Math.floor(i / Gx) % Gy, z = Math.floor(i / (Gx * Gy)); dC[i] = sd([0, 1, 2].map((a, k) => g.lo[a] + ([x, y, z][k] + 0.5) * g.cell)); }
  const bricks = BC.nearCells(g, dC);
  const N = BC.SAMPLES_PER_BRICK, d = new Float32Array(bricks.length * N), col = new Uint8Array(bricks.length * N).fill(77);
  bricks.forEach((c, b) => { const cx = c % Gx, cy = Math.floor(c / Gx) % Gy, cz = Math.floor(c / (Gx * Gy));
    for(let j = 0; j < N; j++){ const sx = j % 9, sy = Math.floor(j / 9) % 9, sz = Math.floor(j / 81); d[b * N + j] = sd([g.lo[0] + (cx + sx / 8) * g.cell, g.lo[1] + (cy + sy / 8) * g.cell, g.lo[2] + (cz + sz / 8) * g.cell]); } });
  const bake = BC.assemble(g, dC, bricks, d, col);
  ok(bricks.length > 100 && bricks.length < dC.length / 2, `bricks only near the surface (${bricks.length} of ${dC.length})`);
  let worst = 0, under = 0, colOk = true;
  for(let k = 0; k < 4000; k++){
    const p = [Math.random() * 1.6 - 0.8, Math.random() * 1.6 - 0.8, Math.random() * 1.6 - 0.8];
    const r = BC.sampleBake(bake, p, 0), t = sd(p);
    if(Math.abs(t) < 3 * g.voxel){ worst = Math.max(worst, Math.abs(r.d - t)); if(Math.abs(r.col - 77 / 255) > 0.01) colOk = false; }
    if(t > (BC.D_LO + 1) * g.voxel && r.d > t + 0.1 * g.voxel){ under++; if(under < 4) console.log('    over', ((r.d - t) / g.voxel).toFixed(3), 'vox at', (t / g.voxel).toFixed(2)); }
  }
  ok(worst < 0.15 * g.voxel, `near the surface the bake reads the distance back (worst ${(worst / g.voxel).toFixed(3)} voxel)`);
  ok(under === 0, `never more than a tenth of a voxel above the true distance, short of the inside clamp (${under} of 4000)`);
  ok(colOk, 'colour read back');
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
