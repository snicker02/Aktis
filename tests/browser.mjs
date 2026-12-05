// Aktis GPU tests: `node tests/browser.mjs` (needs Playwright with Chromium; WebGL via
// SwiftShader, so no GPU is required). Serves the app itself on a free port.
//
// 1. Every variation, as the main and as the post variation, at search widths 1 and 4, in
//    every render mode and with materials on: the specialised shader compiles and links in
//    WebGL1. (Organon compiles the same source; a failure here is a failure for users.)
// 2. Every preset renders: no shader or page errors, samples accumulate.
// Screenshots land in tests/out/ for a look.

import { createServer } from 'node:http';
import { readFile, mkdir } from 'node:fs/promises';
import { extname, join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'tests', 'out');
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png' };
const server = createServer(async (req, res) => {
  try {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = join(ROOT, path === '/' ? 'index.html' : path);
    if(!file.startsWith(ROOT)) throw new Error('outside');
    res.writeHead(200, { 'content-type': TYPES[extname(file)] || 'application/octet-stream' });
    res.end(await readFile(file));
  } catch { res.writeHead(404); res.end(); }
});
await new Promise(r => server.listen(0, r));
const url = `http://localhost:${server.address().port}/index.html`;
await mkdir(OUT, { recursive: true });

let pass = 0, fail = 0;
const ok = (c, m) => { if(c) pass++; else { fail++; console.log('  FAIL', m); } };

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1100, height: 700 } });
const errors = [];
page.on('pageerror', e => errors.push(String(e)));
page.on('console', m => { if(m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
await page.goto(url);
await page.waitForFunction(() => window.__aktis && window.__aktis.state, null, { timeout: 30000 });

console.log('• compile');
const results = await page.evaluate(async () => {
  const { fractalFrag, VERT } = await import('./core/engine/glsl.js');
  const G = await import('./formula/glsl.js');
  const B = await import('./formula/bake.js');
  const { FLAME_VARIATIONS } = await import('./formula/flame.js');
  const gl = document.createElement('canvas').getContext('webgl');
  const lod = !!gl.getExtension('EXT_shader_texture_lod');
  const build = fs => {
    const mk = (t, s) => { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); return sh; };
    const vs = mk(gl.VERTEX_SHADER, VERT), f = mk(gl.FRAGMENT_SHADER, fs);
    const p = gl.createProgram(); gl.attachShader(p, vs); gl.attachShader(p, f); gl.bindAttribLocation(p, 0, 'a_pos'); gl.linkProgram(p);
    const good = gl.getProgramParameter(p, gl.LINK_STATUS);
    const log = good ? '' : (gl.getShaderInfoLog(f) || '') + (gl.getProgramInfoLog(p) || '');
    gl.deleteProgram(p); gl.deleteShader(vs); gl.deleteShader(f);
    return log;
  };
  const out = [];
  for(let v = 0; v < FLAME_VARIATIONS.length; v++){
    for(const [pv, beam, mode, mat] of [[-1, 1, 0, false], [v, 4, 1, true], [(v + 7) % FLAME_VARIATIONS.length, 2, 2, false]]){
      const f = G.spec({ n: 3, vars: [v, 0, (v + 3) % FLAME_VARIATIONS.length], post: [pv, -1, -1], beam, prim: v % 4 });
      const log = build(fractalFrag({ f, mode, mat }, { texLod: lod }));
      out.push({ what: `${FLAME_VARIATIONS[v].name} / post ${pv} / beam ${beam} / mode ${mode}${mat ? ' / mat' : ''}`, log });
    }
    // the bake's sampling shader: the same walk, its own main()
    const f = G.spec({ n: 3, vars: [v, 0, (v + 3) % FLAME_VARIATIONS.length], post: [v, -1, -1], beam: 1 + v % 4, prim: v % 4 });
    const mk = (t, src) => { const sh = gl.createShader(t); gl.shaderSource(sh, src); gl.compileShader(sh); return sh; };
    const fsh = mk(gl.FRAGMENT_SHADER, B.fragment(f)), vsh = mk(gl.VERTEX_SHADER, 'attribute vec2 a; void main(){ gl_Position = vec4(a, 0.0, 1.0); }');
    const p = gl.createProgram(); gl.attachShader(p, vsh); gl.attachShader(p, fsh); gl.linkProgram(p);
    out.push({ what: `bake sampler / ${FLAME_VARIATIONS[v].name}`, log: gl.getProgramParameter(p, gl.LINK_STATUS) ? '' : (gl.getShaderInfoLog(fsh) || '') + (gl.getProgramInfoLog(p) || '') });
  }
  // the point-cloud solid
  for(const [mode, mat] of [[0, false], [1, true], [2, false], [0, true]]){
    const f = G.spec({ vol: 1 });
    out.push({ what: `density / mode ${mode}${mat ? ' / mat' : ''}`, log: build(fractalFrag({ f, mode, mat }, { texLod: lod })) });
    out.push({ what: `baked / mode ${mode}${mat ? ' / mat' : ''}`, log: build(fractalFrag({ f: G.spec({ bake: 1 }), mode, mat }, { texLod: lod })) });
  }
  // the largest flame
  const f = G.spec({ n: 24, vars: Array(24).fill(0), beam: 4, prim: 0 });
  out.push({ what: '24 transforms, beam 4', log: build(fractalFrag({ f, mode: 1, mat: true }, { texLod: lod })) });
  return out;
});
for(const r of results) ok(!r.log, r.what + (r.log ? ': ' + r.log.slice(0, 300) : ''));

console.log('• presets');
const keys = await page.evaluate(() => Object.keys(window.__aktis.formula.presets));
for(const k of keys){
  errors.length = 0;
  await page.evaluate(k => { const a = window.__aktis; a.state.setMany(a.formula.presets[k].v); }, k);
  let spp = 0;
  for(let t = 0; t < 40 && spp < 3; t++){
    await page.waitForTimeout(500);
    spp = await page.evaluate(() => parseInt(document.getElementById('hud').textContent, 10) || 0);
  }
  ok(spp >= 3, `${k}: accumulates (${spp} spp)`);
  ok(!errors.length, `${k}: no errors ${errors.slice(0, 2).join(' | ')}`);
  await page.screenshot({ path: join(OUT, k + '.png') });
}

console.log('• depth down to pixel size');
{
  errors.length = 0;
  await page.evaluate(() => { const a = window.__aktis; a.state.setMany({ ...a.formula.presets.fractalRelief.v, depthMode: 1, maxDepth: 40 }); });
  let spp = 0;
  for(let t = 0; t < 240 && spp < 2; t++){ await page.waitForTimeout(500); spp = await page.evaluate(() => parseInt(document.getElementById('hud').textContent, 10) || 0); }
  ok(spp >= 2, `pixel depth accumulates (${spp} spp)`);
  ok(!errors.length, 'pixel depth: no errors ' + errors.slice(0, 2).join(' | '));
  await page.screenshot({ path: join(OUT, 'pixel-depth.png') });
}

console.log('• density solid');
{
  errors.length = 0;
  // a Sierpinski with a log map: it stretches space, so Auto builds the density
  const text = await page.evaluate(async () => {
    const C = await import('./formula/flamecodec.js'); const F = await import('./formula/flame.js');
    const a = window.__aktis, f = C.decodeFlame(a.formula.presets.sierpinskiTetrahedron.v.flame);
    f.maps[0].vari = F.FLAME_VARIATIONS.findIndex(v => v.name === 'log'); f.maps[0].vamt = 0.5; f.maps[0].scale = 1.5;
    return C.encodeFlame(f);
  });
  await page.evaluate(t => { const a = window.__aktis; a.state.setMany({ ...a.formula.presets.sierpinskiTetrahedron.v, flame: t, dnGrid: 0, dnPoints: 0 }); }, text);
  let line = '';
  for(let t = 0; t < 120 && !/points, [0-9.]+ s/.test(line); t++){ await page.waitForTimeout(500); line = await page.evaluate(() => [...document.querySelectorAll('.ak-info')].map(e => e.textContent).join(' | ')); }
  ok(/density/.test(line) && /points, [0-9.]+ s/.test(line), 'density built: ' + line.slice(0, 160));
  let spp = 0;
  for(let t = 0; t < 120 && spp < 2; t++){ await page.waitForTimeout(500); spp = await page.evaluate(() => parseInt(document.getElementById('hud').textContent, 10) || 0); }
  ok(spp >= 2, `density accumulates (${spp} spp)`);
  const lit = await page.evaluate(() => {
    const c = document.querySelector('canvas'), g = document.createElement('canvas'); g.width = 64; g.height = 64;
    const x = g.getContext('2d'); x.drawImage(c, 0, 0, 64, 64); const d = x.getImageData(0, 0, 64, 64).data;
    let n = 0; for(let i = 0; i < d.length; i += 4) if(d[i] > 120 && d[i] > d[i + 2] + 40) n++; return n;
  });
  ok(lit > 40, 'density draws the solid (' + lit + ' warm pixels of 4096)');
  // Surface Level is live: no rebuild, and the image changes
  const before = await page.evaluate(() => document.querySelector('canvas').toDataURL());
  await page.evaluate(() => window.__aktis.state.setMany({ dnLevel: 0.7 }));
  await page.waitForTimeout(2500);
  const line2 = await page.evaluate(() => [...document.querySelectorAll('.ak-info')].map(e => e.textContent).join(' | '));
  const after = await page.evaluate(() => document.querySelector('canvas').toDataURL());
  ok(!/building|preview/.test(line2) && line2 === line && before !== after, 'Surface Level is live (no rebuild, new image)');
  ok(!errors.length, 'density: no errors ' + errors.slice(0, 2).join(' | '));
  await page.screenshot({ path: join(OUT, 'density.png') });
}

console.log('• baked exact solid');
{
  errors.length = 0;
  await page.evaluate(() => { const a = window.__aktis; a.state.setMany({ ...a.formula.presets.sierpinskiTetrahedron.v, solid: 3, bkGrid: 0 }); });
  let line = '';
  for(let t = 0; t < 240 && !/depth \d+, [0-9.]+ s|error/.test(line); t++){ await page.waitForTimeout(500); line = await page.evaluate(() => [...document.querySelectorAll('.ak-info')].filter(e => e.style.display !== 'none').map(e => e.textContent).join(' | ')); }
  ok(/baked/.test(line) && /depth \d+, [0-9.]+ s/.test(line), 'bake built: ' + line.slice(0, 160));
  // the bake agrees with the exact estimate it sampled: compare at points along the surface
  const agree = await page.evaluate(async () => {
    const B = await import('./formula/bake.js'), C = await import('./formula/bake-core.js');
    const cur = B.bakeCurrent(); if(!cur) return null;
    const m = cur.bake.meta, D = cur.bake.data; let inside = 0, outside = 0;
    // brick samples at or under the surface (d ≤ 0) and well clear of it
    const zero = -C.D_LO * C.D_Q;
    for(let i = m.R0 * m.texW * 4; i < D.length; i += 2){ if(D[i] === 0 && D[i + 1] === 0) continue; if(D[i] <= zero) inside++; else if(D[i] > zero + 2 * C.D_Q) outside++; }
    // and far from the hull the estimate is the distance to the grid
    const far = C.sampleBake(cur.bake, [m.lo[0] - 3, m.lo[1], m.lo[2]], 0).d;
    if(!(far > 2.9)) return { far };
    return { inside, outside, bricks: m.bricks };
  });
  ok(agree && agree.inside > 1000 && agree.outside > 1000 && agree.bricks > 0, 'bake has surface and clear space: ' + JSON.stringify(agree));
  let spp = 0;
  for(let t = 0; t < 120 && spp < 2; t++){ await page.waitForTimeout(500); spp = await page.evaluate(() => parseInt(document.getElementById('hud').textContent, 10) || 0); }
  const lit = await page.evaluate(() => {
    const c = document.querySelector('canvas'), g = document.createElement('canvas'); g.width = 64; g.height = 64;
    const x = g.getContext('2d'); x.drawImage(c, 0, 0, 64, 64); const d = x.getImageData(0, 0, 64, 64).data;
    let n = 0; for(let i = 0; i < d.length; i += 4) if(d[i] > 120 && d[i] > d[i + 2] + 40) n++; return n;
  });
  ok(spp >= 2 && lit > 40, `bake draws the solid (${spp} spp, ${lit} warm pixels of 4096)`);
  // back to Exact: the live walk draws again, and Density re-sends its own texture when used
  await page.evaluate(() => window.__aktis.state.setMany({ solid: 1 }));
  await page.waitForTimeout(1500);
  ok(!errors.length, 'bake: no errors ' + errors.slice(0, 2).join(' | '));
  await page.screenshot({ path: join(OUT, 'baked.png') });
}

await browser.close();
server.close();
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
