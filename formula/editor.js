// The Transforms panel: one card per transform of the flame, plus add / import.
//
// The flame lives in the `flame` text parameter(s). A card edits a decoded copy and
// writes it back (throttled to one write per frame), so undo / redo, presets,
// discovery links and project files all carry the transforms like any other value.

import { FLAME_VARIATIONS, makeXform, parseFlame, defaultVP } from './flame.js';
import { encodeFlame, decodeFlame, joinFlame, splitFlame, FLAME_KEYS } from './flamecodec.js';
import { flameOf, frameFor } from './de.js';
import { usesVolume, onVolumeStatus } from './volume.js';
import { usesBake, onBakeStatus } from './bake.js';

const SRC = 'xform-editor';
const VAR_NAMES = FLAME_VARIATIONS.map(v => v.name);

export function setupEditor(ctx){
  const { state, panel, toast, pushHistory } = ctx;
  const host = panel.group('xforms');
  if(!host) return;
  const el = (tag, cls, html) => { const e = document.createElement(tag); if(cls) e.className = cls; if(html !== undefined) e.innerHTML = html; return e; };

  let flame = null;            // decoded working copy
  let pending = false;
  let gesture = false;         // a history snapshot was pushed for the current drag

  const load = () => {
    try { flame = decodeFlame(joinFlame(state.values)); }
    catch(e){ flame = { name: 'flame', maps: [], final: null }; }
  };
  const commit = () => {
    if(pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      try { state.setMany(splitFlame(encodeFlame(flame)), SRC); }
      catch(e){ toast(e.message, 4000); }
      info();
    });
  };
  const begin = () => { if(!gesture){ pushHistory(); gesture = true; } };
  window.addEventListener('pointerup', () => { gesture = false; });

  // ── toolbar ──
  const bar = el('div', 'ak-bar');
  const add = el('button', 'action-btn', '+ Transform');
  const imp = el('button', 'action-btn', 'Import .flame…');
  const file = el('input'); file.type = 'file'; file.accept = '.flame,.xml'; file.hidden = true;
  bar.append(add, imp, file);
  const infoLine = el('div', 'ak-info');
  const list = el('div', 'ak-list');
  host.append(bar, infoLine, list);

  add.addEventListener('click', () => {
    if(flame.maps.length >= 24){ toast('24 transforms is the most a flame can have here'); return; }
    pushHistory();
    const x = makeXform([0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5], [(Math.random() - 0.5), (Math.random() - 0.5), (Math.random() - 0.5)], 1);
    x.color = Math.random(); x.c0 = x.color;
    flame.maps.push(x);
    commit(); rebuild();
  });
  imp.addEventListener('click', () => file.click());
  file.addEventListener('change', async () => {
    const f = file.files[0]; file.value = '';
    if(!f) return;
    try {
      const parsed = parseFlame(await f.text());
      parsed.maps.forEach(x => { x.chaos = null; });
      pushHistory();
      flame = { name: parsed.name, maps: parsed.maps, final: null };
      const enc = encodeFlame(flame);
      state.setMany({ ...splitFlame(enc), ...frameFor(enc) }, SRC);
      rebuild();
      const warn = parsed.warnings.filter(w => !/2D flame/.test(w));
      toast(`Imported "${parsed.name}" — ${parsed.maps.length} transforms` + (warn.length ? ` (${warn.length} warning${warn.length > 1 ? 's' : ''}: ${warn[0]})` : ''), 6000);
    } catch(e){ toast('Import failed: ' + e.message, 5000); }
  });

  // Density build status (formula/volume.js), shown under the info line.
  const volLine = el('div', 'ak-info');
  infoLine.after(volLine);
  let volState = null;
  const showVol = () => {
    if(!usesVolume(state.values)){ volLine.style.display = 'none'; return; }
    volLine.style.display = '';
    const why = (state.values.solid | 0) === 2 ? 'Solid From: Density' : 'a transform stretches space, so Auto uses the density';
    const s = volState;
    const vox = s && s.meta ? `${s.meta.grid.map(g => g * 8).join('×')} voxels, ${(s.meta.points / 1e6).toFixed(0)}M points` : '';
    volLine.innerHTML = `<span class="ak-warn" title="The exact solid walks the transforms backwards and needs every one to shrink. Where a transform stretches space its boxes never get small and show as steps, so the solid is built from the chaos game instead: millions of points counted into a fine 3D grid, and the surface is where that density passes Surface Level.">density</span> · ${why}` +
      (!s ? '' : s.state === 'building' ? ` · building… ${Math.round((s.progress || 0) * 100)}%`
        : s.state === 'preview' ? ` · preview (${vox}), refining…`
        : s.state === 'ready' ? ` · ${vox}${s.ms ? `, ${(s.ms / 1000).toFixed(1)} s` : ''}`
        : s.state === 'empty' ? ' · the flame has no points' : ` · ${s.message}`);
  };
  onVolumeStatus(s => { volState = s; showVol(); });

  // Bake status (formula/bake.js)
  const bakeLine = el('div', 'ak-info');
  volLine.after(bakeLine);
  let bakeState = null;
  const showBake = () => {
    if(!usesBake(state.values)){ bakeLine.style.display = 'none'; return; }
    bakeLine.style.display = '';
    const s = bakeState;
    const vox = s && s.meta ? `${s.meta.grid.map(g => g * 8).join('×')} voxels, depth ${s.meta.iters}` : '';
    bakeLine.innerHTML = `<span class="ak-warn" title="The exact solid sampled once on the GPU into a fine 3D grid, then drawn from the grid: as fast as the simplest formula to explore, with detail down to one voxel. Switch Solid From to Exact for full detail in final renders.">baked</span>` +
      (!s ? ' · waiting…' : s.state === 'building' ? ` · baking… ${Math.round((s.progress || 0) * 100)}%`
        : s.state === 'ready' ? ` · ${vox}${s.ms ? `, ${(s.ms / 1000).toFixed(1)} s` : ''}`
        : s.state === 'empty' ? ' · no transforms' : ` · ${s.message}`);
  };
  onBakeStatus(s => { bakeState = s; showBake(); });

  function info(){
    showVol(); showBake();
    const { maps } = flameOf(state.values);
    if(!maps.length){ infoLine.textContent = 'No transforms switched on.'; return; }
    if(usesVolume(state.values)){
      infoLine.textContent = `${maps.length} active · hull ${maps.hull.hi.map((h, a) => (h - maps.hull.lo[a]).toFixed(2)).join(' × ')}`;
      return;
    }
    const amb = maps.ambiguity || 0;
    const ov = maps.boxOverlap || { overlapping: 0, pairs: 0 };
    infoLine.innerHTML = `${maps.length} active · hull ${maps.hull.hi.map((h, a) => (h - maps.hull.lo[a]).toFixed(2)).join(' × ')}` +
      (amb > 0.001 ? ` · <span class="ak-warn" title="Share of the solid where two or more transforms' images overlap. There a point has several preimages; Search Width decides how many are followed.">image overlap ${(amb * 100).toFixed(1)}%</span>`
                   : ov.overlapping ? ' · boxes overlap, images do not' : ' · images disjoint (exact)');
    // Leaves that end big show as stacked boxes (steps). A fixed depth stops the slowest-
    // shrinking branch at r^iterations of the hull; pixel depth stops it at r^maxDepth at the
    // latest, or at Leaf Size pixels.
    const vals = state.values, fixed = (vals.depthMode ?? 1) === 0;
    const r = Math.max(...maps.map(m => Math.abs(m.vamt ?? 1) / Math.max(m.expand || 1, 1e-6)));
    const leaf = Math.pow(Math.min(r, 0.999), (fixed ? vals.iterations : vals.maxDepth) | 0);
    const warn = (msg, tip) => { infoLine.innerHTML += ` · <span class="ak-warn" title="${tip}">${msg}</span>`; };
    if(leaf > 0.02){
      if(fixed) warn(`big leaf boxes (${(leaf * 100).toFixed(0)}% of hull): try Depth → Down to pixel size`,
                     "At this depth the largest leaf boxes are this big a share of the hull, so they show as steps. Depth → 'Down to pixel size' follows each branch until its leaf is under a pixel.");
      else warn(`Max Depth ${vals.maxDepth | 0} stops leaves at ${(leaf * 100).toFixed(0)}% of hull: raise Max Depth`,
                'Branches stop at Max Depth even when their leaves are still big, and big leaves show as steps.');
    }
    const px = (vals.leafPx ?? 1) / Math.max(vals.detail ?? 1, 1e-3);
    if(!fixed && px > 3) warn(`Leaf Size ${px.toFixed(1)} px shows as steps`, 'Leaves this many pixels across are visible as boxes. 1–2 pixels hides them (Leaf Size ÷ Detail).');
  }

  // ── controls ──
  function slider(parent, label, get, set, min, max, step){
    const row = el('div', 'slider-row');
    const lv = el('div', 'label-val');
    const num = el('input', 'val-input'); num.type = 'number'; num.step = step;
    lv.append(el('span', '', label), num);
    const s = el('input'); s.type = 'range'; s.min = min; s.max = max; s.step = step;
    const show = () => { const v = get(); s.value = v; num.value = +(+v).toFixed(4); };
    s.addEventListener('pointerdown', begin);
    s.addEventListener('input', () => { begin(); set(parseFloat(s.value)); num.value = +(+s.value).toFixed(4); commit(); });
    num.addEventListener('change', () => { const v = parseFloat(num.value); if(Number.isFinite(v)){ pushHistory(); set(v); show(); commit(); } });
    row.append(lv, s);
    parent.append(row);
    show();
    return show;
  }
  function select(parent, label, options, get, set, onChange){
    const row = el('div', 'select-row');
    const lv = el('div', 'label-val'); lv.append(el('span', '', label));
    const sel = el('select');
    options.forEach(([v, name]) => { const o = el('option', '', name); o.value = v; sel.append(o); });
    sel.value = get();
    sel.addEventListener('change', () => { pushHistory(); set(+sel.value); commit(); onChange?.(); });
    row.append(lv, sel);
    parent.append(row);
  }

  function card(x, i){
    const c = el('div', 'ak-card' + (x.on === false ? ' off' : ''));
    const head = el('div', 'ak-head');
    const sw = el('span', 'ak-swatch');
    const title = el('span', 'ak-title', `Transform ${i + 1}`);
    const sub = el('span', 'ak-sub', VAR_NAMES[x.vari] + (x.pvari >= 0 ? ' → ' + VAR_NAMES[x.pvari] : ''));
    const on = el('input'); on.type = 'checkbox'; on.checked = x.on !== false; on.title = 'On / off';
    const dup = el('button', 'ak-icon', '⧉'); dup.title = 'Duplicate';
    const del = el('button', 'ak-icon', '✕'); del.title = 'Delete';
    head.append(on, sw, title, sub, dup, del);
    const body = el('div', 'ak-body');
    c.append(head, body);
    const paintSwatch = () => { sw.style.background = `hsl(${Math.round((x.color ?? 0.5) * 300)}, 55%, 55%)`; };
    paintSwatch();
    title.addEventListener('click', () => c.classList.toggle('open'));
    sub.addEventListener('click', () => c.classList.toggle('open'));
    on.addEventListener('change', () => { pushHistory(); x.on = on.checked; c.classList.toggle('off', !x.on); commit(); });
    del.addEventListener('click', () => { pushHistory(); flame.maps.splice(i, 1); commit(); rebuild(); });
    dup.addEventListener('click', () => {
      if(flame.maps.length >= 24){ toast('24 transforms is the most a flame can have here'); return; }
      pushHistory();
      flame.maps.splice(i + 1, 0, JSON.parse(JSON.stringify(x)));
      commit(); rebuild();
    });

    const fill = () => {
      body.innerHTML = '';
      select(body, 'Variation', VAR_NAMES.map((n, k) => [k, n]), () => x.vari, v => { x.vari = v; sub.textContent = VAR_NAMES[x.vari] + (x.pvari >= 0 ? ' → ' + VAR_NAMES[x.pvari] : ''); }, fill);
      slider(body, 'Amount', () => x.vamt, v => { x.vamt = v; }, -2, 2, 0.001);
      for(const [slot, name, mn, mx, st] of FLAME_VARIATIONS[x.vari].params)
        slider(body, '· ' + name, () => x.vp[slot], v => { x.vp[slot] = v; }, mn, mx, st);
      select(body, 'Post variation', [[-1, 'none'], ...VAR_NAMES.map((n, k) => [k, n])], () => x.pvari ?? -1,
             v => { x.pvari = v; if(!x.pvp) x.pvp = defaultVP(); sub.textContent = VAR_NAMES[x.vari] + (x.pvari >= 0 ? ' → ' + VAR_NAMES[x.pvari] : ''); }, fill);
      if(x.pvari >= 0){
        slider(body, 'Post amount', () => x.pamt, v => { x.pamt = v; }, -2, 2, 0.001);
        for(const [slot, name, mn, mx, st] of FLAME_VARIATIONS[x.pvari].params)
          slider(body, '· ' + name, () => x.pvp[slot], v => { x.pvp[slot] = v; }, mn, mx, st);
      }
      slider(body, 'Scale', () => x.scale, v => { x.scale = v; }, 0.05, 1.5, 0.001);
      ['X', 'Y', 'Z'].forEach((a, k) => slider(body, 'Rotate ' + a + '°', () => x.rot[k], v => { x.rot[k] = v; }, -180, 180, 0.5));
      ['X', 'Y', 'Z'].forEach((a, k) => slider(body, 'Move ' + a, () => x.tr[k], v => { x.tr[k] = v; }, -2, 2, 0.001));
      slider(body, 'Colour', () => x.color ?? 0.5, v => { x.color = v; paintSwatch(); }, 0, 1, 0.001);
      const rs = el('button', 'action-btn ak-reset', 'Reset transform');
      rs.title = 'Back to what the file (or + Transform) made: affine, amount, colour; variations off';
      rs.addEventListener('click', () => {
        pushHistory();
        Object.assign(x, { scale: 1, rot: [0, 0, 0], tr: [0, 0, 0], vari: 0, vamt: x.vamt0 ?? 1, vp: defaultVP(), pvari: -1, pamt: 1, pvp: defaultVP(), color: x.c0 ?? x.color });
        commit(); fill(); paintSwatch();
        sub.textContent = VAR_NAMES[x.vari];
      });
      body.append(rs);
    };
    fill();
    return c;
  }

  let openSet = new Set([0]);
  function rebuild(){
    const was = [...list.children].map((c, i) => c.classList.contains('open') ? i : -1).filter(i => i >= 0);
    if(list.children.length) openSet = new Set(was);
    list.innerHTML = '';
    flame.maps.forEach((x, i) => { const c = card(x, i); if(openSet.has(i)) c.classList.add('open'); list.append(c); });
    info();
  }

  state.onChange((id, _v, src) => {
    if(src === SRC) return;
    if(id == null || FLAME_KEYS.includes(id)){ load(); rebuild(); }
    else if(['depthMode', 'iterations', 'maxDepth', 'leafPx', 'detail', 'solid'].includes(id)) info();
  });
  load(); rebuild();
}
