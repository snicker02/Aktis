// Density solid, main thread: decides when it is used, asks the worker (volume-worker.js) for a
// new volume when the flame, Density Detail, Density Points or Colour Speed change, and hands
// it to Organon's formula texture (unit 4) — first the early preview, then the full build.
// uniforms() reads the current layout from here; localDE() samples the same volume on the CPU.
// Surface Level is a uniform: it never rebuilds.

import { joinFlame } from './flamecodec.js';
import { stretchesSpace, sampleVolume, VOL_GRIDS, VOL_POINTS } from './volume-core.js';
import { setTextureCtx, upload, ensure } from './texture.js';

let ctx = null;             // Organon setupUI ctx (null in node / before setup)
let worker = null, workerFailed = false;
let cur = null;             // { key, partial, meta, vol } — the volume on the GPU now
let wantKey = null, wantJob = null, busyKey = null, timer = 0, reqId = 0;
const listeners = new Set();

// 0 = Auto, 1 = Exact, 2 = Density, 3 = Exact, baked (bake.js)
export function usesVolume(v){
  const m = v.solid | 0;
  if(m === 2) return true;
  if(m !== 0) return false;
  return stretchesSpace(joinFlame(v));
}

const jobOf = v => ({
  text: joinFlame(v),
  opts: {
    grid: VOL_GRIDS[Math.max(0, Math.min(VOL_GRIDS.length - 1, v.dnGrid ?? 2))],
    points: VOL_POINTS[Math.max(0, Math.min(VOL_POINTS.length - 1, v.dnPoints ?? 1))],
    colSpeed: v.colSpeed ?? 0.5,
  },
});
const keyOf = job => job.text + '|' + JSON.stringify(job.opts);

export const onVolumeStatus = fn => { listeners.add(fn); return () => listeners.delete(fn); };
const status = s => listeners.forEach(fn => { try { fn(s); } catch(e){ console.error(e); } });

// Called from uniforms(): cheap when nothing changed; schedules a rebuild otherwise.
export function volumeFor(v){
  const job = jobOf(v), key = keyOf(job);
  if(ctx && key !== wantKey){
    wantKey = key; wantJob = job;
    clearTimeout(timer);
    timer = setTimeout(kick, 300);       // let a slider drag settle first
  }
  if(cur) ensure('density', cur.vol.tex);
  return { ready: !!cur, current: !!cur && cur.key === key, meta: cur && cur.meta };
}

function ensureWorker(){
  if(worker || workerFailed) return worker;
  try {
    worker = new Worker(new URL('./volume-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = onMessage;
    worker.onerror = e => { console.error(e); status({ state: 'error', message: 'density worker failed' }); busyKey = null; };
  } catch(e){ console.error(e); workerFailed = true; }
  return worker;
}

function kick(){
  if(!wantKey || wantKey === busyKey || (cur && cur.key === wantKey && !cur.partial)) return;
  if(busyKey && worker){                 // a stale build: drop it rather than wait for it
    worker.terminate(); worker = null; busyKey = null;
  }
  const w = ensureWorker();
  if(!w){ status({ state: 'error', message: 'this browser cannot run module workers' }); return; }
  busyKey = wantKey;
  w.postMessage({ id: ++reqId, key: wantKey, text: wantJob.text, opts: wantJob.opts });
  status({ state: 'building', progress: 0 });
}

function install(key, r, ms, partial){
  const tex = { w: r.w, h: r.h, data: r.data };
  const ok = upload('density', tex);
  if(ok === false){
    status({ state: 'error', message: `density texture ${r.w}×${r.h} is too big for this GPU — pick a lower Density Detail` });
    return false;
  }
  cur = { key, partial, meta: r.meta, vol: { meta: r.meta, data: r.data, tex } };
  status({ state: partial ? 'preview' : 'ready', meta: r.meta, ms });
  ctx.redraw();
  return true;
}

function onMessage(e){
  const m = e.data;
  if(m.progress !== undefined){ status({ state: 'building', progress: m.progress }); return; }
  if(m.partial){ if(m.id === reqId && busyKey === wantKey) install(busyKey, m.result, m.ms, true); return; }
  const key = busyKey; busyKey = null;
  if(m.error){ status({ state: 'error', message: m.error }); }
  else if(!m.result){ status({ state: 'empty' }); }
  else install(key, m.result, m.ms, false);
  if(wantKey && wantKey !== key) kick();
}

export function setupVolume(c){
  ctx = c;
  setTextureCtx(typeof c.setFormulaTexture === 'function' ? c : null);
  if(typeof c.setFormulaTexture !== 'function'){
    ctx = null;
    console.warn('Aktis: Organon has no formula texture (needs 1.6.0) — density solid disabled');
  }
}

// CPU distance from the current volume at Surface Level `level` (focus, Auto Shell, Rebirth
// checks); null if none.
export function volumeDE(level = 0.3){
  if(!cur) return null;
  const vol = cur.vol;
  return p => ({ d: sampleVolume(vol, p, level).d, trap: 1 });
}
