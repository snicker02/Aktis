// Point-cloud solid, main thread: decides when the point cloud is used, asks the worker
// (volume-worker.js) for a distance field when the flame or the grid settings change, and
// hands the result to Organon's formula texture (unit 4). uniforms() reads the current
// volume's layout from here; localDE() samples the same field on the CPU.

import { joinFlame } from './flamecodec.js';
import { stretchesSpace, sampleVolume, VOL_RES } from './volume-core.js';

let ctx = null;             // Organon setupUI ctx (null in node / before setup)
let worker = null, workerFailed = false;
let cur = null;             // { key, meta, dist } — the volume on the GPU now
let wantKey = null, wantJob = null, busyKey = null, timer = 0, reqId = 0;
const listeners = new Set();

// 0 = Auto, 1 = Exact, 2 = Point cloud
export function usesVolume(v){
  const m = v.solid | 0;
  if(m === 2) return true;
  if(m === 1) return false;
  return stretchesSpace(joinFlame(v));
}

const jobOf = v => ({
  text: joinFlame(v),
  opts: {
    res: VOL_RES[Math.max(0, Math.min(VOL_RES.length - 1, v.pcRes ?? 2))],
    points: Math.round((v.pcPoints ?? 16) * 1e6),
    minHits: v.pcHits ?? 2,
    radius: v.pcThick ?? 1.25,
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
  return { ready: !!cur, current: !!cur && cur.key === key, meta: cur && cur.meta };
}

function ensureWorker(){
  if(worker || workerFailed) return worker;
  try {
    worker = new Worker(new URL('./volume-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = onMessage;
    worker.onerror = e => { console.error(e); status({ state: 'error', message: 'point cloud worker failed' }); busyKey = null; };
  } catch(e){ console.error(e); workerFailed = true; }
  return worker;
}

function kick(){
  if(!wantKey || wantKey === busyKey || (cur && cur.key === wantKey)) return;
  if(busyKey) return;                    // one at a time; onMessage kicks the next
  const w = ensureWorker();
  if(!w){ status({ state: 'error', message: 'this browser cannot run module workers' }); return; }
  busyKey = wantKey;
  w.postMessage({ id: ++reqId, key: wantKey, text: wantJob.text, opts: wantJob.opts });
  status({ state: 'building', progress: 0 });
}

function onMessage(e){
  const m = e.data;
  if(m.progress !== undefined){ status({ state: 'building', progress: m.progress }); return; }
  const key = busyKey; busyKey = null;
  if(m.error){ status({ state: 'error', message: m.error }); }
  else if(!m.result){ status({ state: 'empty' }); }
  else {
    const r = m.result;
    const ok = ctx.setFormulaTexture({ w: r.w, h: r.h, data: r.data });
    if(ok === false){
      status({ state: 'error', message: `grid atlas ${r.w}×${r.h} is too big for this GPU — pick a smaller Point Cloud Grid` });
    } else {
      cur = { key, meta: r.meta, dist: r.dist };
      status({ state: 'ready', meta: r.meta, ms: m.ms });
      ctx.redraw();
    }
  }
  if(wantKey && wantKey !== key) kick();
}

export function setupVolume(c){
  ctx = c;
  if(typeof c.setFormulaTexture !== 'function'){
    ctx = null;
    console.warn('Aktis: Organon has no formula texture (needs 1.6.0) — point cloud solid disabled');
  }
}

// CPU distance from the current volume (focus, Auto Shell, Rebirth checks); null if none.
export function volumeDE(){
  if(!cur) return null;
  const vol = { meta: cur.meta, dist: cur.dist };
  return p => ({ d: sampleVolume(vol, p), trap: 1 });
}
