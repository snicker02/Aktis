// Point-cloud solid, main thread: decides when the point cloud is used, asks the worker
// (volume-worker.js) for a new point tree when the flame or the point count change, and
// hands the result to Organon's formula texture (unit 4). uniforms() reads the current
// tree's layout from here; localDE() searches the same tree on the CPU.

import { joinFlame } from './flamecodec.js';
import { stretchesSpace, sampleCloud, CLOUD_DEPTHS } from './volume-core.js';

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
    depth: CLOUD_DEPTHS[Math.max(0, Math.min(CLOUD_DEPTHS.length - 1, v.pcCount ?? 2))],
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
      status({ state: 'error', message: `point texture ${r.w}×${r.h} is too big for this GPU — pick fewer Points` });
    } else {
      cur = { key, meta: r.meta, cl: { meta: r.meta, pts: r.pts, cols: r.cols, boxes: r.boxes } };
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
// size: Point Size (scales the sphere radius the cloud was built with, which is for size 1).
export function volumeDE(size = 1){
  if(!cur) return null;
  const cl = { ...cur.cl, meta: { ...cur.meta, radius: cur.meta.radius * size } };
  return p => ({ d: sampleCloud(cl, p).d, trap: 1 });
}
