// Builds the point-cloud tree off the main thread (formula/volume-core.js).
import { buildCloud } from './volume-core.js';

self.onmessage = e => {
  const { id, text, opts } = e.data;
  const t0 = performance.now();
  let last = 0;
  try {
    const r = buildCloud(text, opts, p => {
      const now = performance.now();
      if(now - last > 150){ last = now; self.postMessage({ id, progress: p }); }
    });
    const ms = performance.now() - t0;
    if(!r){ self.postMessage({ id, result: null, ms }); return; }
    self.postMessage({ id, result: r, ms }, [r.data.buffer, r.pts.buffer, r.cols.buffer, r.boxes.buffer]);
  } catch(err){
    self.postMessage({ id, error: String(err && err.message || err) });
  }
};
