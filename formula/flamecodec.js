// The flame as text. Organon keeps a text parameter to 4000 characters, so the
// flame is stored compactly (short keys, defaults left out, 6 significant
// digits) and split across FLAME_KEYS when it needs more room: a 20-transform
// Jerusalem cube is about 3 KB, and four slots leave room for 60 or so.

import { makeXform, defaultVP, VP_SLOTS, MAX_XFORMS } from './flame.js';

export const FLAME_KEYS = ['flame', 'flame2', 'flame3', 'flame4'];
const CHUNK = 3990;

const r6 = x => (Number.isFinite(x) ? +x.toPrecision(6) : 0);
const ID = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const same = (a, b) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) < 1e-12);
const zero3 = a => !a || a.every(v => v === 0);

function vpDiff(vp){
  const d = defaultVP(), o = {};
  let any = false;
  for(let i = 0; i < VP_SLOTS; i++) if(vp && Number.isFinite(vp[i]) && Math.abs(vp[i] - d[i]) > 1e-12){ o[i] = r6(vp[i]); any = true; }
  return any ? o : null;
}
function vpFrom(o){
  const vp = defaultVP();
  if(o) for(const k in o) if(+k >= 0 && +k < VP_SLOTS && Number.isFinite(o[k])) vp[+k] = o[k];
  return vp;
}

// flame object (flame.js shape) → compact JSON string
export function encodeFlame(f){
  const m = (f.maps || []).slice(0, MAX_XFORMS).map(x => {
    const o = {};
    if(!same(x.M, ID)) o.M = x.M.map(r6);
    if(!zero3(x.T)) o.T = x.T.map(r6);
    if(x.scale !== 1) o.s = r6(x.scale);
    if(!zero3(x.rot)) o.r = x.rot.map(r6);
    if(!zero3(x.tr)) o.t = x.tr.map(r6);
    if(x.vari) o.v = x.vari | 0;
    if(x.vamt !== 1) o.a = r6(x.vamt);
    const p = vpDiff(x.vp); if(p) o.p = p;
    o.c = r6(Number.isFinite(x.color) ? x.color : 0.5);
    if(x.pvari !== undefined && x.pvari !== null && (x.pvari | 0) >= 0){
      o.P = x.pvari | 0;
      if(x.pamt !== 1) o.A = r6(x.pamt);
      const q = vpDiff(x.pvp); if(q) o.q = q;
    }
    if(x.on === false) o.o = 0;
    if(Number.isFinite(x.weight) && x.weight !== 1) o.w = r6(x.weight);
    if(Number.isFinite(x.w0) && x.w0 !== 1) o.w0 = r6(x.w0);
    if(Number.isFinite(x.c0) && r6(x.c0) !== o.c) o.c0 = r6(x.c0);
    return o;
  });
  return JSON.stringify({ n: String(f.name || 'flame').slice(0, 80), m });
}

// compact JSON string → flame object (flame.js shape). Throws on garbage.
export function decodeFlame(s){
  const j = JSON.parse(s);
  if(!j || !Array.isArray(j.m)) throw new Error('not an Aktis flame');
  const maps = j.m.slice(0, MAX_XFORMS).map(o => {
    const x = makeXform(Array.isArray(o.M) && o.M.length === 9 ? o.M : ID, Array.isArray(o.T) && o.T.length === 3 ? o.T : [0, 0, 0],
                        Number.isFinite(o.w0) ? o.w0 : 1);
    x.scale = Number.isFinite(o.s) ? o.s : 1;
    x.rot = Array.isArray(o.r) ? o.r.slice(0, 3) : [0, 0, 0];
    x.tr = Array.isArray(o.t) ? o.t.slice(0, 3) : [0, 0, 0];
    x.vari = o.v | 0;
    x.vamt = Number.isFinite(o.a) ? o.a : 1;
    x.vp = vpFrom(o.p);
    x.color = Number.isFinite(o.c) ? o.c : 0.5;
    x.c0 = Number.isFinite(o.c0) ? o.c0 : x.color;
    x.pvari = Number.isFinite(o.P) ? o.P | 0 : -1;
    x.pamt = Number.isFinite(o.A) ? o.A : 1;
    x.pvp = vpFrom(o.q);
    x.on = o.o !== 0;
    x.weight = Number.isFinite(o.w) ? o.w : 1;
    return x;
  });
  return { name: j.n || 'flame', maps, final: null };
}

// The four text slots → one string, and back.
export const joinFlame = v => FLAME_KEYS.map(k => v[k] || '').join('');
export function splitFlame(s){
  const o = {};
  FLAME_KEYS.forEach((k, i) => { o[k] = s.slice(i * CHUNK, (i + 1) * CHUNK); });
  if(s.length > CHUNK * FLAME_KEYS.length) throw new Error('flame too large to store (' + s.length + ' characters)');
  return o;
}
