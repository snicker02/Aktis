// Aktis on Organon: the solid IFS (Flame IFS) formula. README.md has the story;
// Organon's README ("The formula contract") lists every key used here.

import { installFormula } from '../core/engine/formula.js';
import { defaults } from './params.js'; // defineParams() — must run before anything reads PARAMS
import { UNIFORMS, source, defines, spec, specKey, DEFAULT_SPEC } from './glsl.js';
import { uniforms, localDE, frameFor } from './de.js';
import { PRESET_FLAMES } from './presets-data.js';
import { encodeFlame } from './flamecodec.js';
import { makeXform } from './flame.js';
import { setupEditor } from './editor.js';
import { setupVolume } from './volume.js';
import { setupBake } from './bake.js';
import { r } from '../core/engine/presets.js';

export const VERSION = '2.3.0';

const EMPTY = { flame2: '', flame3: '', flame4: '' };
const scene = o => ({ ...defaults(), ...EMPTY, ...o });

const PRESETS = {};
for(const p of PRESET_FLAMES){
  PRESETS[p.key] = {
    label: p.label,
    v: scene({ flame: p.flame, depthMode: 0, iterations: p.iterations, beam: p.beam, ...frameFor(p.flame), ...p.view }),
  };
}

// Rebirth: a random contractive flame of 3–5 transforms, mostly affine, sometimes with
// a gentle variation. Organon scores candidates for how much of the view they fill.
function randomFlame(){
  const n = 3 + ((Math.random() * 3) | 0);
  const maps = [];
  for(let i = 0; i < n; i++){
    const s = r(0.35, 0.6);
    const x = makeXform([s, 0, 0, 0, s, 0, 0, 0, s], [r(-1, 1), r(-1, 1), r(-1, 1)], 1);
    x.rot = [r(-60, 60), r(-60, 60), r(-60, 60)].map(a => Math.random() < 0.4 ? 0 : a);
    x.color = i / Math.max(1, n - 1); x.c0 = x.color;
    if(Math.random() < 0.25){ x.vari = [2, 31, 32, 33][(Math.random() * 4) | 0]; x.vamt = 1; }
    maps.push(x);
  }
  return encodeFlame({ name: 'Rebirth', maps, final: null });
}

const formula = {
  id: 'aktis',
  name: 'Aktis',
  version: VERSION,
  glsl: { uniforms: UNIFORMS, source, defines },
  uniforms,
  spec,
  specKey,
  defaultSpec: spec(DEFAULT_SPEC),
  localDE,
  presets: PRESETS,
  presetGroups: [['Solid IFS', () => true]],
  presetReset: /^flame[234]$/,
  firstPreset: 'sierpinskiTetrahedron',
  rebirth: {
    candidate: () => {
      const f = randomFlame();
      return { flame: f, ...EMPTY, depthMode: 0, iterations: 7, beam: 1, ...frameFor(f), rotX: r(-Math.PI, Math.PI), rotY: r(-0.5, 0.7) };
    },
    target: { hit: 0.5, lo: 0.2, hi: 0.9 },
  },
  setupUI: ctx => { setupVolume(ctx); setupBake(ctx); setupEditor(ctx); },
  shaderFallback: {
    message: 'Shader build failed — falling back to search width 1 and the hull primitive',
    values: () => ({ beam: 0, prim: 0 }),
  },
};

export default installFormula(formula);
