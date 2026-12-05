// Aktis formula parameters (the LEFT dock). The right dock (scene & output) is
// Organon's. defineParams() runs once, when this module loads.
//
// A flame has any number of transforms, each with its own variation, so the
// transforms don't fit Organon's fixed parameter list. They live in ONE text
// parameter, `flame` (the flame as JSON), edited by the transform cards that
// formula/editor.js builds. Everything that is the same for every flame (depth,
// search width, primitive, colour speed) is an ordinary parameter, so it
// animates, mutates and travels in discovery links like any Organon control.

import { defineParams, marchParams } from '../core/engine/params.js';
import { DEFAULT_FLAME } from './presets-data.js';
export * from '../core/engine/params.js';

export const PRIMS = ['Flame hull (box)', 'Sphere', 'Box', 'Octahedron'];
export const BEAMS = ['1 — greedy (fastest, may leave fins)', '2', '3', '4 — fewest fins'];
export const MAX_FLAME_ITERS = 64;
export const DEPTHS = ['Fixed iterations', 'Down to pixel size'];
// How the solid is made. Exact: the IFS walked backwards (infinite detail, needs every map to
// shrink). Density: the chaos game counted into a sparse 3D grid, the solid where the density
// passes Surface Level (any flame, maps that stretch space included). Auto picks Density when a
// map stretches part of the attractor (formula/volume-core.js stretchesSpace). Baked: the exact
// solid sampled once on the GPU into a grid and drawn from it — fast to explore, detail down to
// the grid's voxel (formula/bake.js); switch to Exact for final renders.
export const SOLIDS = ['Auto', 'Exact IFS (every map shrinks)', 'Density (any flame)', 'Exact IFS, baked (fast)'];
export { VOL_GRID_LABELS, VOL_POINT_LABELS } from './volume-core.js';
import { VOL_GRID_LABELS, VOL_POINT_LABELS } from './volume-core.js';

export const GROUPS_LEFT = [
  { id: 'presets', side: 'left', title: 'Presets', accent: true, open: true },
  { id: 'xforms',  side: 'left', title: 'Transforms', accent: true, open: true },
  { id: 'est',     side: 'left', title: 'Solid & Search' },
  { id: 'iter',    side: 'left', title: 'Iteration' },
];

export const FORMULA_PARAMS = [
  { id: 'flame', type: 'text', group: 'xforms', def: DEFAULT_FLAME },
  { id: 'flame2', type: 'text', group: 'xforms', def: '' },   // continuation slots (formula/flamecodec.js)
  { id: 'flame3', type: 'text', group: 'xforms', def: '' },
  { id: 'flame4', type: 'text', group: 'xforms', def: '' },

  { id: 'solid', label: 'Solid From', type: 'select', group: 'est', options: SOLIDS, def: 0, interp: 'step' },
  { id: 'dnLevel', label: 'Surface Level', type: 'range', group: 'est', min: 0.02, max: 0.9, step: 0.001, def: 0.3, hardMin: 0.005, hardMax: 0.99, gate: 'solid', gateEq: [0, 2] },
  { id: 'dnGrid', label: 'Density Detail (voxels)', type: 'select', group: 'est', options: VOL_GRID_LABELS, def: 2, interp: 'step', gate: 'solid', gateEq: [0, 2] },
  { id: 'bkGrid', label: 'Bake Detail (voxels)', type: 'select', group: 'est', options: VOL_GRID_LABELS, def: 2, interp: 'step', gate: 'solid', gateEq: [3] },
  { id: 'dnPoints', label: 'Density Points', type: 'select', group: 'est', options: VOL_POINT_LABELS, def: 1, interp: 'step', gate: 'solid', gateEq: [0, 2] },
  { id: 'beam', label: 'Search Width', type: 'select', group: 'est', options: BEAMS, def: 1, interp: 'step' },
  { id: 'prim', label: 'Primitive', type: 'select', group: 'est', options: PRIMS, def: 0, interp: 'step' },
  { id: 'primSize', label: 'Primitive Size', type: 'range', group: 'est', min: 0.05, max: 2, step: 0.001, def: 0.5, hardMin: 0.001, gate: 'prim', gateEq: [1, 2, 3], mutate: true },
  { id: 'boxTrim', label: 'Box Trim', type: 'range', group: 'est', min: 0.5, max: 1.5, step: 0.001, def: 1, hardMin: 0.05, hardMax: 4 },
  { id: 'colSpeed', label: 'Colour Speed', type: 'range', group: 'est', min: 0, max: 1, step: 0.001, def: 0.5, hardMin: 0, hardMax: 1, mutate: true },
  { id: 'earlyOut', label: 'Far-field Early-out (0 = off)', type: 'range', group: 'est', min: 0, max: 4, step: 0.01, def: 1, hardMin: 0, interp: 'none' },

  // Depth: a fixed count draws every leaf at the same level, so a transform that shrinks
  // little leaves big leaf boxes (visible steps). 'Down to pixel size' follows each branch
  // until its leaf is smaller than a pixel, up to Max Depth.
  { id: 'depthMode', label: 'Depth', type: 'select', group: 'iter', options: DEPTHS, def: 1, interp: 'step' },
  { id: 'leafPx', label: 'Leaf Size (pixels)', type: 'range', group: 'iter', min: 0.25, max: 8, step: 0.01, def: 1, hardMin: 0.05, hardMax: 64, gate: 'depthMode', gateEq: [1] },
  { id: 'maxDepth', label: 'Max Depth', type: 'range', group: 'iter', min: 4, max: MAX_FLAME_ITERS, step: 1, def: 40, int: true, hardMin: 1, hardMax: MAX_FLAME_ITERS, gate: 'depthMode', gateEq: [1] },
  // Smoothing: rays stop on the distance level set half this many pixels out, and normals are
  // estimated over this many pixels. The surface is a staircase of leaf boxes; hit exactly it
  // aliases into moiré fringes that crawl as the view turns. 0 = the raw staircase.
  { id: 'normPx', label: 'Smoothing (pixels)', type: 'range', group: 'iter', min: 0, max: 8, step: 0.01, def: 2, hardMin: 0, hardMax: 32 },
  { id: 'iterations', label: 'Iterations', type: 'range', group: 'iter', min: 1, max: MAX_FLAME_ITERS, step: 1, def: 8, int: true, hardMin: 1, hardMax: MAX_FLAME_ITERS, gate: 'depthMode', gateEq: [0] },
  // Step Factor above 1 steps further than the distance estimate allows. The estimate is a true
  // bound, so that only skips surface: from far away rays jump clean over thin parts of a flame
  // and it seems to vanish.
  ...marchParams({ stepFactor: { def: 0.85, max: 1, hardMax: 1 } }),
];

defineParams({
  groups: GROUPS_LEFT,
  params: FORMULA_PARAMS,
  scene: {
    override: {
      colorSource: { options: ['Flame colour', 'Orbit trap', 'Depth (expansion)'] },
      dist: { def: 4.2 }, rotX: { def: 0.42 }, rotY: { def: 0.78 },
    },
  },
});
