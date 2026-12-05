# Aktis — Solid IFS on Organon

Solid IFS / Flame IFS fractals (after Catoptron 3D), rebuilt as a formula app on the
[Organon](https://github.com/snicker02/Organon) engine — the same engine as Kyma and Eidos.
You get Organon's surface, path-traced and volumetric modes, materials, sequencer, video and
frame export, mobile layout, undo, Evolve and Rebirth, with Aktis' transform editor in the
Formula panel.

Created with help from Claude AI.

## Setup

This zip includes a copy of Organon in `core/`, so it runs as soon as it is unzipped:

```bash
python3 -m http.server 8000      # then open http://localhost:8000 (not file://)
```

For the GitHub repo, swap the copy for the submodule (as in Kyma and Eidos):

```bash
git rm -r --cached core 2>/dev/null; rm -rf core
git submodule add https://github.com/snicker02/Organon.git core
git commit -m "Use Organon engine as submodule"
```

Built and tested against Organon v1.6.0. GitHub Pages builds the
submodule as long as `.gitmodules` uses the https URL.

## Two ways to make the solid (**Solid From**)

- **Exact IFS**: the transforms are walked backwards to depth (below). This gives infinite
  detail and crisp edges, but it needs every transform to **shrink** space.
- **Density**: the flame is drawn the way a flame renderer draws it. The chaos game runs the
  true forward maps (16 million points by default), every point is counted into a fine 3D grid
  (512 voxels across by default), and the solid is where that density passes **Surface
  Level**. The grid is sparse: only the parts of space the flame reaches are stored, as
  bricks of 8×8×8 voxels. Rendering reads a handful of texels per step, whatever the flame,
  so it's as fast as the simplest formula. It works for any flame and carries the flame
  colour. The build runs in a background worker: a preview appears after an eighth of the
  points, then the full volume.
- **Exact IFS, baked (fast)**: the exact solid sampled once on the GPU into the same kind
  of sparse grid (**Bake Detail**, 512 voxels across by default), then drawn from the grid.
  Exploring is as fast as the density, however heavy the exact settings are (on Brad's test
  flame, 8× faster than the live exact solid). Detail stops at one voxel, so switch back to
  **Exact IFS** for final renders. The bake runs again by itself when the flame or an exact
  setting changes.
- **Auto** (the default) measures each transform on the attractor. If any transform
  stretches part of it (log, spherical, swirl and the like near their centres), Auto uses
  the density. Otherwise it uses the exact solid.

Why the density: where a transform stretches space, walking it backwards never makes the
boxes smaller. The exact solid then shows those boxes as steps at any depth or setting, and
the shape it draws there isn't the flame's attractor at all.

Density settings:
- **Surface Level** (live): low wraps the solid around even the faint spray, high keeps only
  the dense core. The density is logarithmic, as in a flame render.
- **Density Detail** (256 / 384 / 512 / 640 voxels): finer detail, a bigger build and more
  GPU memory.
- **Density Points** (8 to 128 million): more points give a smoother, less grainy surface and
  a longer build.

## How it renders

Each transform is a contractive map (affine × scale × rotation × move, then a flame
variation and an optional post variation). The distance estimate walks the inverse maps
for **Iterations** levels and ends on a primitive (the flame's hull box, or a sphere,
box or octahedron).

The walk is a fixed-cost beam search: at every level it keeps the **Search Width** best
children (by their image boxes) and folds every dropped child into a lower bound. The cost
per pixel is fixed, like Kyma's formulas, so there is no runaway shader and no driver reset
— the cause of the crashes in the old Aktis.

The trade-off is that correctness on overlapping transforms depends on the search width:

| Search Width | Use for |
|---|---|
| 1 (greedy) | non-overlapping sets (Sierpinski, sponges, Vicsek) — fastest |
| 2–3 | mild overlap |
| 4 | strongly overlapping or rotated flames — can still leave small fins |

The presets set the width they need.

### Depth

**Depth → Down to pixel size** (the default) follows each branch until its leaf is
smaller than **Leaf Size** pixels as seen from the camera, up to **Max Depth** (64 at most).
Near the camera it goes deep and far away it stops early, so there are no steps.

**Depth → Fixed iterations** stops every branch at the same level. A transform that
shrinks only a little (say ×0.9) still has big leaf boxes after that many levels, and they
show up as stacked boxes, or "steps". When that happens, the Transforms panel says
"big leaf boxes". Fixed depth is much cheaper, so the presets use it. They were designed
at a fixed count.

### Smoothing

The surface is a staircase of leaf boxes, often smaller than a pixel. When a ray hits that
staircase exactly and sees it at a grazing angle, it aliases into moiré fringes that crawl as
the view turns. **Smoothing (pixels)** (Iteration panel, default 2) stops rays on the distance
level set half that many pixels out, where the staircase has merged into one smooth surface,
and estimates normals over that many pixels (Organon 1.5.0's `HIT_PIX` and `NORMAL_PIX`).
Set it to 0 to see the raw staircase.

### Haze, shadows and stranded rays

Away from the solid the distance estimate is only a bound, and often far below the true
distance, because swirl and other warps divide it by their worst-case stretch. Rays crawl
through those regions and can run out of steps. Aktis switches on Organon's (1.3.0)
opt-ins for this:
- a ray that runs out of steps carries on to the ground or the sky
- the Volumetric haze is integrated by path length
- shadows are hard, with no penumbra estimated from the distance

Without them, the bound's shapes showed as grey ghosts in the haze and as dark ghosts
over the ground.

## Transforms panel

**+ Transform** adds a map; **Import .flame…** reads Flame IFS / Aktis `.flame` files.
Each card has on/off, duplicate, delete and: variation + its parameters and amount, post
variation, scale, rotate X/Y/Z, move X/Y/Z and colour. Every edit is one undo step.

The flame is saved in the project, the discovery string and presets (as compact text in
the `flame`…`flame4` parameters, up to about 60 transforms).

## Not yet supported

- xaos (per-transform weights between transforms) — dropped on import
- final transform and the old whole-fractal world transform (use Organon's Object Transform)
- importing old Aktis 0.x presets / project files
- the CPU distance for the exact solid (used for focus, Auto Shell and Rebirth scoring) is
  approximate, built from a chaos-game point cloud

## Tests

```bash
node tests/run.mjs        # contract, codec, shader source for every variation, uniforms, CPU DE
node tests/browser.mjs    # needs Playwright: compiles 106 shader variants, renders every preset
```

`tools/gpu-probe.html` (served from the repo root) builds a small density volume and checks
the shader's distance, density and colour against the CPU mirror at 64 points.

## Files

```
index.html, main.js       page (Organon template) and entry
formula/index.js          installFormula(): presets, Rebirth, editor hook
formula/params.js         parameters and groups
formula/glsl.js           specialised shader: inverse maps, beam walk, primitives
formula/de.js             uniforms, CPU estimate, auto framing
formula/editor.js         transform editor cards
formula/flame.js          flame model, .flame parser, variation list
formula/varfwd.js, vinv.js  forward / inverse variations
formula/flamecodec.js     compact flame text, split across four parameters
formula/volume*.js        density solid: build (worker), layout, CPU mirror
formula/bake*.js          baked exact solid: GPU sampling, layout, CPU mirror
formula/texture.js        which solid's data is on the formula texture
formula/presets-data.js   generated by tools/build-presets.mjs from tools/flames/
core/                     Organon (git submodule)
```

## License

MIT — see LICENSE. © 2026 Brad Stefanov (snicker02).
