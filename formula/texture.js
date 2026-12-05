// Organon has one formula texture (unit 4). The density solid and the baked exact solid both
// keep their data here in JS; whichever one the current view uses is (re)sent to the GPU when
// it isn't the one there already.

let ctx = null;
let owner = null;

export function setTextureCtx(c){ ctx = c; owner = null; }

// Send tex ({ w, h, data }) to the GPU for `name`. false if the GPU refuses it (too big).
export function upload(name, tex){
  if(!ctx) return false;
  const ok = ctx.setFormulaTexture(tex);
  owner = ok === false ? null : name;
  return ok;
}

// Called each time `name` is drawn: re-send its texture if the other solid replaced it.
export function ensure(name, tex){
  if(ctx && tex && owner !== name) upload(name, tex);
}
