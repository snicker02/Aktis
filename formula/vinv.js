// The variation inverses, from Aktis (engine/flamede.js), where each was checked numerically
// (V(V^-1(q)) == q, and ve bounds the inverse's Jacobian). Verbatim GLSL; formula/glsl.js renames
// the uniforms it reads to the locals of the walk and swaps the hyperbolic built-ins GLSL ES 1.00
// lacks for its own.
import { FLAME_VARIATIONS } from './flame.js';

// The variation-inverse table. Verbatim from Catoptron 3D, where each inverse was checked
// numerically for V(V^-1(q)) == q and the expansion bound for each was derived in closed form.
function buildVInv(){
  const VP = (k, i) => `${['uFlameVP', 'uFlameVQ', 'uFlameVR'][Math.floor(i / 4)]}[${k}].${'xyzw'[i % 4]}`;

  const V_INV = [
    // linear3D: V(p) = A*p
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        q = q / A; ve = 1.0 / abs(A); }`,
    // spherical3D: an involution, so the inverse is the same map with the same amount
    k => `      { float A = uFlameVAmt[${k}];
        float r2 = max(dot(q, q), 1e-9);
        q = q * (A / r2); ve = abs(A) / r2; }`,
    // swirl: radius is preserved (up to the amount) and the angle turns by -k*r^2, so undoing
    // it is exact — unwind the amount first, then turn the angle back by the SAME r
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float kk = ${VP(k, 0)};
        vec3 u = q / A;
        float r2 = u.x * u.x + u.y * u.y;
        float th = kk * r2;
        float c = cos(th), sn = sin(th);
        q = vec3(c * u.x - sn * u.y, sn * u.x + c * u.y, u.z);
        float cc = 2.0 * abs(kk) * r2;
        ve = (1.0 / abs(A)) * sqrt(1.0 + cc * cc * 0.5 + cc * sqrt(1.0 + cc * cc * 0.25)); }`,
    // radial power: rho -> A*rho^n with the direction kept, so the inverse is (rho/A)^(1/n).
    // Radial and tangential eigenvalues differ, hence the max.
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float n = ${VP(k, 1)}; n = abs(n) < 0.05 ? (n < 0.0 ? -0.05 : 0.05) : n;
        float r = max(length(q), 1e-9);
        float rin = pow(max(r / abs(A), 1e-12), 1.0 / n);
        q = q * (rin / r);
        float tang = rin / r;
        float radial = abs(rin / (n * r));
        ve = max(tang, radial); }`,
    // exp: V(p) = A*e^x*(cos y, sin y), z scaled. The inverse is the PRINCIPAL log, which is a
    // right inverse everywhere off the axis — exactly what the backward path needs, even though
    // exp is many-to-one going forward. Conformal, so the norm is 1/|q_xy|.
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float rr = max(length(q.xy), 1e-7);
        q = vec3(log(rr / abs(A)), atan(q.y, q.x), q.z / A);
        ve = max(1.0 / rr, 1.0 / abs(A)); }`,
    // log: the mirror image of exp — its inverse IS exp.
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float e = exp(q.x / A);
        q = vec3(e * cos(q.y / A), e * sin(q.y / A), q.z / A);
        ve = max(e / abs(A), 1.0 / abs(A)); }`,
    // unpolar: A*e^y*(sin x, cos x) — exp with the axes swapped, inverted the same way
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float rr = max(length(q.xy), 1e-7);
        q = vec3(atan(q.x, q.y), log(rr / abs(A)), q.z / A);
        ve = max(1.0 / rr, 1.0 / abs(A)); }`,
    // polar: (A*theta/pi, A*(r-1)). Its preimage needs r > 0, so a point below that has none —
    // report a huge distance instead so the selection simply picks a different map.
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float th = PI * q.x / A;
        float rr = q.y / A + 1.0;
        if(rr <= 1e-6){ q = vec3(1e12); ve = 1e12; }
        else {
          q = vec3(rr * cos(th), rr * sin(th), q.z / A);
          ve = max(PI * rr / abs(A), 1.0 / abs(A));
        } }`,
    // zscale: (x, y, A*z). JWildfire's zscale only WRITES z, so on its own it would collapse a
    // dimension; the standard usage pairs it with linear3D, and that pairing is what this is.
    k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        q = vec3(q.x, q.y, q.z / A);
        ve = max(1.0, 1.0 / abs(A)); }`,
    // zcone: (x, y, z + A*sqrt(x^2+y^2)) — again the linear3D pairing. A shear in z, so the
    // inverse just subtracts the cone back off.
    k => `      { float A = uFlameVAmt[${k}];
        q = vec3(q.x, q.y, q.z - A * length(q.xy));
        ve = sqrt(3.0 + A * A); }`
  ];

  // The complex-analytic family, generated from one template. Each entry is
  //   [ inverse expression, |forward derivative| expression ]
  // evaluated at w = f^-1(q/A). Because these maps are conformal the inverse's derivative is
  // just the reciprocal of the forward one, so only the FORWARD derivative has to be written —
  // twelve hand-derived inverse derivatives would have been twelve chances to be subtly wrong.
  const CX = [
    ['sin',  'casin(u)',        'ccos(w)'],
    ['cos',  'cacos(u)',        'csin(w)'],
    ['tan',  'catan(u)',        'cinv(csqr(ccos(w)))'],
    ['sinh', 'casinh(u)',       'ccosh(w)'],
    ['cosh', 'cacosh(u)',       'csinh(w)'],
    ['tanh', 'catanh(u)',       'cinv(csqr(ccosh(w)))'],
    ['sec',  'cacos(cinv(u))',  'cdiv(csin(w), csqr(ccos(w)))'],
    ['csc',  'casin(cinv(u))',  'cdiv(ccos(w), csqr(csin(w)))'],
    ['cot',  'catan(cinv(u))',  'cinv(csqr(csin(w)))'],
    ['sech', 'cacosh(cinv(u))', 'cdiv(csinh(w), csqr(ccosh(w)))'],
    ['csch', 'casinh(cinv(u))', 'cdiv(ccosh(w), csqr(csinh(w)))'],
    ['coth', 'catanh(cinv(u))', 'cinv(csqr(csinh(w)))']
  ];
  CX.forEach(([, inv, der]) => V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec2 u = vec2(q.x, q.y) / A;
        vec2 w = ${inv};
        float dm = max(length(${der}), 1e-7);
        q = vec3(w.x, w.y, q.z / A);
        ve = max(1.0 / (abs(A) * dm), 1.0 / abs(A)); }`));

  // mobius3D: T(p) = b + lambda*R*(p-a)/|p-a|^2. The inverse undoes translate, scale and
  // rotation, then inverts about the centre again — every step closed form, and conformal, so
  // the norm is exactly 1/(lambda*|u|^2).
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 ctr = vec3(${VP(k, 2)}, ${VP(k, 3)}, ${VP(k, 4)});
        vec3 mv  = vec3(${VP(k, 5)}, ${VP(k, 6)}, ${VP(k, 7)});
        float lam = ${VP(k, 8)}; lam = abs(lam) < 1e-4 ? 1e-4 : lam;
        vec3 rot = vec3(${VP(k, 9)}, ${VP(k, 10)}, ${VP(k, 11)});
        vec3 u = rotE3inv((q / A - mv) / lam, rot);
        float uu = max(dot(u, u), 1e-12);
        q = ctr + u / uu;
        ve = 1.0 / (abs(A) * abs(lam) * uu); }`);

  // ── 0.4 additions ───────────────────────────────────────────────────────────────────────
  // Every entry: u = q/A, undo g, and ve = the largest singular value of the inverse's Jacobian
  // at that point (over |A|). tools/validate.py gate 5 checks both on the GPU: the forward map of
  // the result must land back on q, and ve must bound a finite-difference Jacobian.
  const NO_PRE = `q = vec3(1e12); ve = 1e12;`;     // no preimage: the selection skips this map
  const SHEAR = c => `sqrt(1.0 + ${c} * ${c} * 0.5 + abs(${c}) * sqrt(1.0 + ${c} * ${c} * 0.25))`;
  // julia: the inverse of a square root is the square, whichever root was taken
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec2 u = q.xy / A;
        q = vec3(u.x * u.x - u.y * u.y, 2.0 * u.x * u.y, q.z / A);
        ve = max(2.0 * length(u), 1.0) / abs(A); }`);
  // juliaN: angle times N, radius to N/dist. Radial and tangential stretch differ unless
  // dist = 1, hence the max of the two.
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float N = floor(${VP(k, 0)} + 0.5); N = N == 0.0 ? 1.0 : N;
        float dist = ${VP(k, 1)}; dist = abs(dist) < 0.05 ? (dist < 0.0 ? -0.05 : 0.05) : dist;
        vec2 u = q.xy / A;
        float rp = max(length(u), 1e-9);
        float e = N / dist;
        float rr = pow(rp, e);
        float th = atan(u.y, u.x) * N;
        q = vec3(rr * cos(th), rr * sin(th), q.z / A);
        ve = max(max(abs(e), abs(N)) * rr / rp, 1.0) / abs(A); }`);
  // cpow: z = exp(Log(w)/c), valid only where Log z = Log(w)/c, i.e. its imaginary part is a
  // principal angle; anywhere else the principal power never reaches w.
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec2 c = vec2(${VP(k, 0)}, ${VP(k, 1)});
        if(dot(c, c) < 1e-6) c = vec2(1e-3, 0.0);
        vec2 u = q.xy / A;
        vec2 v = cdiv(clog(u), c);
        if(abs(v.y) > PI){ ${NO_PRE} }
        else {
          vec2 z = cexpc(v);
          q = vec3(z, q.z / A);
          ve = max(length(z) / (length(c) * max(length(u), 1e-9)), 1.0) / abs(A);
        } }`);
  // horseshoe: same radius, half the angle
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec2 u = q.xy / A;
        float r = length(u), th = atan(u.y, u.x) * 0.5;
        q = vec3(r * cos(th), r * sin(th), q.z / A);
        ve = 1.0 / abs(A); }`);
  // eyefish3D: |p| = rho/(2 - rho), so p = u/(2 - rho); radial derivative 2/(2-rho)^2
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 u = q / A;
        float rho = length(u);
        if(rho >= 1.9999){ ${NO_PRE} }
        else {
          float d = 2.0 - rho;
          q = u / d;
          ve = max(2.0 / (d * d), 1.0 / d) / abs(A);
        } }`);
  // bubble3D: the inner sheet, r = 2 rho / (1 + sqrt(1 - rho^2)) (the cancellation-free form)
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 u = q / A;
        float rho = length(u);
        if(rho >= 0.9999){ ${NO_PRE} }
        else {
          float r = 2.0 * rho / (1.0 + sqrt(1.0 - rho * rho));
          q = rho > 1e-9 ? u * (r / rho) : u;
          float r2 = r * r;
          float fp = max(4.0 * (4.0 - r2) / ((r2 + 4.0) * (r2 + 4.0)), 1e-6);
          ve = max(1.0 / fp, (r2 + 4.0) * 0.25) / abs(A);
        } }`);
  // sinusoidal3D: principal arcsine per axis
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 u = q / A;
        if(max(abs(u.x), max(abs(u.y), abs(u.z))) > 1.0){ ${NO_PRE} }
        else {
          q = asin(u);
          vec3 c = sqrt(max(1.0 - u * u, vec3(1e-12)));
          ve = 1.0 / (min(c.x, min(c.y, c.z)) * abs(A));
        } }`);
  // bent: undo the doubling of negative x and the halving of negative y
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 u = q / A;
        q = vec3(u.x < 0.0 ? u.x * 0.5 : u.x, u.y < 0.0 ? u.y * 2.0 : u.y, u.z);
        ve = (u.y < 0.0 ? 2.0 : 1.0) / abs(A); }`);
  // twist: turn back by Rate x z. Its Jacobian is a rotation plus one shear column of length
  // |Rate| r, and the largest singular value of [I c; 0 1] is the closed form below.
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float kk = ${VP(k, 0)};
        vec3 u = q / A;
        float th = -kk * u.z, c = cos(th), sn = sin(th);
        q = vec3(c * u.x - sn * u.y, sn * u.x + c * u.y, u.z);
        float cc = abs(kk) * length(u.xy);
        ve = ${SHEAR('cc')} / abs(A); }`);
  // taper: divide xy by 1 + Rate z; past the fold there is no preimage
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float kk = ${VP(k, 0)};
        vec3 u = q / A;
        float s = 1.0 + kk * u.z;
        if(s <= 1e-4){ ${NO_PRE} }
        else {
          q = vec3(u.xy / s, u.z);
          ve = (max(1.0 / s, 1.0) + abs(kk) * length(u.xy) / (s * s)) / abs(A);
        } }`);
  // waves3D: undo the three shears in reverse order; each contributes its own shear norm
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        float a = ${VP(k, 0)}, f = ${VP(k, 1)};
        vec3 u = q / A;
        float cz = a * f * cos(f * u.x); u.z -= a * sin(f * u.x);
        float cy = a * f * cos(f * u.z); u.y -= a * sin(f * u.z);
        float cx = a * f * cos(f * u.y); u.x -= a * sin(f * u.y);
        q = u;
        ve = ${SHEAR('cz')} * ${SHEAR('cy')} * ${SHEAR('cx')} / abs(A); }`);
  // signed power: sign(u)|u|^(1/p) per axis; diagonal Jacobian
  V_INV.push(k => `      { float A = uFlameVAmt[${k}]; A = abs(A) < 1e-5 ? 1e-5 : A;
        vec3 P = vec3(${VP(k, 0)}, ${VP(k, 1)}, ${VP(k, 2)});
        P = vec3(abs(P.x) < 0.05 ? (P.x < 0.0 ? -0.05 : 0.05) : P.x,
                 abs(P.y) < 0.05 ? (P.y < 0.0 ? -0.05 : 0.05) : P.y,
                 abs(P.z) < 0.05 ? (P.z < 0.0 ? -0.05 : 0.05) : P.z);
        vec3 u = q / A;
        vec3 a = max(abs(u), vec3(1e-9));
        vec3 ip = 1.0 / P;
        vec3 m = pow(a, ip);
        q = sign(u) * m;
        vec3 d = abs(ip) * m / a;
        ve = max(d.x, max(d.y, d.z)) / abs(A); }`);

  // V_INV is indexed by the variation id, so it must line up with FLAME_VARIATIONS exactly.
  // An off-by-one here silently gives an xform a DIFFERENT variation's inverse, which renders
  // as plausible-but-wrong geometry rather than as an error.

  if(V_INV.length !== FLAME_VARIATIONS.length){
    throw new Error('variation table desync: ' + V_INV.length + ' inverses for ' +
                    FLAME_VARIATIONS.length + ' variations');
  }
  return V_INV;
}
export const V_INV = buildVInv();

export const CPLX = `
vec2 cmul(vec2 a, vec2 b){ return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 cinv(vec2 a){ float d = max(dot(a, a), 1e-12); return vec2(a.x, -a.y) / d; }
vec2 cdiv(vec2 a, vec2 b){ return cmul(a, cinv(b)); }
vec2 csqr(vec2 a){ return vec2(a.x * a.x - a.y * a.y, 2.0 * a.x * a.y); }
vec2 cexpc(vec2 a){ float e = exp(a.x); return vec2(e * cos(a.y), e * sin(a.y)); }
vec2 clog(vec2 a){ return vec2(0.5 * log(max(dot(a, a), 1e-30)), atan(a.y, a.x)); }
vec2 csqrtc(vec2 a){
  float r = sqrt(max(length(a), 1e-30));
  float t = atan(a.y, a.x) * 0.5;
  return vec2(r * cos(t), r * sin(t));
}
vec2 csin(vec2 a){ return vec2(sin(a.x) * cosh(a.y), cos(a.x) * sinh(a.y)); }
vec2 ccos(vec2 a){ return vec2(cos(a.x) * cosh(a.y), -sin(a.x) * sinh(a.y)); }
vec2 csinh(vec2 a){ return vec2(sinh(a.x) * cos(a.y), cosh(a.x) * sin(a.y)); }
vec2 ccosh(vec2 a){ return vec2(cosh(a.x) * cos(a.y), sinh(a.x) * sin(a.y)); }
vec2 cmi(vec2 a){ return vec2(a.y, -a.x); }            // multiply by -i
vec2 cpi(vec2 a){ return vec2(-a.y, a.x); }            // multiply by +i
vec2 casin(vec2 z){ return cmi(clog(cpi(z) + csqrtc(vec2(1.0, 0.0) - csqr(z)))); }
vec2 cacos(vec2 z){ return cmi(clog(z + cpi(csqrtc(vec2(1.0, 0.0) - csqr(z))))); }
vec2 catan(vec2 z){ return 0.5 * cpi(clog(cdiv(vec2(0.0, 1.0) + z, vec2(0.0, 1.0) - z))); }
vec2 casinh(vec2 z){ return clog(z + csqrtc(csqr(z) + vec2(1.0, 0.0))); }
vec2 cacosh(vec2 z){ return clog(z + csqrtc(csqr(z) - vec2(1.0, 0.0))); }
vec2 catanh(vec2 z){ return 0.5 * clog(cdiv(vec2(1.0, 0.0) + z, vec2(1.0, 0.0) - z)); }
`;
