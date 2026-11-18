// ---------------------------------------------------------------------------------------------
// atmo_common.wgsl — physically based atmosphere (after Hillaire 2020, "A Scalable and Production
// Ready Sky and Atmosphere Rendering Technique"). Distances in km inside these functions.
// World y (metres) is altitude above sea level.
// ---------------------------------------------------------------------------------------------
const R_GROUND = 6360.0;
const R_TOP = 6460.0;
const RAY_SCAT = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAY_H = 8.0;
const MIE_SCAT = 3.996e-3;
const MIE_EXT = 4.44e-3;
const MIE_H = 1.2;
const OZONE_ABS = vec3f(0.650e-3, 1.881e-3, 0.085e-3);
const GROUND_ALBEDO = vec3f(0.18, 0.19, 0.15);
const TRANS_W = 256.0;
const TRANS_H = 64.0;
const MS_RES = 32.0;

struct Medium { scat: vec3f, ext: vec3f, rayS: vec3f, mieS: f32 };

fn medium(hKm: f32, mieScale: f32) -> Medium {
  let h = max(hKm, 0.0);
  let r = exp(-h / RAY_H);
  let m = exp(-h / MIE_H) * mieScale;
  let oz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  var o: Medium;
  o.rayS = RAY_SCAT * r;
  o.mieS = MIE_SCAT * m;
  o.scat = o.rayS + vec3f(o.mieS);
  o.ext = o.rayS + vec3f(MIE_EXT * m) + OZONE_ABS * oz;
  return o;
}

fn phaseRayleigh(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn phaseHG(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5)); }
// Cornette-Shanks style Mie approximation
fn phaseMie(c: f32) -> f32 { let g = 0.8; let k = 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g); return k * (1.0 + c * c) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5); }

// ray / sphere: distance to the far intersection (or -1)
fn raySphereFar(ro: vec3f, rd: vec3f, R: f32) -> f32 {
  let b = dot(ro, rd); let c = dot(ro, ro) - R * R; let d = b * b - c;
  if (d < 0.0) { return -1.0; }
  return -b + sqrt(d);
}
fn raySphereNear(ro: vec3f, rd: vec3f, R: f32) -> f32 {
  let b = dot(ro, rd); let c = dot(ro, ro) - R * R; let d = b * b - c;
  if (d < 0.0) { return -1.0; }
  let s = sqrt(d);
  let t0 = -b - s;
  if (t0 > 0.0) { return t0; }
  return -1.0;
}

// --- transmittance LUT parametrisation (Bruneton)
fn transmittanceUV(r: f32, mu: f32) -> vec2f {
  let H = sqrt(R_TOP * R_TOP - R_GROUND * R_GROUND);
  let rho = sqrt(max(0.0, r * r - R_GROUND * R_GROUND));
  let disc = r * r * (mu * mu - 1.0) + R_TOP * R_TOP;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = R_TOP - r; let dMax = rho + H;
  let xm = (d - dMin) / (dMax - dMin);
  let xr = rho / H;
  // keep half a texel off the borders
  return vec2f(0.5 / TRANS_W + xm * (1.0 - 1.0 / TRANS_W), 0.5 / TRANS_H + xr * (1.0 - 1.0 / TRANS_H));
}
fn transmittanceParams(uv0: vec2f) -> vec2f {
  let uv = vec2f((uv0.x - 0.5 / TRANS_W) / (1.0 - 1.0 / TRANS_W), (uv0.y - 0.5 / TRANS_H) / (1.0 - 1.0 / TRANS_H));
  let H = sqrt(R_TOP * R_TOP - R_GROUND * R_GROUND);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + R_GROUND * R_GROUND);
  let dMin = R_TOP - r; let dMax = rho + H;
  let d = dMin + uv.x * (dMax - dMin);
  var mu = 1.0;
  if (d > 0.0) { mu = clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0); }
  return vec2f(r, mu);
}

fn sampleTransmittance(t: texture_2d<f32>, s: sampler, r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(t, s, transmittanceUV(r, mu), 0.0).rgb;
}
fn sampleMS(t: texture_2d<f32>, s: sampler, r: f32, mu: f32) -> vec3f {
  let uv = vec2f(mu * 0.5 + 0.5, (r - R_GROUND) / (R_TOP - R_GROUND));
  let st = vec2f(0.5 / MS_RES) + uv * (1.0 - 1.0 / MS_RES);
  return textureSampleLevel(t, s, st, 0.0).rgb;
}
/** planet-space position (km) of a world point (m) */
fn planetPos(p: vec3f) -> vec3f { return vec3f(p.x * 1e-3, R_GROUND + max(p.y, 0.0) * 1e-3 + 0.001, p.z * 1e-3); }
