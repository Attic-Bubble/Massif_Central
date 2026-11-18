// ---------------------------------------------------------------------------------------------
// scene.wgsl — global bind group (group 0) shared by every scene pass, plus terrain sampling,
// lighting, shadow and atmosphere helpers. Bindings mirrored in src/render/globals.ts.
// ---------------------------------------------------------------------------------------------
#include common
#include frame_struct
#include atmo_common

struct AtmoOut {
  sh: array<vec4f, 4>,     // L1 irradiance SH (rgb): E(n) = sh0 + sh1*n.y + sh2*n.z + sh3*n.x
  sunIllum: vec4f,         // sun illuminance reaching the camera altitude (rgb)
  fogAmbient: vec4f,       // mean sky radiance, used to light fog
  horizon: vec4f,          // sky radiance near the horizon (water reflections)
  zenith: vec4f,
};

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var sRepeat: sampler;
@group(0) @binding(2) var sClamp: sampler;
@group(0) @binding(3) var sShadow: sampler_comparison;
@group(0) @binding(4) var tHDetail: texture_2d<f32>;
@group(0) @binding(5) var tHFar: texture_2d<f32>;
@group(0) @binding(6) var tNDetail: texture_2d<f32>;
@group(0) @binding(7) var tNFar: texture_2d<f32>;
@group(0) @binding(8) var tEcoA: texture_2d<f32>;
@group(0) @binding(9) var tEcoB: texture_2d<f32>;
@group(0) @binding(10) var tShadow: texture_depth_2d_array;
@group(0) @binding(11) var tHorizon: texture_2d<f32>;
@group(0) @binding(12) var tHorizonFar: texture_2d<f32>;
@group(0) @binding(13) var tTransmit: texture_2d<f32>;
@group(0) @binding(14) var tFroxScat: texture_3d<f32>;
@group(0) @binding(15) var tFroxTrans: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> atmo: AtmoOut;
@group(0) @binding(17) var tNoise: texture_2d<f32>;

const DETAIL_BLEND = 384.0;

// ------------------------------------------------------------------ terrain sampling
fn hTap(t: texture_2d<f32>, n: i32, i: vec2i) -> f32 { return textureLoad(t, clamp(i, vec2i(0), vec2i(n - 1)), 0).r; }
fn hBilinear(t: texture_2d<f32>, n: i32, origin: f32, spacing: f32, p: vec2f) -> f32 {
  let g = (p - vec2f(origin)) / spacing;
  let gf = floor(g); let i = vec2i(gf); let f = g - gf;
  let a = hTap(t, n, i); let b = hTap(t, n, i + vec2i(1, 0));
  let c = hTap(t, n, i + vec2i(0, 1)); let d = hTap(t, n, i + vec2i(1, 1));
  return a + (b - a) * f.x + (c - a) * f.y + (a - b - c + d) * f.x * f.y;
}
fn detailWeight(p: vec2f) -> f32 {
  let e = max(abs(p.x), abs(p.y));
  let a = F.world.x - F.world.y * 2.0;
  return ss(a, a - DETAIL_BLEND, e);
}
fn terrainHeight(p: vec2f) -> f32 {
  let w = detailWeight(p);
  let hf = hBilinear(tHFar, i32(F.world2.y), -F.world.z, F.world.w, p);
  if (w <= 0.0) { return hf; }
  let hd = hBilinear(tHDetail, i32(F.world2.x), -F.world.x, F.world.y, p);
  return mix(hf, hd, w);
}
fn detailUV(p: vec2f) -> vec2f { return ((p + vec2f(F.world.x)) / F.world.y + 0.5) / F.world2.x; }
fn farUV(p: vec2f) -> vec2f { return ((p + vec2f(F.world.z)) / F.world.w + 0.5) / F.world2.y; }
fn ecoUV(p: vec2f) -> vec2f { return ((p + vec2f(F.world.x)) / F.world2.w + 0.5) / F.world2.z; }

/** terrain attributes: xyz normal, w = rock exposure; second: openness (ambient occlusion) */
struct TerrainAttr { n: vec3f, rock: f32, open: f32 };
fn terrainAttr(p: vec2f) -> TerrainAttr {
  let w = detailWeight(p);
  let af = textureSampleLevel(tNFar, sClamp, farUV(p), 0.0);
  var a = af;
  if (w > 0.0) { a = mix(af, textureSampleLevel(tNDetail, sClamp, detailUV(p), 0.0), w); }
  var o: TerrainAttr;
  o.n = octDecode(a.xy);
  o.rock = a.z;
  o.open = a.w;
  return o;
}
fn terrainAttrGrad(p: vec2f) -> TerrainAttr {
  let w = detailWeight(p);
  let af = textureSample(tNFar, sClamp, farUV(p));
  var a = af;
  let ad = textureSample(tNDetail, sClamp, detailUV(p));
  a = mix(af, ad, w);
  var o: TerrainAttr;
  o.n = octDecode(a.xy);
  o.rock = a.z;
  o.open = a.w;
  return o;
}

// ------------------------------------------------------------------ lighting
fn skyIrradiance(n: vec3f) -> vec3f {
  return max(atmo.sh[0].rgb + atmo.sh[1].rgb * n.y + atmo.sh[2].rgb * n.z + atmo.sh[3].rgb * n.x, vec3f(0.0));
}
/** solar illuminance reaching world point p (sun transmittance through the atmosphere above p) */
fn sunIlluminance(p: vec3f) -> vec3f {
  let pp = planetPos(p);
  let r = length(pp);
  let mu = dot(pp / r, F.sunDir.xyz);
  return F.sunColor.rgb * sampleTransmittance(tTransmit, sClamp, r, mu);
}

// cascaded shadow maps
fn cascadeShadow(p: vec3f, n: vec3f, viewDepth: f32, jitter: f32) -> f32 {
  let nc = i32(F.shadowInfo.x);
  if (nc == 0) { return 1.0; }
  var ci = -1;
  for (var i = 0; i < 4; i++) { if (i < nc && viewDepth < F.splits[i]) { ci = i; break; } }
  if (ci < 0) { return 1.0; }
  let texel = F.splits[ci] * 2.4 * F.shadowInfo.z;
  let wp = p + n * texel * 1.5;
  let s = F.shadowVP[ci] * vec4f(wp, 1.0);
  let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  // rotated 8-tap Poisson PCF
  let ang = jitter * TAU; let cs = cos(ang); let sn = sin(ang);
  let r = 1.6 * F.shadowInfo.z;
  var acc = 0.0;
  let P = array<vec2f, 8>(vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457), vec2f(-0.203, 0.621),
                          vec2f(0.962, -0.195), vec2f(0.473, -0.480), vec2f(0.519, 0.767), vec2f(0.185, -0.893));
  for (var k = 0; k < 8; k++) {
    let o = P[k];
    let ro = vec2f(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * r;
    acc += textureSampleCompareLevel(tShadow, sShadow, uv + ro, ci, s.z);
  }
  var sh = acc / 8.0;
  // fade out at the end of the last cascade
  if (ci == nc - 1) { sh = mix(sh, 1.0, ss(F.splits[ci] * 0.85, F.splits[ci], viewDepth)); }
  return sh;
}

fn horizonShadow(p: vec3f) -> f32 {
  let w = detailWeight(p.xz);
  let far = textureSampleLevel(tHorizonFar, sClamp, farUV(p.xz), 0.0).r;
  if (w <= 0.0) { return far; }
  let det = textureSampleLevel(tHorizon, sClamp, detailUV(p.xz), 0.0).r;
  return mix(far, det, w);
}

/** combined sun visibility for a surface point */
fn sunVisibility(p: vec3f, n: vec3f, viewDepth: f32, jitter: f32) -> f32 {
  let hz = horizonShadow(p);
  if (hz <= 0.001) { return 0.0; }
  return hz * cascadeShadow(p, n, viewDepth, jitter);
}

fn fresnelSchlick(c: f32, f0: f32) -> f32 { return f0 + (1.0 - f0) * pow(1.0 - c, 5.0); }
fn ggxSpec(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
  let h = normalize(v + l);
  let nh = sat(dot(n, h)); let nl = sat(dot(n, l)); let nv = max(dot(n, v), 1e-3);
  let a = rough * rough; let a2 = a * a;
  let d = a2 / (PI * sq(nh * nh * (a2 - 1.0) + 1.0));
  let k = a * 0.5;
  let g = nl / (nl * (1.0 - k) + k) / (nv * (1.0 - k) + k);
  return d * g * 0.25 * fresnelSchlick(sat(dot(v, h)), f0) * nl;
}

// ------------------------------------------------------------------ aerial perspective + fog (froxels)
fn viewDepthOf(p: vec3f) -> f32 { return dot(p - F.camPos.xyz, F.camFwd.xyz); }
fn applyAtmosphere(c: vec3f, p: vec3f, fragXY: vec2f) -> vec3f {
  let d = max(viewDepthOf(p), 0.0);
  let uv = fragXY * F.screen.zw;
  let nearD = F.froxel.x;
  let s = log(max(d, nearD) / nearD) / F.froxel.z * F.froxel.w;
  let w = (s + 0.5) / F.froxel.w;
  let sc = textureSampleLevel(tFroxScat, sClamp, vec3f(uv, w), 0.0).rgb;
  let tr = textureSampleLevel(tFroxTrans, sClamp, vec3f(uv, w), 0.0).rgb;
  let k = sat(d / nearD);
  return c * mix(vec3f(1.0), tr, k) + sc * k;
}
