// ---------------------------------------------------------------------------------------------
// atmosphere.wgsl — LUT generation and the per-frame froxel volume.
//  transmittance_main  (once)        256x64
//  multiscatter_main   (once)        32x32
//  skyview_main        (per frame)   192x108   sky radiance around the camera
//  ambient_main        (per frame)   SH irradiance + sun illuminance  -> AtmoOut
//  froxel_main         (per frame)   view-aligned volume: aerial perspective + valley fog + haze
// ---------------------------------------------------------------------------------------------
#include common
#include frame_struct
#include atmo_common

struct AtmoOut {
  sh: array<vec4f, 4>,
  sunIllum: vec4f,
  fogAmbient: vec4f,
  horizon: vec4f,
  zenith: vec4f,
};

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var sClamp: sampler;
@group(0) @binding(2) var tTransmit: texture_2d<f32>;
@group(0) @binding(3) var tMS: texture_2d<f32>;
@group(0) @binding(4) var tSkyView: texture_2d<f32>;
@group(0) @binding(5) var oTransmit: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var oMS: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var oSkyView: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var<storage, read_write> oAtmo: AtmoOut;
@group(0) @binding(9) var oFroxScat: texture_storage_3d<rgba16float, write>;
@group(0) @binding(10) var oFroxTrans: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var oSkyFog: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var tHorizon: texture_2d<f32>;
@group(0) @binding(13) var tHorizonFar: texture_2d<f32>;
@group(0) @binding(14) var tShadow: texture_depth_2d_array;
@group(0) @binding(15) var sShadow: sampler_comparison;

fn hazeScale() -> f32 { return F.fog.z; }

// ------------------------------------------------------------------ transmittance
@compute @workgroup_size(8, 8)
fn transmittance_main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= TRANS_W || f32(id.y) >= TRANS_H) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(TRANS_W, TRANS_H);
  let rm = transmittanceParams(uv);
  let ro = vec3f(0.0, rm.x, 0.0);
  let rd = vec3f(sqrt(max(0.0, 1.0 - rm.y * rm.y)), rm.y, 0.0);
  let tMax = raySphereFar(ro, rd, R_TOP);
  let N = 40;
  var od = vec3f(0.0);
  let dt = tMax / f32(N);
  for (var i = 0; i < N; i++) {
    let p = ro + rd * (f32(i) + 0.5) * dt;
    let m = medium(length(p) - R_GROUND, 1.0);
    od += m.ext * dt;
  }
  textureStore(oTransmit, id.xy, vec4f(exp(-od), 1.0));
}

// ------------------------------------------------------------------ multiple scattering (Hillaire 2020, §5.5)
@compute @workgroup_size(8, 8)
fn multiscatter_main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= MS_RES || f32(id.y) >= MS_RES) { return; }
  let uv = (vec2f(id.xy) + 0.5) / MS_RES;
  let sunMu = uv.x * 2.0 - 1.0;
  let r = R_GROUND + uv.y * (R_TOP - R_GROUND);
  let ro = vec3f(0.0, r, 0.0);
  let sun = vec3f(sqrt(max(0.0, 1.0 - sunMu * sunMu)), sunMu, 0.0);
  var L2 = vec3f(0.0); var Fms = vec3f(0.0);
  let SQ = 8;
  for (var a = 0; a < SQ; a++) {
    for (var b = 0; b < SQ; b++) {
      let u = (f32(a) + 0.5) / f32(SQ); let v = (f32(b) + 0.5) / f32(SQ);
      let th = acos(1.0 - 2.0 * v); let ph = TAU * u;
      let rd = vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
      let tg = raySphereNear(ro, rd, R_GROUND);
      let tMax = select(raySphereFar(ro, rd, R_TOP), tg, tg > 0.0);
      let N = 20; let dt = tMax / f32(N);
      var T = vec3f(1.0); var Lacc = vec3f(0.0); var facc = vec3f(0.0);
      for (var i = 0; i < N; i++) {
        let p = ro + rd * (f32(i) + 0.5) * dt;
        let pr = length(p);
        let m = medium(pr - R_GROUND, 1.0);
        let Ts = sampleTransmittance(tTransmit, sClamp, pr, dot(p / pr, sun));
        let stepT = exp(-m.ext * dt);
        let S = m.scat * (1.0 / (4.0 * PI)) * Ts;                 // isotropic phase for MS
        let Sint = (S - S * stepT) / max(m.ext, vec3f(1e-7));
        let fint = (m.scat - m.scat * stepT) / max(m.ext, vec3f(1e-7));
        Lacc += T * Sint; facc += T * fint;
        T *= stepT;
      }
      if (tg > 0.0) {
        let pg = ro + rd * tg; let pn = normalize(pg);
        let Ts = sampleTransmittance(tTransmit, sClamp, R_GROUND, dot(pn, sun));
        Lacc += T * Ts * sat(dot(pn, sun)) * GROUND_ALBEDO / PI;
      }
      L2 += Lacc; Fms += facc;
    }
  }
  let inv = 1.0 / f32(SQ * SQ);
  L2 *= inv; Fms *= inv * (1.0 / (4.0 * PI)) * 4.0 * PI;
  let psi = L2 / max(vec3f(1.0) - Fms, vec3f(1e-3));
  textureStore(oMS, id.xy, vec4f(psi, 1.0));
}

// ------------------------------------------------------------------ sky view LUT
const SKY_W = 192.0;
const SKY_H = 108.0;
fn skyViewUVToDir(uv: vec2f, r: f32) -> vec3f {
  let vh = sqrt(max(r * r - R_GROUND * R_GROUND, 0.0));
  let cosBeta = vh / r;
  let beta = acos(clamp(cosBeta, -1.0, 1.0));
  let zh = PI - beta;
  var vz: f32;
  if (uv.y < 0.5) { var c = 2.0 * uv.y; c = 1.0 - c; c = c * c; c = 1.0 - c; vz = zh * c; }
  else { var c = uv.y * 2.0 - 1.0; c = c * c; vz = zh + beta * c; }
  let az = uv.x * TAU;
  // azimuth measured from the sun's azimuth
  return vec3f(sin(vz) * cos(az), cos(vz), sin(vz) * sin(az));
}

fn integrateSky(ro: vec3f, rd: vec3f, sun: vec3f, steps: i32, tLimit: f32) -> vec3f {
  let tg = raySphereNear(ro, rd, R_GROUND);
  var tMax = select(raySphereFar(ro, rd, R_TOP), tg, tg > 0.0);
  tMax = min(tMax, tLimit);
  let c = dot(rd, sun);
  let pR = phaseRayleigh(c); let pM = phaseMie(c);
  var T = vec3f(1.0); var L = vec3f(0.0);
  var tPrev = 0.0;
  for (var i = 0; i < steps; i++) {
    // quadratic step distribution: dense near the camera
    let f = (f32(i) + 0.5) / f32(steps);
    let t = tMax * f * f;
    let tn = tMax * sq((f32(i) + 1.0) / f32(steps));
    let dt = tn - tPrev; tPrev = tn;
    let p = ro + rd * t; let pr = length(p); let up = p / pr;
    let m = medium(pr - R_GROUND, hazeScale());
    let mu = dot(up, sun);
    let Ts = sampleTransmittance(tTransmit, sClamp, pr, mu);
    // planet shadow
    let shadowed = raySphereNear(p, sun, R_GROUND) > 0.0;
    let ms = sampleMS(tMS, sClamp, pr, mu);
    let S = select(Ts, vec3f(0.0), shadowed) * (m.rayS * pR + vec3f(m.mieS * pM)) + ms * m.scat;
    let stepT = exp(-m.ext * dt);
    L += T * (S - S * stepT) / max(m.ext, vec3f(1e-7));
    T *= stepT;
  }
  return L;
}

@compute @workgroup_size(8, 8)
fn skyview_main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= SKY_W || f32(id.y) >= SKY_H) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(SKY_W, SKY_H);
  let ro = vec3f(0.0, R_GROUND + max(F.camPos.y, 1.0) * 1e-3, 0.0);
  let r = ro.y;
  // sun in the LUT frame (azimuth 0)
  let s = F.sunDir.xyz;
  let sun = normalize(vec3f(length(s.xz), s.y, 0.0));
  let rd = skyViewUVToDir(uv, r);
  let L = integrateSky(ro, rd, sun, 32, 1e9);
  textureStore(oSkyView, id.xy, vec4f(L, 1.0));
}

fn skyViewSample(rd: vec3f) -> vec3f {
  let r = R_GROUND + max(F.camPos.y, 1.0) * 1e-3;
  let vh = sqrt(max(r * r - R_GROUND * R_GROUND, 0.0));
  let beta = acos(clamp(vh / r, -1.0, 1.0));
  let zh = PI - beta;
  let vz = acos(clamp(rd.y, -1.0, 1.0));
  var v: f32;
  if (vz < zh) { let c = vz / zh; v = 0.5 * (1.0 - sqrt(max(0.0, 1.0 - c))); }
  else { let c = (vz - zh) / beta; v = 0.5 + 0.5 * sqrt(max(c, 0.0)); }
  let sAz = atan2(F.sunDir.z, F.sunDir.x);
  var az = atan2(rd.z, rd.x) - sAz;
  az = fract(az / TAU);
  return textureSampleLevel(tSkyView, sClamp, vec2f(az, v), 0.0).rgb;
}

// ------------------------------------------------------------------ ambient SH + sun at camera
@compute @workgroup_size(1)
fn ambient_main() {
  var sh0 = vec3f(0.0); var sh1 = vec3f(0.0); var sh2 = vec3f(0.0); var sh3 = vec3f(0.0);
  var fogAmb = vec3f(0.0); var hor = vec3f(0.0);
  let pc = vec3f(0.0, R_GROUND + max(F.camPos.y, 1.0) * 1e-3, 0.0);
  let sunT = sampleTransmittance(tTransmit, sClamp, pc.y, F.sunDir.y);
  let sunE = F.sunColor.rgb * sunT;
  // ground (lower hemisphere): diffuse albedo lit by sun + sky
  let groundAlbedo = vec3f(0.10, 0.11, 0.07);
  let NU = 16; let NV = 8;
  var wsum = 0.0;
  for (var j = 0; j < NV * 2; j++) {
    for (var i = 0; i < NU; i++) {
      let u = (f32(i) + 0.5) / f32(NU); let v = (f32(j) + 0.5) / f32(NV * 2);
      let ct = 1.0 - 2.0 * v; let st = sqrt(max(0.0, 1.0 - ct * ct)); let ph = TAU * u;
      let d = vec3f(st * cos(ph), ct, st * sin(ph));
      var L: vec3f;
      if (ct > 0.0) { L = skyViewSample(d) * F.sunColor.rgb; fogAmb += L; }
      else { L = groundAlbedo / PI * sunE * sat(F.sunDir.y); }
      // L1 SH projection of radiance; irradiance convolution: A0 = PI, A1 = 2PI/3
      sh0 += L * 0.282095; sh1 += L * 0.488603 * d.y; sh2 += L * 0.488603 * d.z; sh3 += L * 0.488603 * d.x;
      if (ct > 0.0 && ct < 0.15) { hor += L; }
      wsum += 1.0;
    }
  }
  let dw = 4.0 * PI / wsum;
  sh0 *= dw; sh1 *= dw; sh2 *= dw; sh3 *= dw;
  // add sky-lit ground bounce into the lower hemisphere using the upper hemisphere's irradiance
  // E(n) = PI*0.282095*sh0 + (2PI/3)*0.488603*(sh1 n.y + ...)
  let c0 = PI * 0.282095; let c1 = 2.0 * PI / 3.0 * 0.488603;
  oAtmo.sh[0] = vec4f(sh0 * c0, 0.0);
  oAtmo.sh[1] = vec4f(sh1 * c1, 0.0);
  oAtmo.sh[2] = vec4f(sh2 * c1, 0.0);
  oAtmo.sh[3] = vec4f(sh3 * c1, 0.0);
  oAtmo.sunIllum = vec4f(sunE, 0.0);
  oAtmo.fogAmbient = vec4f(fogAmb / (wsum * 0.5), 0.0);
  oAtmo.horizon = vec4f(hor / max(1.0, f32(NU) * 2.0), 0.0);
  oAtmo.zenith = vec4f(skyViewSample(vec3f(0.0, 1.0, 0.0)) * F.sunColor.rgb, 0.0);
}

// ------------------------------------------------------------------ froxel volume
// Each thread integrates one froxel column front to back. Media: Rayleigh + Mie (+ haze) of the
// atmosphere plus the valley fog layer. Lighting: sun (transmittance LUT x terrain horizon shadow
// x cascades) with phase functions, multiple scattering (LUT) and sky ambient for the fog.

fn fogLayerTop(p: vec2f, t: f32) -> f32 {
  return F.fog.y + 45.0 * (vnoise2(p * (1.0 / 1700.0) + vec2f(t * 0.004, 0.0), 911u) - 0.5) * 2.0;
}
/** valley fog extinction (1/m) at a world point */
fn fogDensity(p: vec3f) -> f32 {
  let t = F.fog.w;
  let top = fogLayerTop(p.xz, t);
  let hrel = p.y - top;
  let layer = ss(35.0, -55.0, hrel);
  if (layer <= 0.0) { return 0.0; }
  let q = p * vec3f(1.0 / 260.0, 1.0 / 45.0, 1.0 / 260.0) + vec3f(t * 0.012, 0.0, t * 0.005);
  let n = vnoise3(q, 77u) * 0.6 + vnoise3(q * 2.7 + 3.1, 78u) * 0.4;
  let wisps = ss(0.25, 0.75, n);
  return F.fog.x * layer * mix(0.25, 1.0, wisps);
}
/** low ground haze (aerosols concentrated in the valleys), extinction 1/m */
fn hazeDensity(p: vec3f) -> f32 {
  return F.fog.z * 0.00004 * exp(-max(p.y - 900.0, 0.0) / 450.0);
}

fn froxHorizon(p: vec3f) -> f32 {
  let e = max(abs(p.x), abs(p.z));
  let a = F.world.x - F.world.y * 2.0;
  let w = ss(a, a - 384.0, e);
  let far = textureSampleLevel(tHorizonFar, sClamp, ((p.xz + vec2f(F.world.z)) / F.world.w + 0.5) / F.world2.y, 0.0).r;
  if (w <= 0.0) { return far; }
  let det = textureSampleLevel(tHorizon, sClamp, ((p.xz + vec2f(F.world.x)) / F.world.y + 0.5) / F.world2.x, 0.0).r;
  return mix(far, det, w);
}
fn froxCascade(p: vec3f, viewDepth: f32) -> f32 {
  let nc = i32(F.shadowInfo.x);
  for (var i = 0; i < 4; i++) {
    if (i < nc && viewDepth < F.splits[i]) {
      let s = F.shadowVP[i] * vec4f(p, 1.0);
      let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
      if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 1.0; }
      return textureSampleCompareLevel(tShadow, sShadow, uv, i, s.z);
    }
  }
  return 1.0;
}

@compute @workgroup_size(8, 8)
fn froxel_main(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(oFroxScat);
  if (id.x >= dims.x || id.y >= dims.y) { return; }
  let Z = i32(dims.z);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dims.xy);
  // view ray through the froxel column
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rdv = normalize(F.camFwd.xyz + F.camRight.xyz * ndc.x * F.camRight.w + F.camUp.xyz * ndc.y * F.camUp.w);
  let cosF = dot(rdv, F.camFwd.xyz);
  let ro = F.camPos.xyz;
  let sun = F.sunDir.xyz;
  let c = dot(rdv, sun);
  let pR = phaseRayleigh(c); let pM = phaseMie(c);
  let pFog = mix(phaseHG(c, 0.75), 1.0 / (4.0 * PI), 0.35);
  let fogAmb = oAtmo.fogAmbient.rgb;
  var T = vec3f(1.0); var L = vec3f(0.0);
  var Tf = 1.0; var Lf = vec3f(0.0); // fog-only (applied to the sky)
  var dPrev = 0.0;
  let nearD = F.froxel.x;
  let jit = ign(vec2f(id.xy) + F.camPos.w * 7.0) * 0.0;
  for (var k = 0; k < Z; k++) {
    let dEnd = nearD * exp(F.froxel.z * f32(k) / f32(Z));
    let tA = dPrev / cosF; let tB = dEnd / cosF;
    let seg = tB - tA;
    // atmosphere at the segment midpoint
    let pm = ro + rdv * (tA + seg * (0.5 + jit));
    let pp = planetPos(pm); let pr = length(pp); let up = pp / pr;
    let mu = dot(up, sun);
    let m = medium(pr - R_GROUND, hazeScale());
    let Ts = sampleTransmittance(tTransmit, sClamp, pr, mu);
    let ms = sampleMS(tMS, sClamp, pr, mu);
    // fog + haze: 3 sub-samples along the segment (the fog layer is thin)
    var fogE = 0.0; var vis = 0.0;
    for (var s = 0; s < 3; s++) {
      let ps = ro + rdv * (tA + seg * (f32(s) + 0.5) / 3.0);
      fogE += fogDensity(ps) + hazeDensity(ps);
    }
    fogE /= 3.0;
    vis = froxHorizon(pm);
    if (vis > 0.0 && dEnd < F.splits[3] * 1.2) { vis *= froxCascade(pm, dEnd); }
    let sunL = F.sunColor.rgb * Ts * vis;
    // media in 1/m (atmosphere tables are 1/km)
    let sR = m.rayS * 1e-3; let sM = m.mieS * 1e-3; let eA = m.ext * 1e-3;
    let Sat = sunL * (sR * pR + vec3f(sM * pM)) + ms * F.sunColor.rgb * (m.scat * 1e-3);
    let Sfog = fogE * (sunL * pFog + fogAmb * 0.9 + F.sunColor.rgb * Ts * 0.03);
    let ext = eA + vec3f(fogE);
    let stepT = exp(-ext * seg);
    let S = Sat + Sfog;
    L += T * (S - S * stepT) / max(ext, vec3f(1e-9));
    T *= stepT;
    // fog only
    let stepF = exp(-fogE * seg);
    Lf += Tf * (Sfog - Sfog * stepF) / max(fogE, 1e-9);
    Tf *= stepF;
    textureStore(oFroxScat, vec3u(id.xy, u32(k)), vec4f(L, 1.0));
    textureStore(oFroxTrans, vec3u(id.xy, u32(k)), vec4f(T, 1.0));
    dPrev = dEnd;
  }
  textureStore(oSkyFog, id.xy, vec4f(Lf, Tf));
}
