// ---------------------------------------------------------------------------------------------
// sky.wgsl — sky dome (drawn where nothing else was): sky-view LUT, sun disk, fog in front of the sky,
// thin high cloud layer.
// ---------------------------------------------------------------------------------------------
#include scene

@group(1) @binding(0) var tSkyFog: texture_2d<f32>;
@group(1) @binding(1) var tSkyView: texture_2d<f32>;

struct VO { @builtin(position) cp: vec4f, @location(0) ndc: vec2f };

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VO {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.cp = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}

fn skyViewDir(rd: vec3f) -> vec3f {
  let r = R_GROUND + max(F.camPos.y, 1.0) * 1e-3;
  let vh = sqrt(max(r * r - R_GROUND * R_GROUND, 0.0));
  let beta = acos(clamp(vh / r, -1.0, 1.0));
  let zh = PI - beta;
  let vz = acos(clamp(rd.y, -1.0, 1.0));
  var v: f32;
  if (vz < zh) { let c = vz / zh; v = 0.5 * (1.0 - sqrt(max(0.0, 1.0 - c))); }
  else { let c = (vz - zh) / beta; v = 0.5 + 0.5 * sqrt(max(c, 0.0)); }
  let sAz = atan2(F.sunDir.z, F.sunDir.x);
  let az = fract((atan2(rd.z, rd.x) - sAz) / TAU);
  return textureSampleLevel(tSkyView, sClamp, vec2f(az, v), 0.0).rgb;
}

// high, thin cirrus / altocumulus veil
fn clouds(rd: vec3f, sunE: vec3f, sky: vec3f) -> vec4f {
  if (rd.y < 0.01) { return vec4f(0.0); }
  let t = 7000.0 / rd.y;
  let q = F.camPos.xz + rd.xz * t;
  let w = F.camPos.w * 2.0;
  let uv = q * (1.0 / 9000.0) + vec2f(w * 0.0001, w * 0.00004);
  var n = fbm2(uv * vec2f(1.0, 2.6), 5, 301u) * 0.5 + 0.5;
  n += 0.25 * (fbm2(uv * 7.0 + 3.0, 3, 307u));
  let cov = ss(0.56, 0.86, n) * ss(0.01, 0.12, rd.y) * 0.55;
  if (cov <= 0.0) { return vec4f(0.0); }
  let mu = dot(rd, F.sunDir.xyz);
  let lit = sunE * (0.06 + 0.5 * phaseHG(mu, 0.6)) * 1.3 + sky * 0.9;
  return vec4f(lit, cov);
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
  let fc = i.cp;
  let h = F.invViewProj * vec4f(i.ndc, 1e-6, 1.0);
  let rd = normalize(h.xyz / h.w - F.camPos.xyz);
  var L = skyViewDir(rd) * F.sunColor.rgb;
  // sun disk with limb darkening, attenuated by the atmosphere along the view ray
  let ro = vec3f(0.0, R_GROUND + max(F.camPos.y, 1.0) * 1e-3, 0.0);
  let Tv = sampleTransmittance(tTransmit, sClamp, ro.y, rd.y);
  let cosS = dot(rd, F.sunDir.xyz);
  let cosR = F.sunDir.w;
  if (cosS > cosR) {
    let x = sat((1.0 - cosS) / (1.0 - cosR));
    let limb = 1.0 - 0.6 * (1.0 - sqrt(max(0.0, 1.0 - x)));
    let solid = TAU * (1.0 - cosR);
    L += F.sunColor.rgb * Tv / solid * limb * ss(1.0, 0.9, x);
  }
  let sunE = F.sunColor.rgb * Tv;
  let cl = clouds(rd, sunE, atmo.zenith.rgb);
  L = mix(L, cl.rgb, cl.a);
  // valley fog and haze in front of the sky
  let fog = textureSampleLevel(tSkyFog, sClamp, fc.xy * F.screen.zw, 0.0);
  L = L * fog.a + fog.rgb;
  return vec4f(L, 1.0);
}
