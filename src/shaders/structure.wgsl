// ---------------------------------------------------------------------------------------------
// structure.wgsl — the buron, dry-stone walls and debris (static world-space mesh).
// Materials: 0 volcanic stone, 1 weathered wood, 2 lauze (roof slab), 3 rubble core.
// ---------------------------------------------------------------------------------------------
#include scene

struct VIn { @location(0) pos: vec3f, @location(1) nrm: vec4f, @location(2) uv: vec2f, @location(3) misc: vec4f };
struct VO { @builtin(position) cp: vec4f, @location(0) wp: vec3f, @location(1) n: vec3f, @location(2) @interpolate(flat) mat: vec4f };

@group(1) @binding(0) var<uniform> SV: vec4u;   // x = view (0 camera, 1+ cascade)

@vertex
fn vs(v: VIn) -> VO {
  var o: VO;
  o.wp = v.pos;
  o.n = v.nrm.xyz;
  o.mat = vec4f(round(v.misc.x * 3.0), v.misc.y, v.misc.z, 0.0);
  if (SV.x == 0u) { o.cp = F.viewProj * vec4f(v.pos, 1.0); }
  else { o.cp = F.shadowVP[SV.x - 1u] * vec4f(v.pos, 1.0); }
  return o;
}

fn tri3(p: vec3f, n: vec3f, s: f32) -> vec4f {
  var w = pow(abs(n), vec3f(4.0)); w /= (w.x + w.y + w.z);
  return textureSample(tNoise, sRepeat, p.zy * s) * w.x + textureSample(tNoise, sRepeat, p.xz * s + 0.3) * w.y + textureSample(tNoise, sRepeat, p.xy * s + 0.6) * w.z;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
  let p = i.wp;
  let n = normalize(i.n);
  let mat = i32(i.mat.x + 0.5);
  let r = i.mat.y;
  let A = tri3(p, n, 1.7);
  let B = tri3(p, n, 6.1);
  let C = tri3(p, n, 0.35);
  let grain = textureSample(tNoise, sRepeat, vec2f(dot(p.xz, vec2f(0.7, 0.7)) * 0.2, p.y * 4.0 + dot(p.xz, vec2f(-0.7, 0.7)) * 4.0)).b;
  let ground = terrainHeight(p.xz);
  let above = p.y - ground;
  var alb: vec3f;
  var rough = 0.85;
  if (mat == 0 || mat == 2) {
    // volcanic stones: dark basalt, grey-brown trachyandesite, the odd reddish scoria
    var base = mix(vec3f(0.085, 0.085, 0.082), vec3f(0.17, 0.15, 0.125), ss(0.25, 0.75, r));
    base = mix(base, vec3f(0.19, 0.11, 0.075), ss(0.9, 0.97, r));
    if (mat == 2) { base = vec3f(0.17, 0.17, 0.16) * (0.8 + 0.4 * r); }
    alb = base * (0.65 + 0.55 * A.b) * (0.85 + 0.3 * B.b);
    // lichens on weathered faces
    let lich = ss(0.6, 0.75, B.a * 0.6 + C.b * 0.5) * (0.5 + 0.5 * sat(n.y + 0.6));
    alb = mix(alb, vec3f(0.36, 0.37, 0.31), lich * 0.6);
    alb = mix(alb, vec3f(0.42, 0.25, 0.08), ss(0.86, 0.93, B.a) * 0.4);
    // moss on top faces and near the ground, more on the roof slabs
    let moss = ss(0.35, 0.9, n.y) * ss(0.4, 0.65, A.a + select(0.0, 0.15, mat == 2)) + ss(0.6, 0.0, above) * ss(0.3, 0.6, C.a) * 0.6;
    alb = mix(alb, vec3f(0.06, 0.10, 0.03) * (0.7 + 0.5 * B.b), sat(moss) * 0.8);
    // damp dark base
    alb *= mix(0.6, 1.0, ss(0.0, 0.5, above));
    rough = 0.8;
  } else if (mat == 1) {
    // grey, cracked old wood
    alb = vec3f(0.22, 0.20, 0.17) * (0.6 + 0.6 * grain) * (0.8 + 0.3 * A.b);
    alb = mix(alb, vec3f(0.08, 0.07, 0.05), ss(0.6, 0.8, B.a) * 0.6);
  } else {
    alb = vec3f(0.06, 0.055, 0.05) * (0.7 + 0.5 * A.b);
  }
  let V = normalize(F.camPos.xyz - p);
  let L = F.sunDir.xyz;
  let vis = sunVisibility(p, n, viewDepthOf(p), ign(i.cp.xy));
  let E = sunIlluminance(p) * vis;
  let ao = i.mat.z * mix(0.7, 1.0, ss(0.0, 1.0, above));
  let bn = normalize(n + (A.rgb - 0.5) * 0.35);
  var c = alb / PI * (E * sat(dot(bn, L)) + skyIrradiance(bn) * ao);
  c += E * ggxSpec(bn, V, L, rough, 0.035);
  c = applyAtmosphere(c, p, i.cp.xy);
  return vec4f(c, 1.0);
}
