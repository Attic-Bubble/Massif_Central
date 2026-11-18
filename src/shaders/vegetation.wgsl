// ---------------------------------------------------------------------------------------------
// vegetation.wgsl — trees (bark + foliage cards), rocks, deadwood and octahedral impostors.
// Instances come from the GPU-culled visible lists (veg_cull.wgsl). Heights are sampled from the
// terrain so every trunk, log and rock sits exactly on the rendered ground.
// ---------------------------------------------------------------------------------------------
#include scene

struct Inst { x: f32, z: f32, scale: f32, packed: u32 };
struct Model { radius: f32, height: f32, kind: f32, maxDist: f32 };
struct Draw { base: u32, model: u32, lod: u32, view: u32 };

@group(1) @binding(0) var<storage, read> inst: array<Inst>;
@group(1) @binding(1) var<storage, read> models: array<Model>;
@group(1) @binding(2) var<storage, read> visible: array<u32>;
@group(1) @binding(3) var<uniform> D: Draw;
@group(1) @binding(4) var tLeaf: texture_2d_array<f32>;
@group(1) @binding(5) var tImpA: texture_2d_array<f32>;
@group(1) @binding(6) var tImpN: texture_2d_array<f32>;

const IMP_N = 8.0;
override ALPHA_CUT: f32 = 0.02;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec4f,   // xyz normal, w flex
  @location(2) uv: vec2f,
  @location(3) misc: vec4f,  // material, phase, rand, layer/255
};
struct VO {
  @builtin(position) cp: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) info: vec4f,   // species, tint, fade (signed: <0 inverted), layer
  @location(4) misc: vec3f,                      // flex, rand, local height fraction
  @location(5) @interpolate(flat) root: vec4f,   // instance root xyz, model height scaled
};

struct InstInfo { root: vec3f, rot: f32, sh: f32, sw: f32, tint: f32, model: u32, fade: f32, extra: f32 };
fn instInfo(ii: u32) -> InstInfo {
  let e = visible[D.base + ii];
  let idx = e & 0x3fffffu;
  let fb = e >> 22u;
  var o: InstInfo;
  let it = inst[idx];
  o.model = it.packed & 255u;
  o.rot = f32((it.packed >> 8u) & 255u) / 255.0 * TAU;
  o.tint = f32((it.packed >> 16u) & 255u) / 255.0;
  o.extra = f32((it.packed >> 24u) & 255u) / 255.0;
  let md = models[o.model];
  let hs = hash1(it.x * 0.37 + it.z * 1.13);
  o.sh = it.scale * (0.9 + 0.2 * hs);
  o.sw = it.scale * (0.86 + 0.28 * hash1(it.z * 0.71 - it.x * 0.29));
  var sink = 0.08 * o.sw;
  if (md.kind > 0.5 && md.kind < 1.5) { sink = o.extra * md.height * it.scale; }   // rocks bed into the ground
  o.root = vec3f(it.x, terrainHeight(vec2f(it.x, it.z)) - sink, it.z);
  let f = f32(fb & 511u) / 511.0;
  o.fade = select(f, -max(f, 1e-3), (fb & 512u) != 0u);
  return o;
}

fn windSway(root: vec3f, local: vec3f, flex: f32, phase: f32, height: f32, leaf: bool) -> vec3f {
  let t = F.camPos.w;
  let wd = vec2f(F.wind.x, F.wind.y);
  let s = F.wind.z;
  let gust = 0.55 + 0.45 * sin(t * 0.43 + root.x * 0.012 + root.z * 0.009) * sin(t * 0.13 + root.z * 0.006 + 1.3);
  let sway = flex * flex * s * gust * height * 0.018 * (0.8 + 0.4 * sin(t * (0.9 + 0.1 * phase) + phase * 6.28));
  var o = vec3f(wd.x * sway, 0.0, wd.y * sway);
  // branch bobbing
  let bob = flex * s * 0.06 * sin(t * 2.1 + phase * 23.0 + root.x * 0.1);
  o += vec3f(-wd.y * bob, bob * 0.5, wd.x * bob);
  if (leaf) {
    let fl = flex * s * 0.035 * sin(t * 7.0 + phase * 61.0 + local.y * 3.0);
    o += vec3f(fl, fl * 0.6, -fl);
  }
  return o;
}

@vertex
fn vs_mesh(v: VIn, @builtin(instance_index) ii: u32) -> VO {
  let I = instInfo(ii);
  let md = models[I.model];
  let c = cos(I.rot); let s = sin(I.rot);
  var lp = v.pos * vec3f(I.sw, I.sh, I.sw);
  lp = vec3f(c * lp.x - s * lp.z, lp.y, s * lp.x + c * lp.z);
  let n0 = v.nrm.xyz;
  let n = vec3f(c * n0.x - s * n0.z, n0.y, s * n0.x + c * n0.z);
  var wp = I.root + lp;
  let mat = u32(round(v.misc.x * 3.0));
  if (md.kind < 0.5) { wp += windSway(I.root, lp, v.nrm.w, v.misc.y, md.height * I.sh, mat == 1u); }
  var o: VO;
  o.wp = wp;
  o.n = n;
  o.uv = v.uv * vec2f(4.0, 64.0);
  o.info = vec4f(f32(I.model / 3u), I.tint, I.fade, round(v.misc.w * 255.0));
  o.misc = vec3f(v.nrm.w, v.misc.z, v.pos.y / max(md.height, 0.1));
  o.root = vec4f(I.root, md.height * I.sh);
  if (D.view == 0u) { o.cp = F.viewProj * vec4f(wp, 1.0); }
  else { o.cp = F.shadowVP[D.view - 1u] * vec4f(wp, 1.0); }
  return o;
}

// ------------------------------------------------------------------ colours
fn leafColor(sp: i32, stage0: f32, rnd: f32) -> vec3f {
  let stage = sat(stage0 + (rnd - 0.5) * 0.35);
  if (sp == 0) {
    // beech: yellow-green -> gold -> copper -> brown
    var c = mix(vec3f(0.13, 0.17, 0.04), vec3f(0.40, 0.30, 0.05), ss(0.05, 0.4, stage));
    c = mix(c, vec3f(0.42, 0.17, 0.035), ss(0.4, 0.75, stage));
    c = mix(c, vec3f(0.24, 0.11, 0.045), ss(0.8, 1.0, stage));
    return c;
  }
  if (sp == 4) { return mix(vec3f(0.17, 0.2, 0.05), vec3f(0.5, 0.4, 0.06), ss(0.1, 0.6, stage)); }        // birch
  if (sp == 5) { return mix(vec3f(0.045, 0.085, 0.03), vec3f(0.09, 0.11, 0.035), stage * 0.6); }          // alder
  if (sp == 1) { return mix(vec3f(0.028, 0.055, 0.028), vec3f(0.04, 0.07, 0.04), rnd); }                  // fir
  if (sp == 2) { return mix(vec3f(0.03, 0.05, 0.03), vec3f(0.04, 0.062, 0.035), rnd); }                    // spruce
  return mix(vec3f(0.055, 0.08, 0.045), vec3f(0.075, 0.09, 0.05), rnd);                                    // pine
}

fn barkColor(sp: i32, uv: vec2f, hf: f32, wp: vec3f, n: vec3f) -> vec3f {
  let a = textureSample(tNoise, sRepeat, vec2f(uv.x * 0.5, uv.y * 0.35)).b;
  let b = textureSample(tNoise, sRepeat, vec2f(uv.x * 1.7, uv.y * 1.3) + 0.3).a;
  let c = textureSample(tNoise, sRepeat, vec2f(uv.x * 0.37, uv.y * 0.08) + 0.6).b;
  var col: vec3f;
  if (sp == 0) {
    col = vec3f(0.30, 0.30, 0.28) * (0.85 + 0.3 * a);
    col = mix(col, vec3f(0.16, 0.18, 0.12), ss(0.55, 0.75, c) * 0.6);   // algae / lichen
    col = mix(col, vec3f(0.4, 0.42, 0.36), ss(0.7, 0.85, b) * 0.4);
  } else if (sp == 1) {
    col = vec3f(0.24, 0.23, 0.21) * (0.7 + 0.5 * b);
  } else if (sp == 2) {
    col = vec3f(0.22, 0.14, 0.09) * (0.65 + 0.5 * b);
  } else if (sp == 3) {
    let upper = ss(0.45, 0.65, hf + (a - 0.5) * 0.2);
    col = mix(vec3f(0.14, 0.10, 0.075) * (0.6 + 0.6 * b), vec3f(0.46, 0.22, 0.10) * (0.8 + 0.3 * a), upper);
  } else if (sp == 4) {
    col = vec3f(0.62, 0.60, 0.56);
    let len = abs(fract(uv.y * 3.1 + a * 0.4) - 0.5);
    let dash = ss(0.05, 0.0, len) * ss(0.4, 0.7, b);
    col = mix(col, vec3f(0.06, 0.05, 0.05), dash);
    col = mix(col, vec3f(0.08, 0.07, 0.06), ss(0.15, 0.0, hf) * ss(0.3, 0.6, b + 0.3));
  } else {
    col = vec3f(0.14, 0.13, 0.12) * (0.7 + 0.5 * b);
  }
  // moss on the lower, north-facing trunk
  let moss = ss(0.18, 0.02, hf) * ss(-0.2, 0.6, -n.z + n.y * 0.5) * ss(0.35, 0.6, a);
  col = mix(col, vec3f(0.07, 0.12, 0.035), moss * 0.85);
  return col;
}

fn lodDither(fade: f32, fc: vec2f) {
  let r = ign(fc);
  if (fade >= 0.0) { if (r > fade) { discard; } }
  else { if (r <= -fade) { discard; } }
}

fn shade(alb: vec3f, n: vec3f, p: vec3f, fc: vec2f, trans: f32, ao: f32, rough: f32) -> vec3f {
  let V = normalize(F.camPos.xyz - p);
  let L = F.sunDir.xyz;
  let vis = sunVisibility(p, n, viewDepthOf(p), ign(fc + 0.5));
  let E = sunIlluminance(p) * vis;
  let ndl = dot(n, L);
  var c = alb / PI * (E * sat(ndl) + skyIrradiance(n) * ao);
  // thin-leaf translucency (back-lit foliage glows in the low morning sun)
  if (trans > 0.0) {
    let back = pow(sat(dot(-V, L)), 3.0) * 1.6 + 0.35;
    c += alb * vec3f(1.2, 1.1, 0.55) / PI * E * sat(-ndl * 0.7 + 0.35) * back * trans;
  }
  c += E * ggxSpec(n, V, L, rough, 0.03) * 0.6;
  return c;
}

struct FOut { @location(0) c: vec4f };

@fragment
fn fs_bark(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  lodDither(i.info.z, i.cp.xy);
  let sp = i32(i.info.x + 0.5);
  var alb: vec3f;
  var rough = 0.85;
  let md = models[D.model];
  if (md.kind > 0.5 && md.kind < 1.5) {
    // basalt block: dark, with lichen and moss on top
    let t = textureSample(tNoise, sRepeat, i.wp.xz * 0.37 + i.wp.y * 0.21);
    let t2 = textureSample(tNoise, sRepeat, i.wp.zy * 1.3 + 0.4);
    alb = mix(vec3f(0.11, 0.105, 0.10), vec3f(0.2, 0.19, 0.17), t.b) * (0.75 + 0.5 * t2.b);
    alb = mix(alb, vec3f(0.30, 0.31, 0.26), ss(0.62, 0.78, t2.a) * 0.6);
    alb = mix(alb, vec3f(0.06, 0.11, 0.035), ss(0.4, 0.9, i.n.y) * ss(0.3, 0.6, t.a) * 0.8);
    rough = 0.7;
  } else if (md.kind > 1.5) {
    let t = textureSample(tNoise, sRepeat, vec2f(i.uv.x * 0.6, i.uv.y * 0.5));
    alb = vec3f(0.16, 0.13, 0.10) * (0.7 + 0.6 * t.b);
    alb = mix(alb, vec3f(0.07, 0.12, 0.035), ss(0.2, 0.8, i.n.y) * ss(0.35, 0.6, t.a));
  } else {
    alb = barkColor(sp, i.uv, i.misc.z, i.wp, i.n);
  }
  var n = normalize(i.n);
  let ao = mix(0.45, 1.0, sat(i.misc.z * 1.5 + 0.2));
  var c = shade(alb, n, i.wp, i.cp.xy, 0.0, ao, rough);
  c = applyAtmosphere(c, i.wp, i.cp.xy);
  return vec4f(c, 1.0);
}

struct LeafOut { @location(0) c: vec4f };

@fragment
fn fs_leaf(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  let t = textureSample(tLeaf, sRepeat, vec2f(i.uv.x, 1.0 - i.uv.y), i32(i.info.w));
  // sharpen coverage so alpha-to-coverage gives crisp leaf edges
  let a = sat((t.a - 0.35) / max(fwidth(t.a), 1e-4) * 0.5 + 0.5);
  if (a < ALPHA_CUT) { discard; }
  lodDither(i.info.z, i.cp.xy);
  let sp = i32(i.info.x + 0.5);
  var alb = leafColor(sp, i.info.y, t.g) * (0.6 + 0.5 * t.r);
  alb = mix(vec3f(0.12, 0.09, 0.06) * t.r, alb, t.b);   // twig vs blade
  var n = normalize(i.n);
  if (!ff) { n = normalize(n * 0.6 - normalize(F.camPos.xyz - i.wp) * 0.4); }
  let ao = mix(0.35, 1.0, sat(i.misc.x * 0.9 + 0.15));
  let trans = select(0.55, 0.9, sp == 0 || sp == 4 || sp == 5);
  var c = shade(alb, n, i.wp, i.cp.xy, trans, ao, 0.6);
  c = applyAtmosphere(c, i.wp, i.cp.xy);
  return vec4f(c, a);
}

// shadow pass: depth only, leaves alpha-tested
@fragment
fn fs_leaf_shadow(i: VO) {
  let t = textureSampleLevel(tLeaf, sRepeat, vec2f(i.uv.x, 1.0 - i.uv.y), i32(i.info.w), 1.0);
  if (t.a < 0.5) { discard; }
}

// ------------------------------------------------------------------ impostors (hemi-octahedral, 8x8 frames)
fn hemiOctEncode(d: vec3f) -> vec2f {
  let p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z));
  return vec2f(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}
fn hemiOctDecode(uv: vec2f) -> vec3f {
  let e = uv * 2.0 - 1.0;
  let p = vec2f(e.x + e.y, e.x - e.y) * 0.5;
  return normalize(vec3f(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}

struct IO {
  @builtin(position) cp: vec4f,
  @location(0) wp: vec3f,
  @location(1) uv: vec2f,          // atlas uv
  @location(2) @interpolate(flat) info: vec4f,  // species, tint, fade, model
  @location(3) @interpolate(flat) basis: vec4f, // rot cos/sin, unused
  @location(4) @interpolate(flat) root: vec4f,
};

@vertex
fn vs_impostor(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> IO {
  let I = instInfo(ii);
  let md = models[I.model];
  let q = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u));
  let R = md.radius * I.sw;
  let Hh = md.height * I.sh;
  let size = max(R, Hh * 0.5) * 1.08;
  let center = I.root + vec3f(0.0, Hh * 0.5, 0.0);
  // view direction (camera or sun) in the tree's local frame
  var eye: vec3f;
  if (D.view == 0u) { eye = normalize(F.camPos.xyz - center); } else { eye = F.sunDir.xyz; }
  let c = cos(-I.rot); let s = sin(-I.rot);
  var dl = vec3f(c * eye.x - s * eye.z, eye.y, s * eye.x + c * eye.z);
  dl.y = max(dl.y, 0.0);
  dl = normalize(dl + vec3f(0.0, 1e-4, 0.0));
  // nearest frame
  let g = hemiOctEncode(dl) * IMP_N;
  let fr = clamp(floor(g), vec2f(0.0), vec2f(IMP_N - 1.0));
  let fdir = hemiOctDecode((fr + 0.5) / IMP_N);
  // billboard basis from the frame direction (matches the bake camera), rotated back to world
  let fw = vec3f(c * fdir.x + s * fdir.z, fdir.y, -s * fdir.x + c * fdir.z);
  var right = normalize(cross(vec3f(0.0, 1.0, 0.0), fw));
  if (abs(fw.y) > 0.999) { right = vec3f(cos(I.rot), 0.0, sin(I.rot)); }
  let up = cross(fw, right);
  let lp = (q * 2.0 - 1.0) * size;
  var wp = center + right * lp.x + up * lp.y;
  // slight sway of the whole silhouette
  let sw = windSway(I.root, vec3f(0.0), sat(q.y), I.tint, Hh, false) * 0.5;
  wp += sw * q.y;
  var o: IO;
  o.wp = wp;
  o.uv = (fr + vec2f(q.x, 1.0 - q.y)) / IMP_N;
  o.info = vec4f(f32(I.model / 3u), I.tint, I.fade, f32(I.model));
  o.basis = vec4f(cos(I.rot), sin(I.rot), 0.0, 0.0);
  o.root = vec4f(I.root, Hh);
  if (D.view == 0u) { o.cp = F.viewProj * vec4f(wp, 1.0); }
  else { o.cp = F.shadowVP[D.view - 1u] * vec4f(wp, 1.0); }
  return o;
}

@fragment
fn fs_impostor(i: IO) -> @location(0) vec4f {
  let layer = i32(i.info.w + 0.5);
  let A = textureSample(tImpA, sClamp, i.uv, layer);   // r shade, g leaf random, b leafness, a coverage
  let a = sat((A.a - 0.4) / max(fwidth(A.a), 1e-4) * 0.5 + 0.5);
  if (a < ALPHA_CUT) { discard; }
  lodDither(i.info.z, i.cp.xy);
  let N4 = textureSample(tImpN, sClamp, i.uv, layer);   // rg oct normal (local), b height fraction, a ao
  let nl = octDecode(N4.xy);
  let c = i.basis.x; let s = i.basis.y;
  let n = normalize(vec3f(c * nl.x - s * nl.z, nl.y, s * nl.x + c * nl.z));
  let sp = i32(i.info.x + 0.5);
  var alb = leafColor(sp, i.info.y, A.g) * (0.6 + 0.5 * A.r);
  let bark = barkColor(sp, vec2f(0.3, N4.b * 10.0), N4.b, i.wp, n) * 0.8;
  alb = mix(bark, alb, A.b);
  let trans = select(0.5, 0.85, sp == 0 || sp == 4 || sp == 5) * A.b;
  // impostor pixels sit on a flat card: offset the lighting position back towards the crown
  let p = vec3f(i.wp.x, i.root.y + N4.b * i.root.w, i.wp.z);
  var col = shade(alb, n, p, i.cp.xy, trans, mix(0.3, 1.0, N4.a), 0.65);
  col = applyAtmosphere(col, i.wp, i.cp.xy);
  return vec4f(col, a);
}

@fragment
fn fs_impostor_shadow(i: IO) {
  let A = textureSampleLevel(tImpA, sClamp, i.uv, i32(i.info.w + 0.5), 0.0);
  if (A.a < 0.5) { discard; }
}

// ------------------------------------------------------------------ impostor bake (no instancing)
struct BakeU { vp: mat4x4f, dir: vec4f, height: vec4f };
@group(2) @binding(0) var<uniform> B: BakeU;
struct BO {
  @builtin(position) cp: vec4f,
  @location(0) n: vec3f,
  @location(1) uv: vec2f,
  @location(2) misc: vec4f,   // material, rand, height fraction, layer
  @location(3) flex: f32,
};
@vertex
fn vs_bake(v: VIn) -> BO {
  var o: BO;
  o.cp = B.vp * vec4f(v.pos, 1.0);
  o.n = v.nrm.xyz;
  o.uv = v.uv * vec2f(4.0, 64.0);
  o.misc = vec4f(round(v.misc.x * 3.0), v.misc.z, v.pos.y / B.height.x, round(v.misc.w * 255.0));
  o.flex = v.nrm.w;
  return o;
}
struct BakeOut { @location(0) a: vec4f, @location(1) n: vec4f };
@fragment
fn fs_bake(i: BO, @builtin(front_facing) ff: bool) -> BakeOut {
  var o: BakeOut;
  var n = normalize(i.n);
  if (i.misc.x > 0.5) {
    let t = textureSampleLevel(tLeaf, sRepeat, vec2f(i.uv.x, 1.0 - i.uv.y), i32(i.misc.w), 0.0);
    if (t.a < 0.5) { discard; }
    if (!ff) { n = -n * 0.3 + n * 0.7; }
    o.a = vec4f(t.r, t.g, t.b, 1.0);
  } else {
    o.a = vec4f(0.8, 0.5, 0.0, 1.0);
  }
  let ao = mix(0.35, 1.0, sat(i.flex * 0.9 + 0.15));
  o.n = vec4f(octEncode(normalize(n)), sat(i.misc.z), ao);
  return o;
}
