// ---------------------------------------------------------------------------------------------
// terrain_attr.wgsl — derived terrain textures (compute)
//  attr_main    : rgba8 = oct normal (rg), rock exposure (b), openness / sky visibility (a)
//  horizon_main : sun visibility by marching the heightfield towards the sun (soft terrain shadows)
// ---------------------------------------------------------------------------------------------
#include common

struct AU {
  size: u32, pad0: u32, spacing: f32, pad1: f32,
  sunDir: vec4f,
  outSize: u32, pad2: u32, maxDist: f32, region: f32,     // region: half extent of the output grid
  detailHalf: f32, detailSpacing: f32, detailSize: f32, farHalf: f32,
  farSpacing: f32, farSize: f32, pad3: f32, pad4: f32,
};
@group(0) @binding(0) var<uniform> U: AU;
@group(0) @binding(1) var tH: texture_2d<f32>;
@group(0) @binding(2) var oAttr: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var tHD: texture_2d<f32>;
@group(0) @binding(4) var tHF: texture_2d<f32>;

fn hl(i: vec2i) -> f32 { let n = i32(U.size) - 1; return textureLoad(tH, clamp(i, vec2i(0), vec2i(n)), 0).r; }

@compute @workgroup_size(8, 8)
fn attr_main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= U.size || id.y >= U.size) { return; }
  let i = vec2i(id.xy);
  let s = U.spacing;
  // Sobel normal
  let a = hl(i + vec2i(-1, -1)); let b = hl(i + vec2i(0, -1)); let c = hl(i + vec2i(1, -1));
  let d = hl(i + vec2i(-1, 0)); let h = hl(i); let f = hl(i + vec2i(1, 0));
  let g = hl(i + vec2i(-1, 1)); let k = hl(i + vec2i(0, 1)); let l = hl(i + vec2i(1, 1));
  let dx = ((c + 2.0 * f + l) - (a + 2.0 * d + g)) / (8.0 * s);
  let dz = ((g + 2.0 * k + l) - (a + 2.0 * b + c)) / (8.0 * s);
  let n = normalize(vec3f(-dx, 1.0, -dz));
  // slope and curvature at a coarser scale (rock exposure follows the larger landform)
  let r3 = max(1, i32(round(6.0 / s)));
  let hx = (hl(i + vec2i(r3, 0)) - hl(i - vec2i(r3, 0))) / (2.0 * f32(r3) * s);
  let hz = (hl(i + vec2i(0, r3)) - hl(i - vec2i(0, r3))) / (2.0 * f32(r3) * s);
  let tanS = sqrt(hx * hx + hz * hz);
  var ring = 0.0;
  for (var q = 0; q < 8; q++) {
    let an = f32(q) * 0.785398;
    ring += hl(i + vec2i(i32(round(cos(an) * f32(r3) * 1.5)), i32(round(sin(an) * f32(r3) * 1.5))));
  }
  let curv = h - ring / 8.0;  // > 0 convex
  let rock = sat(ss(0.85, 1.3, tanS) + ss(0.4, 1.8, curv) * ss(0.6, 0.9, tanS) * 0.6);
  // openness: average elevation angle of the horizon at three radii (8 directions)
  var occ = 0.0;
  for (var q = 0; q < 8; q++) {
    let an = f32(q) * 0.785398 + 0.39;
    let dv = vec2f(cos(an), sin(an));
    var m = 0.0;
    for (var rr = 0; rr < 3; rr++) {
      let rad = f32(select(select(4, 14, rr == 1), 40, rr == 2)) * max(1.0, 2.0 / s);
      let hh = hl(i + vec2i(round(dv * rad)));
      m = max(m, (hh - h) / (rad * s));
    }
    occ += atan(m) / 1.5708;
  }
  let open = sat(1.0 - occ / 8.0 * 1.6);
  textureStore(oAttr, id.xy, vec4f(octEncode(n), rock, open));
}

// ---- horizon (sun visibility)
fn bil(t: texture_2d<f32>, n: i32, origin: f32, spacing: f32, p: vec2f) -> f32 {
  let gg = (p - vec2f(origin)) / spacing; let gf = floor(gg); let ii = vec2i(gf); let fr = gg - gf;
  let m = vec2i(n - 1);
  let a = textureLoad(t, clamp(ii, vec2i(0), m), 0).r; let b = textureLoad(t, clamp(ii + vec2i(1, 0), vec2i(0), m), 0).r;
  let c = textureLoad(t, clamp(ii + vec2i(0, 1), vec2i(0), m), 0).r; let d = textureLoad(t, clamp(ii + vec2i(1, 1), vec2i(0), m), 0).r;
  return a + (b - a) * fr.x + (c - a) * fr.y + (a - b - c + d) * fr.x * fr.y;
}
fn terrainH(p: vec2f) -> f32 {
  let e = max(abs(p.x), abs(p.y));
  let a0 = U.detailHalf - U.detailSpacing * 2.0;
  let w = ss(a0, a0 - 384.0, e);
  let hf = bil(tHF, i32(U.farSize), -U.farHalf, U.farSpacing, p);
  if (w <= 0.0) { return hf; }
  return mix(hf, bil(tHD, i32(U.detailSize), -U.detailHalf, U.detailSpacing, p), w);
}

@compute @workgroup_size(8, 8)
fn horizon_main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= U.outSize || id.y >= U.outSize) { return; }
  // texel centre in world space (matches the uv mapping used when sampling)
  let uv = (vec2f(id.xy) + 0.5) / f32(U.outSize);
  let p = (uv * 2.0 - 1.0) * U.region;
  let sun = U.sunDir.xyz;
  if (sun.y <= -0.05) { textureStore(oAttr, id.xy, vec4f(0.0)); return; }
  let hor = max(length(sun.xz), 1e-4);
  let dir = sun.xz / hor;
  let tanE = sun.y / hor;
  let h0 = terrainH(p) + 0.6;
  var res = 1.0;
  var t = U.region * 2.0 / f32(U.outSize);
  let k = 34.0; // penumbra sharpness
  for (var i = 0; i < 140; i++) {
    if (t > U.maxDist) { break; }
    let q = p + dir * t;
    let ht = terrainH(q);
    let ray = h0 + t * tanE;
    res = min(res, k * (ray - ht) / t);
    if (res < -0.2) { break; }
    t *= 1.055;
    t += 1.0;
  }
  // soften the low sun
  res = ss(-0.15, 1.0, res) * ss(-0.05, 0.03, sun.y);
  textureStore(oAttr, id.xy, vec4f(res, 0.0, 0.0, 1.0));
}
