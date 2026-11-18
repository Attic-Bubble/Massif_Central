// ---------------------------------------------------------------------------------------------
// common.wgsl — constants, hashes and noise shared by every shader.
// The integer hash matches src/core/rng.ts (pcg / hash2u) exactly.
// ---------------------------------------------------------------------------------------------
const PI = 3.14159265359;
const TAU = 6.28318530718;

fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn sat3(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
fn ss(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn remap01(x: f32, a: f32, b: f32) -> f32 { return sat((x - a) / (b - a)); }
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn sq(x: f32) -> f32 { return x * x; }

fn pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn hash2u(x: i32, y: i32, seed: u32) -> u32 { return pcg(pcg(bitcast<u32>(x)) + bitcast<u32>(y) * 0x27d4eb2du + seed); }
fn hash3u(x: i32, y: i32, z: i32, seed: u32) -> u32 { return pcg(hash2u(x, y, seed) + bitcast<u32>(z) * 0x165667b1u); }
fn u2f(h: u32) -> f32 { return f32(h >> 8u) * (1.0 / 16777216.0); }
fn hash2f(p: vec2i, seed: u32) -> f32 { return u2f(hash2u(p.x, p.y, seed)); }
fn hash22f(p: vec2i, seed: u32) -> vec2f { let h = hash2u(p.x, p.y, seed); return vec2f(u2f(h), u2f(pcg(h))); }
fn hash1(x: f32) -> f32 { return u2f(pcg(bitcast<u32>(x))); }
// interleaved gradient noise for dithering
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

// gradient set with exact components (deterministic across GPUs), selected arithmetically (no branches)
fn grad8(h: u32) -> vec2f {
  let a = h & 7u;
  let s = vec2f(select(1.0, -1.0, (a & 1u) != 0u), select(1.0, -1.0, (a & 2u) != 0u));
  // a < 4: diagonal (±0.7071, ±0.7071); a >= 4: axis-aligned, x or y by bit 1
  let diag = s * 0.70710678;
  let ax = select(vec2f(s.x, 0.0), vec2f(0.0, s.y), (a & 2u) != 0u);
  return select(diag, ax, a >= 4u);
}

// 2D gradient noise with analytic derivatives (quintic). Returns (value, d/dx, d/dy), value in ~[-0.75, 0.75].
fn gnoise2d(p: vec2f, seed: u32) -> vec3f {
  let ip = floor(p);
  let i = vec2i(ip);
  let f = p - ip;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga = grad8(hash2u(i.x, i.y, seed));
  let gb = grad8(hash2u(i.x + 1, i.y, seed));
  let gc = grad8(hash2u(i.x, i.y + 1, seed));
  let gd = grad8(hash2u(i.x + 1, i.y + 1, seed));
  let va = dot(ga, f);
  let vb = dot(gb, f - vec2f(1.0, 0.0));
  let vc = dot(gc, f - vec2f(0.0, 1.0));
  let vd = dot(gd, f - vec2f(1.0, 1.0));
  let k = va - vb - vc + vd;
  let v = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * k;
  let d = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) + du * (u.yx * k + vec2f(vb, vc) - va);
  return vec3f(v, d);
}
fn gnoise2(p: vec2f, seed: u32) -> f32 { return gnoise2d(p, seed).x; }

// 2D value noise in [0,1]
fn vnoise2(p: vec2f, seed: u32) -> f32 {
  let ip = floor(p); let i = vec2i(ip); let f = p - ip;
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash2f(i, seed); let b = hash2f(i + vec2i(1, 0), seed);
  let c = hash2f(i + vec2i(0, 1), seed); let d = hash2f(i + vec2i(1, 1), seed);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// fBm of gradient noise, value roughly in [-1,1]
fn fbm2(p0: vec2f, oct: i32, seed: u32) -> f32 {
  var p = p0; var a = 0.5; var s = 0.0; var n = 0.0;
  for (var i = 0; i < oct; i++) {
    s += a * gnoise2(p, seed + u32(i) * 101u);
    n += a; a *= 0.5;
    p = vec2f(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) + vec2f(13.7, 7.1);
  }
  return s / n * 1.4;
}

// 3D value noise in [0,1]
fn vnoise3(p: vec3f, seed: u32) -> f32 {
  let ip = floor(p); let i = vec3i(ip); let f = p - ip;
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = u2f(hash3u(i.x, i.y, i.z, seed));
  let n100 = u2f(hash3u(i.x + 1, i.y, i.z, seed));
  let n010 = u2f(hash3u(i.x, i.y + 1, i.z, seed));
  let n110 = u2f(hash3u(i.x + 1, i.y + 1, i.z, seed));
  let n001 = u2f(hash3u(i.x, i.y, i.z + 1, seed));
  let n101 = u2f(hash3u(i.x + 1, i.y, i.z + 1, seed));
  let n011 = u2f(hash3u(i.x, i.y + 1, i.z + 1, seed));
  let n111 = u2f(hash3u(i.x + 1, i.y + 1, i.z + 1, seed));
  return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y), mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

// octahedral normal encoding (unit vector <-> [0,1]^2)
fn octWrap(v: vec2f) -> vec2f { return (1.0 - abs(v.yx)) * select(vec2f(-1.0), vec2f(1.0), v >= vec2f(0.0)); }
fn octEncode(n0: vec3f) -> vec2f {
  var n = n0 / (abs(n0.x) + abs(n0.y) + abs(n0.z));
  var xy = n.xz;
  if (n.y < 0.0) { xy = octWrap(xy); }
  return xy * 0.5 + 0.5;
}
fn octDecode(e: vec2f) -> vec3f {
  let f = e * 2.0 - 1.0;
  var n = vec3f(f.x, 1.0 - abs(f.x) - abs(f.y), f.y);
  let t = sat(-n.y);
  n.x += select(t, -t, n.x >= 0.0);
  n.z += select(t, -t, n.z >= 0.0);
  return normalize(n);
}

fn rot2(a: f32) -> mat2x2f { let c = cos(a); let s = sin(a); return mat2x2f(c, s, -s, c); }
fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
