// ---------------------------------------------------------------------------------------------
// terrain_gen.wgsl — one-time heightmap generation (compute).
//  macro : volcano cone + summits + radial glacial valleys (smooth, evaluated on a coarse grid)
//  detail: bicubic macro + slope-aligned erosion gullies + lava-flow terraces + micro relief
//  attr  : normals / rockiness / openness from the final heightmap
// ---------------------------------------------------------------------------------------------
#include common

struct GenU {
  center: vec2f, nValleys: u32, nSummits: u32,
  outOrigin: vec2f, outSpacing: f32, outSize: u32,
  macroOrigin: vec2f, macroSpacing: f32, macroSize: u32,
  seed: u32, maxOct: u32, detail: f32, one: u32,
  rowOffset: u32, rows: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> U: GenU;
@group(0) @binding(1) var<storage, read> segs: array<vec4f>;
@group(0) @binding(2) var<storage, read> valleys: array<vec4u>;
@group(0) @binding(3) var<storage, read> vbox: array<vec4f>;
@group(0) @binding(4) var<storage, read> summits: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> outH: array<f32>;
@group(0) @binding(6) var<storage, read> macroH: array<f32>;
@group(0) @binding(7) var<storage, read> macroS: array<f32>;  // blurred macro (gully direction field)

fn smin(a: f32, b: f32, k: f32) -> f32 { let h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * 0.25; }
fn smax(a: f32, b: f32, k: f32) -> f32 { return -smin(-a, -b, k); }

fn profMain(u: f32) -> f32 {
  // glacial trough: flat floor, walls steepening to a shoulder, then a rounded upper slope
  let us = 0.42; let a = 0.56;
  if (u < us) { let t = u / us; return a * t * t * (1.6 - 0.6 * t); }
  let t = (u - us) / (1.0 - us);
  return a + (1.0 - a) * (1.0 - (1.0 - t) * (1.0 - t));
}
// fluvial ravine: narrow bottom, concave walls flattening smoothly into the surrounding slope
fn profTrib(u: f32) -> f32 { let a = 1.0 - u; return 1.0 - a * a * a * (1.0 + 0.5 * u); }

fn coneHeight(r: f32) -> f32 { return 700.0 + 1100.0 * exp(-r / 11000.0); }

fn macroHeight(p0: vec2f) -> f32 {
  let sd = U.seed;
  // large-scale domain warp keeps valleys and ridges from looking geometric
  let wq = p0 * (1.0 / 2600.0);
  var warp = vec2f(fbm2(wq, 3, sd + 11u), fbm2(wq + vec2f(5.2, 1.3), 3, sd + 23u)) * 380.0;
  let wq2 = p0 * (1.0 / 850.0);
  warp += vec2f(fbm2(wq2, 2, sd + 13u), fbm2(wq2 + vec2f(2.7, 8.1), 2, sd + 29u)) * 95.0;
  let p = p0 + warp;
  let rel = p - U.center;
  let r = length(rel);
  var base = coneHeight(r);
  base += 75.0 * fbm2(p * (1.0 / 5200.0), 3, sd + 31u);
  // summits sit on the ridges between valley heads
  for (var i = 0u; i < U.nSummits; i++) {
    let s = summits[i];
    var q = p - s.xy;
    var d = length(q);
    if (s.w > 0.8) {
      // the main peak is a faceted pyramid (grassy faces, sharp edges)
      q = rot2(0.45) * q;
      d = pow(pow(abs(q.x), 1.3) + pow(abs(q.y), 1.3), 1.0 / 1.3) * 1.05;
    }
    let shape = 1.0 + 0.18 * gnoise2(q * 0.004 + f32(i) * 3.1, sd + 41u);
    base = smax(base, s.z - abs(s.w) * d * shape, 45.0);
  }
  // valleys carve the cone
  var h = base;
  for (var v = 0u; v < U.nValleys; v++) {
    let bb = vbox[v];
    if (p.x < bb.x || p.y < bb.y || p.x > bb.z || p.y > bb.w) { continue; }
    let vr = valleys[v];
    var bestD = 1e12; var bi = 0u; var bt = 0.0;
    for (var k = 0u; k < vr.y; k++) {
      let si = (vr.x + k) * 3u;
      let ab = segs[si];
      let a = ab.xy; let ba = ab.zw - ab.xy;
      let t = clamp(dot(p - a, ba) / max(dot(ba, ba), 1e-3), 0.0, 1.0);
      let dd = p - a - ba * t;
      let d2 = dot(dd, dd);
      if (d2 < bestD) { bestD = d2; bi = si; bt = t; }
    }
    let s1 = segs[bi + 1u]; let s2 = segs[bi + 2u];
    let fl = mix(s1.x, s1.y, bt);
    let w0 = mix(s1.z, s1.w, bt);
    let W = mix(s2.x, s2.y, bt);
    let d = sqrt(bestD);
    // irregular valley walls
    let wn = 1.0 + 0.2 * gnoise2(p * (1.0 / 700.0), sd + 57u + v) + 0.12 * gnoise2(p * (1.0 / 2100.0), sd + 61u + v);
    let u = sat((d - w0) / (W * wn));
    if (vr.z == 0u) {
      // main glacial trough: absolute floor, carved below the cone
      let depth = max(base - fl, 0.0);
      var hv = fl + depth * profMain(u);
      hv += ss(0.0, 1.0, d / max(w0, 1.0)) * 4.0;
      // smooth the crest where two valleys meet, but never lower terrain a valley does not reach
      let kk = 30.0 * ss(0.0, 40.0, base - max(h, hv));
      h = select(min(h, hv), smin(h, hv, kk), kk > 0.5);
    } else {
      // tributary ravine: incised relative to the surface it cuts into (fl = incision depth)
      if ((U.p2 & 8u) == 0u) { h -= fl * (1.0 - profTrib(u)); }
    }
  }
  return h;
}

@compute @workgroup_size(8, 8)
fn macro_main(@builtin(global_invocation_id) gid: vec3u) {
  let id = vec2u(gid.x, gid.y + U.rowOffset);
  if (id.x >= U.outSize || id.y >= U.outSize || gid.y >= U.rows) { return; }
  let p = U.outOrigin + vec2f(id.xy) * U.outSpacing;
  outH[id.y * U.outSize + id.x] = macroHeight(p);
}

// ------------------------------------------------------------------------------- detail pass
fn crw(t: f32) -> vec4f {
  let t2 = t * t; let t3 = t2 * t;
  return vec4f(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}
fn crd(t: f32) -> vec4f {
  let t2 = t * t;
  return vec4f(-1.5 * t2 + 2.0 * t - 0.5, 4.5 * t2 - 5.0 * t, -4.5 * t2 + 4.0 * t + 0.5, 1.5 * t2 - t);
}
fn mtap(x: i32, y: i32) -> f32 {
  let n = i32(U.macroSize) - 1;
  return macroH[u32(clamp(y, 0, n)) * U.macroSize + u32(clamp(x, 0, n))];
}
// bicubic (Catmull-Rom) macro height with analytic gradient: (h, dh/dx, dh/dz)
fn macroSample(p: vec2f) -> vec3f {
  let g = (p - U.macroOrigin) / U.macroSpacing;
  let gi = floor(g); let f = g - gi; let ix = i32(gi.x); let iy = i32(gi.y);
  let wx = crw(f.x); let wy = crw(f.y); let dx = crd(f.x); let dy = crd(f.y);
  var h = 0.0; var hx = 0.0; var hy = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var k = 0; k < 4; k++) {
      let v = mtap(ix - 1 + k, iy - 1 + j);
      h += wx[k] * wy[j] * v;
      hx += dx[k] * wy[j] * v;
      hy += wx[k] * dy[j] * v;
    }
  }
  return vec3f(h, hx / U.macroSpacing, hy / U.macroSpacing);
}

fn stap(x: i32, y: i32) -> f32 {
  let n = i32(U.macroSize) - 1;
  return macroS[u32(clamp(y, 0, n)) * U.macroSize + u32(clamp(x, 0, n))];
}
// gradient of the blurred macro surface (bilinear patch derivative, smooth enough after the blur)
fn smoothGrad(p: vec2f) -> vec2f {
  let g = (p - U.macroOrigin) / U.macroSpacing;
  let gi = floor(g); let f = g - gi; let ix = i32(gi.x); let iy = i32(gi.y);
  let wx = crw(f.x); let wy = crw(f.y); let dx = crd(f.x); let dy = crd(f.y);
  var hx = 0.0; var hy = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var k = 0; k < 4; k++) {
      let v = stap(ix - 1 + k, iy - 1 + j);
      hx += dx[k] * wy[j] * v;
      hy += wx[k] * dy[j] * v;
    }
  }
  return vec2f(hx, hy) / U.macroSpacing;
}

// separable box blur of the macro grid (p3 = 0: along x, 1: along y; radius = maxOct)
@compute @workgroup_size(8, 8)
fn blur_main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= U.macroSize || id.y >= U.macroSize) { return; }
  let r = i32(U.maxOct);
  var acc = 0.0;
  for (var k = -r; k <= r; k++) {
    if (U.p3 == 0u) { acc += mtap(i32(id.x) + k, i32(id.y)); } else { acc += mtap(i32(id.x), i32(id.y) + k); }
  }
  outH[id.y * U.macroSize + id.x] = acc / f32(2 * r + 1);
}

// slope-aligned gully noise (after Clay John's "eroded terrain" technique):
// sine stripes running downhill, blended over jittered cells so they branch and merge.
fn gully(p: vec2f, dir: vec2f, seed: u32) -> vec3f {
  let ip = floor(p); let fp = p - ip; let ii = vec2i(ip);
  var va = vec3f(0.0); var wt = 0.0;
  // loop bounds come from a uniform so the compiler does not unroll 6x16 copies of this body
  let lo = -2 * i32(U.one); let hi = i32(U.one);
  for (var i = lo; i <= hi; i++) {
    for (var j = lo; j <= hi; j++) {
      let o = vec2f(f32(i), f32(j));
      let hh = (hash22f(ii - vec2i(i, j), seed) - 0.5) * 0.9;
      let pp = fp + o - hh;
      let d = dot(pp, pp);
      let w = exp(-d * 2.0);
      wt += w;
      let mag = dot(pp, dir) * TAU;
      va += vec3f(cos(mag), -sin(mag) * dir) * w;
    }
  }
  return va / wt;
}

fn detailHeight(p: vec2f) -> f32 {
  let sd = U.seed;
  let m = macroSample(p);
  var h = m.x;
  // amplitude follows the local slope, but the stripe direction follows the blurred surface:
  // the gully phase is very sensitive to direction, so any crease in it would alias into needles
  let g = smoothGrad(p);
  let slope = length(g);
  let alt = h;
  // --- erosion gullies, strongest on steep valley walls
  // gully strength varies in patches so slopes are not uniformly combed
  let gmod = 0.45 + 0.9 * ss(-0.5, 0.6, fbm2(p * (1.0 / 1500.0), 2, sd + 77u));
  var amp = 62.0 * ss(0.05, 0.42, slope) * (0.75 + 0.25 * ss(1000.0, 1500.0, alt)) * gmod;
  var freq = 1.0 / 720.0;
  var eg = vec2f(0.0);
  for (var i = 0u; i < U.maxOct; i++) {
    if (freq * U.outSpacing > 0.28 || (U.p2 & 1u) != 0u) { break; }
    let gg = g + eg;
    // stripe frequency grows with slope but is capped: unbounded feedback aliases into needles
    let gl = length(gg);
    let dir = vec2f(gg.y, -gg.x) * (1.25 * min(gl, 1.15) / max(gl, 1e-4));
    let e = gully(p * freq, dir, sd + 300u + i * 17u);
    h += amp * e.x;
    eg += amp * freq * e.yz * 3.0;
    let el = length(eg);
    if (el > 1.5) { eg *= 1.5 / el; }
    amp *= 0.43;
    freq *= 2.0;
  }
  // --- stacked lava flows: subtle terraces on steep walls, varying with position
  let tl = 21.0 + 7.0 * gnoise2(p * (1.0 / 1800.0), sd + 71u);
  let k = h / tl; let fk = fract(k);
  let terr = (floor(k) + ss(0.45, 0.95, fk)) * tl;
  let tmask = ss(0.35, 0.8, slope) * ss(-0.1, 0.5, gnoise2(p * (1.0 / 900.0), sd + 73u));
  if ((U.p2 & 2u) == 0u) { h = mix(h, terr, tmask * 0.13); }
  // --- general relief, damped on valley floors
  let flat = 1.0 - ss(0.03, 0.2, slope);
  h += 7.0 * fbm2(p * (1.0 / 380.0), 4, sd + 81u) * (1.0 - 0.6 * flat);
  // pasture hummocks (old moraines, solifluction lobes) on gentle slopes
  let hum = fbm2(p * (1.0 / 95.0), 3, sd + 91u);
  h += 2.6 * hum * (1.0 - ss(0.25, 0.6, slope)) * U.detail;
  // fine roughness
  if (U.outSpacing < 6.0) {
    h += 0.7 * fbm2(p * (1.0 / 23.0), 3, sd + 97u) * U.detail;
  }
  if ((U.p2 & 4u) != 0u) { return m.x; }
  return h;
}

@compute @workgroup_size(8, 8)
fn detail_main(@builtin(global_invocation_id) gid: vec3u) {
  let id = vec2u(gid.x, gid.y + U.rowOffset);
  if (id.x >= U.outSize || id.y >= U.outSize || gid.y >= U.rows) { return; }
  let p = U.outOrigin + vec2f(id.xy) * U.outSpacing;
  outH[id.y * U.outSize + id.x] = detailHeight(p);
}
