// ---------------------------------------------------------------------------------------------
// leaf_atlas.wgsl — procedural foliage cards (texture array, 512², rgba8) + alpha-preserving mips.
//  r = shading (veins, edges, self-shadow), g = per-leaf random, b = leafness (0 stem .. 1 blade),
//  a = coverage.  Colour is applied at render time from species palettes (autumn variation per tree).
// Card space: u across [0,1], v from the attachment point (0) to the tip (1).
// Layers: 0 beech, 1 silver fir, 2 spruce, 3 pine, 4 birch, 5 alder, 6 grass tuft, 7 bracken,
//         8 bilberry, 9 broom, 10 bramble, 11 nettle
// ---------------------------------------------------------------------------------------------
#include common

@group(0) @binding(0) var oTex: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(1) var iTex: texture_2d_array<f32>;
struct AU { layer: u32, level: u32, p0: u32, p1: u32 };
@group(0) @binding(2) var<uniform> A: AU;

struct Px { cov: f32, shade: f32, id: f32, leaf: f32 };

fn segDist(p: vec2f, a: vec2f, b: vec2f) -> vec2f {
  let pa = p - a; let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  return vec2f(length(pa - ba * h), h);
}
fn over(o: ptr<function, Px>, cov: f32, shade: f32, id: f32, leaf: f32) {
  if (cov <= 0.0) { return; }
  let c = sat(cov);
  (*o).shade = mix((*o).shade, shade, c);
  (*o).id = select((*o).id, id, c > 0.5);
  (*o).leaf = mix((*o).leaf, leaf, c);
  (*o).cov = max((*o).cov, c);
}
fn aa(d: f32, w: f32) -> f32 { return sat(0.5 - d / w); }

// generic leaf blade: base at a, direction dir, length L, width W; shape: 0 ovate (beech), 1 triangular (birch),
// 2 obovate notched (alder), 3 heart serrated (nettle), 4 elliptic small (bilberry), 5 serrated ovate (bramble)
fn leafBlade(o: ptr<function, Px>, p: vec2f, a: vec2f, dir: vec2f, L: f32, W: f32, shape: i32, id: f32, px: f32) {
  let n = vec2f(-dir.y, dir.x);
  let q = vec2f(dot(p - a, n), dot(p - a, dir));    // x across, y along
  if (q.y < -0.01 || q.y > L * 1.05 || abs(q.x) > W) { return; }
  let t = q.y / L;
  var w: f32;
  if (shape == 1) { w = W * 0.5 * sat(t * 3.0) * pow(sat(1.0 - t), 0.9) * 1.4; }
  else if (shape == 2) { w = W * 0.5 * sin(PI * pow(sat(t), 0.8)) * (1.0 - 0.25 * ss(0.85, 1.0, t)); }
  else if (shape == 3) { w = W * 0.5 * sat(t * 2.5 + 0.35) * pow(sat(1.0 - t), 1.1) * 1.3; }
  else { w = W * 0.5 * pow(sin(PI * pow(sat(t), 0.75)), 0.9); }
  // margins: wavy (beech), serrated (birch, nettle, bramble)
  if (shape == 0) { w *= 1.0 + 0.05 * sin(t * 40.0); }
  if (shape == 1 || shape == 3 || shape == 5) { w *= 1.0 - 0.12 * abs(fract(t * 14.0) - 0.5) * 2.0; }
  let d = abs(q.x) - w;
  let cov = aa(d, px);
  if (cov <= 0.0) { return; }
  // veins: midrib + straight lateral veins (pinnate)
  let mid = aa(abs(q.x) - W * 0.015, px);
  let lat = abs(fract((q.y - abs(q.x) * 0.9) / (L * 0.11)) - 0.5);
  let vein = ss(0.06, 0.0, lat) * 0.35 * sat(1.0 - abs(q.x) / max(w, 1e-4));
  let edge = ss(-W * 0.12, 0.0, d);
  let shade = (0.82 + 0.18 * sat(1.0 - abs(q.x) / max(w, 1e-4))) * (1.0 - vein * 0.5) * (1.0 - mid * 0.25) * (1.0 - edge * 0.25);
  over(o, cov, shade, id, 1.0);
}

fn stem(o: ptr<function, Px>, p: vec2f, a: vec2f, b: vec2f, r0: f32, r1: f32, px: f32) {
  let s = segDist(p, a, b);
  let r = mix(r0, r1, s.y);
  over(o, aa(s.x - r, px), 0.55, 0.0, 0.0);
}

fn needle(o: ptr<function, Px>, p: vec2f, a: vec2f, b: vec2f, r: f32, id: f32, px: f32) {
  let s = segDist(p, a, b);
  let rr = r * (1.0 - 0.6 * s.y);
  let cov = aa(s.x - rr, px * 0.7);
  if (cov > 0.0) { over(o, cov * 0.97, 0.75 + 0.25 * (1.0 - s.x / max(rr, 1e-5)), id, 1.0); }
}

fn h1(i: f32, s: f32) -> f32 { return hash1(i * 17.31 + s * 3.7); }

fn draw(L: u32, uv: vec2f, px: f32) -> Px {
  var o: Px; o.cov = 0.0; o.shade = 1.0; o.id = 0.0; o.leaf = 1.0;
  let p = uv;
  // (if-chain instead of switch: some shader compilers are very slow with large switch bodies)
  if (L == 0u || L == 4u || L == 5u) {
      // broadleaf twig: zig-zag stem, alternate two-ranked leaves
      let shape = select(select(0, 1, L == 4u), 2, L == 5u);
      let nL = select(select(12, 10, L == 4u), 9, L == 5u);
      let ll = select(select(0.24, 0.17, L == 4u), 0.24, L == 5u);
      let lw = select(select(0.15, 0.12, L == 4u), 0.19, L == 5u);
      var a = vec2f(0.5, 0.0);
      for (var i = 0; i < nL; i++) {
        let fi = f32(i);
        let t = (fi + 0.6) / f32(nL);
        let b = vec2f(0.5 + 0.06 * sin(fi * 2.1) + 0.05 * (t - 0.5), min(t * 0.92, 0.96));
        stem(&o, p, a, b, 0.007, 0.005, px);
        let side = select(-1.0, 1.0, (i & 1) == 0);
        let ang = side * (0.95 + 0.35 * h1(fi, f32(L))) * (1.0 - t * 0.35);
        let dir = normalize(vec2f(sin(ang), cos(ang)));
        let sc = 1.0 - 0.35 * t + 0.25 * (h1(fi, 9.0) - 0.5);
        leafBlade(&o, p, b + dir * 0.01, dir, ll * sc, lw * sc, shape, h1(fi, 3.0) * 0.98 + 0.01, px);
        a = b;
      }
      // terminal leaf
      leafBlade(&o, p, a, normalize(vec2f(0.05, 1.0)), ll * 0.8, lw * 0.8, shape, 0.5, px);
    } else if (L == 1u) {
      // silver fir: flat two-ranked spray (fishbone of shoots)
      stem(&o, p, vec2f(0.5, 0.0), vec2f(0.5, 0.98), 0.009, 0.004, px);
      for (var s = 0; s < 6; s++) {
        let fs = f32(s);
        let t = 0.12 + fs * 0.15;
        let side = select(-1.0, 1.0, (s & 1) == 0);
        let a = vec2f(0.5, t);
        let b = a + normalize(vec2f(side, 0.9)) * (0.42 - t * 0.25);
        stem(&o, p, a, b, 0.005, 0.003, px);
        for (var k = 0; k < 14; k++) {
          let u = (f32(k) + 0.5) / 14.0;
          let c = mix(a, b, u);
          let d = normalize(b - a);
          let nn = vec2f(-d.y, d.x);
          let nlen = 0.06 * (1.0 - 0.3 * u);
          needle(&o, p, c, c + normalize(nn + d * 0.3) * nlen, 0.008, h1(fs * 20.0 + f32(k), 1.0), px);
          needle(&o, p, c, c + normalize(-nn + d * 0.3) * nlen, 0.008, h1(fs * 20.0 + f32(k), 2.0), px);
        }
      }
      for (var k = 0; k < 24; k++) {
        let u = (f32(k) + 0.5) / 24.0;
        let c = vec2f(0.5, u * 0.98);
        needle(&o, p, c, c + vec2f(0.055, 0.03), 0.008, h1(f32(k), 5.0), px);
        needle(&o, p, c, c + vec2f(-0.055, 0.03), 0.008, h1(f32(k), 6.0), px);
      }
    } else if (L == 2u) {
      // Norway spruce: pendulous branchlets hanging from the top edge, bristling with needles
      for (var s = 0; s < 6; s++) {
        let fs = f32(s);
        let x = 0.12 + fs * 0.155 + (h1(fs, 2.0) - 0.5) * 0.05;
        let a = vec2f(x, 0.02);
        let b = vec2f(x + (h1(fs, 4.0) - 0.5) * 0.1, 0.7 + 0.28 * h1(fs, 7.0));
        stem(&o, p, a, b, 0.006, 0.003, px);
        for (var k = 0; k < 20; k++) {
          let u = (f32(k) + 0.5) / 20.0;
          let c = mix(a, b, u);
          let ang = f32(k) * 2.4 + fs;
          let d = vec2f(cos(ang), sin(ang) * 0.5 + 0.35);
          needle(&o, p, c, c + normalize(d) * 0.045, 0.007, h1(fs * 30.0 + f32(k), 1.0), px);
        }
      }
    } else if (L == 3u) {
      // Scots pine: brush of paired needles from a short shoot
      stem(&o, p, vec2f(0.5, 0.0), vec2f(0.5, 0.45), 0.02, 0.012, px);
      for (var k = 0; k < 60; k++) {
        let fk = f32(k);
        let t = 0.08 + 0.4 * h1(fk, 1.0);
        let base = vec2f(0.5 + (h1(fk, 2.0) - 0.5) * 0.04, t);
        let ang = (h1(fk, 3.0) - 0.5) * 2.4 * (1.0 - t * 0.6);
        let d = vec2f(sin(ang), cos(ang));
        needle(&o, p, base, base + d * (0.36 + 0.12 * h1(fk, 4.0)), 0.006, h1(fk, 5.0), px);
      }
    } else if (L == 6u) {
      // grass tuft (mat-grass / fescue): blades fanning from the base, some dried tips
      for (var k = 0; k < 40; k++) {
        let fk = f32(k);
        let x0 = 0.5 + (h1(fk, 1.0) - 0.5) * 0.25;
        let lean = (h1(fk, 2.0) - 0.5) * 1.1;
        let hgt = 0.55 + 0.42 * h1(fk, 3.0);
        var a = vec2f(x0, 0.0);
        for (var s = 1; s <= 4; s++) {
          let t = f32(s) / 4.0;
          let b = vec2f(x0 + lean * t * t * 0.45, hgt * t);
          let sd = segDist(p, a, b);
          let r = 0.009 * (1.0 - t * 0.75);
          let cov = aa(sd.x - r, px * 0.7);
          if (cov > 0.0) { over(&o, cov, 0.7 + 0.3 * t, h1(fk, 9.0) * 0.6 + t * 0.4, 1.0); }
          a = b;
        }
      }
    } else if (L == 7u) {
      // bracken frond: rachis with pinnae, each with pinnules
      stem(&o, p, vec2f(0.5, 0.0), vec2f(0.54, 0.98), 0.012, 0.004, px);
      for (var s = 0; s < 10; s++) {
        let fs = f32(s);
        let t = 0.18 + fs * 0.08;
        let side = select(-1.0, 1.0, (s & 1) == 0);
        let a = vec2f(0.5 + 0.04 * t, t);
        let pl = 0.4 * (1.0 - t * 0.85);
        let d = normalize(vec2f(side, 0.55));
        let b = a + d * pl;
        stem(&o, p, a, b, 0.005, 0.002, px);
        let nn = vec2f(-d.y, d.x);
        for (var k = 0; k < 9; k++) {
          let u = (f32(k) + 0.5) / 9.0;
          let c = mix(a, b, u);
          let ll = 0.06 * (1.0 - u * 0.7);
          leafBlade(&o, p, c, normalize(nn + d * 0.5), ll, ll * 0.55, 0, h1(fs, f32(k)), px);
          leafBlade(&o, p, c, normalize(-nn + d * 0.5), ll, ll * 0.55, 0, h1(fs, f32(k) + 9.0), px);
        }
      }
    } else if (L == 8u) {
      // bilberry: angular green twigs with small elliptic leaves
      for (var s = 0; s < 7; s++) {
        let fs = f32(s);
        let x = 0.2 + fs * 0.1;
        let a = vec2f(0.5, 0.0);
        let b = vec2f(x + (h1(fs, 1.0) - 0.5) * 0.2, 0.6 + 0.35 * h1(fs, 2.0));
        stem(&o, p, a, b, 0.008, 0.004, px);
        for (var k = 0; k < 6; k++) {
          let u = 0.3 + f32(k) * 0.12;
          let c = mix(a, b, u);
          let side = select(-1.0, 1.0, (k & 1) == 0);
          leafBlade(&o, p, c, normalize(vec2f(side, 0.7)), 0.09, 0.06, 4, h1(fs * 9.0, f32(k)), px);
        }
      }
    } else if (L == 9u) {
      // broom: dense green rods
      for (var k = 0; k < 26; k++) {
        let fk = f32(k);
        let x0 = 0.5 + (h1(fk, 1.0) - 0.5) * 0.3;
        let ang = (h1(fk, 2.0) - 0.5) * 0.9;
        let b = vec2f(x0 + sin(ang) * 0.6, 0.55 + 0.4 * h1(fk, 3.0));
        stem(&o, p, vec2f(x0, 0.0), b, 0.008, 0.004, px);
      }
      o.leaf = 0.6;
    } else if (L == 10u) {
      // bramble: arching cane with compound leaves (3–5 leaflets)
      stem(&o, p, vec2f(0.3, 0.0), vec2f(0.75, 0.9), 0.012, 0.007, px);
      for (var s = 0; s < 4; s++) {
        let fs = f32(s);
        let c = mix(vec2f(0.3, 0.0), vec2f(0.75, 0.9), 0.25 + fs * 0.2);
        for (var k = 0; k < 5; k++) {
          let ang = (f32(k) - 2.0) * 0.6 + select(-0.4, 0.4, (s & 1) == 0);
          leafBlade(&o, p, c, vec2f(sin(ang), cos(ang)), 0.13, 0.09, 5, h1(fs, f32(k)), px);
        }
      }
    } else {
      // nettle: opposite heart-shaped, serrated leaves on a square stem
      stem(&o, p, vec2f(0.5, 0.0), vec2f(0.5, 0.98), 0.01, 0.006, px);
      for (var k = 0; k < 6; k++) {
        let fk = f32(k);
        let c = vec2f(0.5, 0.12 + fk * 0.14);
        let sc = 1.0 - fk * 0.1;
        leafBlade(&o, p, c, normalize(vec2f(1.0, 0.5)), 0.2 * sc, 0.15 * sc, 3, h1(fk, 1.0), px);
        leafBlade(&o, p, c, normalize(vec2f(-1.0, 0.5)), 0.2 * sc, 0.15 * sc, 3, h1(fk, 2.0), px);
      }
    }
  return o;
}

@compute @workgroup_size(8, 8)
fn atlas_main(@builtin(global_invocation_id) id: vec3u) {
  let N = 512u;
  if (id.x >= N || id.y >= N) { return; }
  let px = 1.6 / f32(N);
  // 2x2 supersampling
  var acc = vec4f(0.0);
  for (var s = 0; s < 4; s++) {
    let off = vec2f(f32(s & 1), f32(s >> 1)) * 0.5 + 0.25;
    let uv = (vec2f(id.xy) + off) / f32(N);
    let o = draw(A.layer, vec2f(uv.x, 1.0 - uv.y), px);
    acc += vec4f(o.shade * o.cov, o.id * o.cov, o.leaf * o.cov, o.cov);
  }
  acc *= 0.25;
  let c = max(acc.a, 1e-4);
  textureStore(oTex, id.xy, A.layer, vec4f(acc.r / c, acc.g / c, acc.b / c, acc.a));
}

@compute @workgroup_size(8, 8)
fn mip_main(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(oTex);
  if (id.x >= dims.x || id.y >= dims.y) { return; }
  let s = vec2i(id.xy) * 2;
  var acc = vec4f(0.0); var wsum = 0.0; var cov = 0.0;
  for (var k = 0; k < 4; k++) {
    let t = textureLoad(iTex, s + vec2i(k & 1, k >> 1), A.layer, 0);
    acc += vec4f(t.rgb * t.a, 0.0); wsum += t.a; cov += t.a;
  }
  let rgb = acc.rgb / max(wsum, 1e-4);
  // keep coverage from thinning out in the distance (alpha-to-coverage / alpha test)
  let a = sat(cov * 0.25 * (1.0 + 0.18 * f32(A.level)));
  textureStore(oTex, id.xy, A.layer, vec4f(rgb, a));
}

// plain average (for the impostor normal atlas: rg oct normal, b height, a ao)
@compute @workgroup_size(8, 8)
fn mip_plain_main(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(oTex);
  if (id.x >= dims.x || id.y >= dims.y) { return; }
  let s = vec2i(id.xy) * 2;
  var acc = vec4f(0.0);
  for (var k = 0; k < 4; k++) { acc += textureLoad(iTex, s + vec2i(k & 1, k >> 1), A.layer, 0); }
  textureStore(oTex, id.xy, A.layer, acc * 0.25);
}
