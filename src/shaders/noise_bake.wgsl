// ---------------------------------------------------------------------------------------------
// noise_bake.wgsl — tileable detail noise texture (512², rgba8) + box-filter mip generation.
//  b = fbm height, rg = encoded gradient of b, a = cellular (stones / cracks)
// ---------------------------------------------------------------------------------------------
#include common

@group(0) @binding(0) var oTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var iTex: texture_2d<f32>;

fn hp(p: vec2i, per: i32, seed: u32) -> u32 { let q = ((p % per) + per) % per; return hash2u(q.x, q.y, seed); }
fn pgrad(p: vec2f, per: i32, seed: u32) -> f32 {
  let ip = floor(p); let i = vec2i(ip); let f = p - ip;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let va = dot(grad8(hp(i, per, seed)), f);
  let vb = dot(grad8(hp(i + vec2i(1, 0), per, seed)), f - vec2f(1.0, 0.0));
  let vc = dot(grad8(hp(i + vec2i(0, 1), per, seed)), f - vec2f(0.0, 1.0));
  let vd = dot(grad8(hp(i + vec2i(1, 1), per, seed)), f - vec2f(1.0, 1.0));
  return mix(mix(va, vb, u.x), mix(vc, vd, u.x), u.y);
}
fn pfbm(uv: vec2f, base: i32, oct: i32, seed: u32) -> f32 {
  var s = 0.0; var a = 0.5; var per = base; var n = 0.0;
  for (var i = 0; i < oct; i++) {
    s += a * pgrad(uv * f32(per), per, seed + u32(i) * 31u);
    n += a; a *= 0.5; per *= 2;
  }
  return s / n;
}
fn pcell(uv: vec2f, per: i32, seed: u32) -> vec2f {
  let p = uv * f32(per); let ip = floor(p); let f = p - ip; let i = vec2i(ip);
  var d1 = 9.0; var d2 = 9.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let o = vec2i(x, y);
      let h = hp(i + o, per, seed);
      let r = vec2f(o) + vec2f(u2f(h), u2f(pcg(h))) - f;
      let d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
  }
  return vec2f(sqrt(d1), sqrt(d2));
}
fn H(uv: vec2f) -> f32 {
  let w = vec2f(pfbm(uv, 4, 3, 7u), pfbm(uv + 0.5, 4, 3, 9u)) * 0.06;
  return pfbm(uv + w, 8, 6, 3u) * 0.9 + 0.5;
}

@compute @workgroup_size(8, 8)
fn bake_main(@builtin(global_invocation_id) id: vec3u) {
  let N = 512.0;
  if (f32(id.x) >= N || f32(id.y) >= N) { return; }
  let uv = (vec2f(id.xy) + 0.5) / N;
  let e = 1.0 / N;
  let h = H(uv);
  let gx = (H(uv + vec2f(e, 0.0)) - H(uv - vec2f(e, 0.0))) * N * 0.5;
  let gy = (H(uv + vec2f(0.0, e)) - H(uv - vec2f(0.0, e))) * N * 0.5;
  let g = clamp(vec2f(gx, gy) * 0.012, vec2f(-1.0), vec2f(1.0));
  let c = pcell(uv + vec2f(pfbm(uv, 8, 2, 13u), pfbm(uv, 8, 2, 17u)) * 0.03, 24, 21u);
  let cell = sat((c.y - c.x) * 2.2) * 0.75 + pfbm(uv, 16, 3, 29u) * 0.5;
  textureStore(oTex, id.xy, vec4f(-g * 0.5 + 0.5, h, sat(cell)));
}

@compute @workgroup_size(8, 8)
fn mip_main(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(oTex);
  if (id.x >= dims.x || id.y >= dims.y) { return; }
  let s = vec2i(id.xy) * 2;
  let v = textureLoad(iTex, s, 0) + textureLoad(iTex, s + vec2i(1, 0), 0) + textureLoad(iTex, s + vec2i(0, 1), 0) + textureLoad(iTex, s + vec2i(1, 1), 0);
  textureStore(oTex, id.xy, v * 0.25);
}
