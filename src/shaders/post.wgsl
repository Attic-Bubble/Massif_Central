// ---------------------------------------------------------------------------------------------
// post.wgsl — bloom chain (13-tap down / tent up) and the final composite:
// exposure, a little bloom, AgX-style tone curve, gentle grading, vignette, dithering.
// ---------------------------------------------------------------------------------------------
#include common

@group(0) @binding(0) var tIn: texture_2d<f32>;
@group(0) @binding(1) var sLin: sampler;

struct VO { @builtin(position) cp: vec4f, @location(0) uv: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VO {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o: VO;
  o.cp = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c)); }

@fragment
fn fs_down_first(i: VO) -> @location(0) vec4f {
  // first downsample: clamp fireflies (Karis average)
  let e = 1.0 / vec2f(textureDimensions(tIn));
  let a = min(textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, -1.0), 0.0).rgb, vec3f(64.0));
  let b = min(textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, -1.0), 0.0).rgb, vec3f(64.0));
  let c = min(textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, 1.0), 0.0).rgb, vec3f(64.0));
  let d = min(textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, 1.0), 0.0).rgb, vec3f(64.0));
  let wa = karis(a); let wb = karis(b); let wc = karis(c); let wd = karis(d);
  return vec4f((a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd), 1.0);
}
@fragment
fn fs_down(i: VO) -> @location(0) vec4f {
  let e = 1.0 / vec2f(textureDimensions(tIn));
  var c = textureSampleLevel(tIn, sLin, i.uv, 0.0).rgb * 0.125;
  c += (textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, -1.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, -1.0), 0.0).rgb
      + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, 1.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, 1.0), 0.0).rgb) * 0.125;
  c += (textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-2.0, 0.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(2.0, 0.0), 0.0).rgb
      + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(0.0, -2.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(0.0, 2.0), 0.0).rgb) * 0.0625;
  c += (textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-2.0, -2.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(2.0, -2.0), 0.0).rgb
      + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-2.0, 2.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(2.0, 2.0), 0.0).rgb) * 0.03125;
  return vec4f(c, 1.0);
}
@fragment
fn fs_up(i: VO) -> @location(0) vec4f {
  let e = 1.0 / vec2f(textureDimensions(tIn));
  var c = textureSampleLevel(tIn, sLin, i.uv, 0.0).rgb * 4.0;
  c += (textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, 0.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, 0.0), 0.0).rgb
      + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(0.0, -1.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(0.0, 1.0), 0.0).rgb) * 2.0;
  c += textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, -1.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, -1.0), 0.0).rgb
     + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(-1.0, 1.0), 0.0).rgb + textureSampleLevel(tIn, sLin, i.uv + e * vec2f(1.0, 1.0), 0.0).rgb;
  return vec4f(c / 16.0, 1.0);
}

// ---- composite
struct PostU { exposure: f32, bloom: f32, time: f32, srgbOut: f32, grade: vec4f };
@group(1) @binding(0) var<uniform> P: PostU;
@group(1) @binding(1) var tBloom: texture_2d<f32>;

// AgX (Troy Sobotka) — polynomial fit of the default contrast curve (after Benjamin Wrensch)
fn agxCurve(x: vec3f) -> vec3f {
  let x2 = x * x; let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(c0: vec3f) -> vec3f {
  let inset = mat3x3f(vec3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
                      vec3f(0.0784335999999992, 0.878468636469772, 0.0784336),
                      vec3f(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
  let outset = mat3x3f(vec3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
                       vec3f(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
                       vec3f(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
  let minEv = -12.47393; let maxEv = 4.026069;
  var c = inset * max(c0, vec3f(1e-10));
  c = clamp(log2(c), vec3f(minEv), vec3f(maxEv));
  c = (c - minEv) / (maxEv - minEv);
  c = agxCurve(c);
  c = outset * c;
  // back to linear
  return pow(max(c, vec3f(0.0)), vec3f(2.2));
}
fn toSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92; let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}

@fragment
fn fs_composite(i: VO) -> @location(0) vec4f {
  let fc = i.cp;
  var c = textureSampleLevel(tIn, sLin, i.uv, 0.0).rgb;
  let b = textureSampleLevel(tBloom, sLin, i.uv, 0.0).rgb;
  c = mix(c, b, P.bloom);
  c *= P.exposure;
  // gentle grade before the curve: slightly warm highlights, cooler shadows, mild desaturation
  let l = luma(c);
  c = mix(vec3f(l), c, P.grade.x);
  c *= mix(vec3f(0.97, 0.99, 1.03), vec3f(1.03, 1.0, 0.96), ss(0.05, 1.5, l));
  c = agx(c);
  // vignette
  let q = i.uv - 0.5;
  c *= 1.0 - dot(q, q) * P.grade.y;
  var o = toSrgb(sat3(c));
  // triangular dither to break banding in the sky and fog
  let n = ign(fc.xy) + ign(fc.xy + vec2f(37.0, 17.0)) - 1.0;
  o += n / 255.0;
  return vec4f(o, 1.0);
}
