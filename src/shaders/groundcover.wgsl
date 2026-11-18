// ---------------------------------------------------------------------------------------------
// groundcover.wgsl — grass tufts, bracken and low shrubs around the camera.
// Stateless instancing: each instance is a cell of a world-anchored grid centred on the camera, so
// plants stay put while moving and nothing is generated on the CPU. What grows in a cell follows the
// same eco maps as the terrain material (land use, moisture, altitude, forest, paths, streams).
// ---------------------------------------------------------------------------------------------
#include scene

struct GU {
  cell: f32, grid: f32, rMin: f32, rMax: f32,
  kind: f32, cards: f32, density: f32, size: f32,
};
@group(1) @binding(0) var<uniform> G: GU;
@group(1) @binding(1) var tLeaf: texture_2d_array<f32>;

override ALPHA_CUT: f32 = 0.02;

struct VO {
  @builtin(position) cp: vec4f,
  @location(0) wp: vec3f,
  @location(1) uv: vec2f,
  @location(2) @interpolate(flat) info: vec4f,   // layer, colour variation, kind, grass type
  @location(3) n: vec3f,
  @location(4) t: f32,                           // height along the card
  @location(5) @interpolate(flat) env: vec4f,    // moisture, forest, altitude, openness
};

fn dead() -> VO { var o: VO; o.cp = vec4f(0.0, 0.0, 2.0, 1.0); return o; }

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let N = u32(G.grid);
  let cam = F.camPos.xyz;
  let cc = floor(cam.xz / G.cell);
  let gx = f32(ii % N) - floor(G.grid * 0.5);
  let gz = f32(ii / N) - floor(G.grid * 0.5);
  let cell = vec2i(cc + vec2f(gx, gz));
  let kindI = u32(G.kind);
  let h0 = hash2u(cell.x, cell.y, 4411u + kindI * 97u);
  let r0 = u2f(h0); let r1 = u2f(pcg(h0)); let r2 = u2f(pcg(h0 + 1u)); let r3 = u2f(pcg(h0 + 2u));
  let p2 = (vec2f(cell) + vec2f(r0, r1)) * G.cell;
  let dxz = p2 - cam.xz;
  let dist = length(dxz);
  if (dist < G.rMin || dist > G.rMax) { return dead(); }
  // cheap frustum test on the root (with margin)
  let y = terrainHeight(p2);
  let root = vec3f(p2.x, y, p2.y);
  let c0 = F.viewProj * vec4f(root + vec3f(0.0, 0.4, 0.0), 1.0);
  if (c0.w < -2.0 || abs(c0.x) > c0.w * 1.15 + 2.0 || c0.y > c0.w * 1.2 + 3.0) { return dead(); }
  // ---- what grows here?
  let A = terrainAttr(p2);
  let eA = textureSampleLevel(tEcoA, sClamp, ecoUV(p2), 0.0);
  let eB = textureSampleLevel(tEcoB, sClamp, ecoUV(p2), 0.0);
  let wD = detailWeight(p2);
  let moist = mix(0.4, eA.r, wD); let forest = mix(0.0, eA.g, wD); let gtype = mix(0.5, eA.b, wD);
  let rockE = max(A.rock, eA.a * wD);
  let streamD = eB.r * 16.0; let streamW = eB.g * 8.0; let pathD = mix(16.0, eB.b * 16.0, wD);
  let siteD = distance(p2, F.site.xy);
  let alt = y;
  let slopeT = sqrt(max(0.0, 1.0 - A.n.y * A.n.y)) / max(A.n.y, 0.05);
  let pnz = vnoise2(p2 * 0.045 + vec2f(G.kind * 7.0), 77u) * 0.6 + vnoise2(p2 * 0.17, 79u) * 0.4;
  var dens = 0.0;
  var layer = 6.0;
  var size = G.size;
  var variation = r2;
  if (kindI == 0u) {
    // grass: everywhere open, thinner under the canopy, none on rock / paths / water
    // under a closed canopy grass survives only in sunny gaps
    dens = mix(1.0, 0.45 * ss(0.8, 0.97, pnz), ss(0.3, 0.6, forest));
    size *= mix(0.75, 1.35, gtype) * (0.75 + 0.5 * r3) * mix(1.0, 0.7, ss(1450.0, 1700.0, alt));
  } else if (kindI == 1u) {
    // bracken: dense stands at forest edges, clearings and moderately moist open slopes below ~1450 m
    layer = 7.0;
    let edge = ss(0.08, 0.45, forest) * ss(0.95, 0.6, forest);
    let slopeOK = ss(0.12, 0.3, slopeT) * ss(0.95, 0.7, slopeT);
    dens = (edge * 1.4 + slopeOK * 0.55 * (1.0 - gtype) + forest * 0.25) * ss(0.42, 0.62, pnz) * ss(1480.0, 1350.0, alt) * ss(0.95, 0.45, moist);
    size *= 0.75 + 0.6 * r3;
  } else {
    // shrubs: bilberry heath high up and under conifers, broom on dry sunny slopes, brambles at edges,
    // nettles on the nitrogen-rich ground around the buron
    let heath = ss(1320.0, 1480.0, alt) * (1.0 - gtype) * ss(0.6, 0.78, pnz) * 0.55;
    let under = forest * ss(0.55, 0.75, pnz) * 0.6;
    let broom = ss(-0.2, 0.4, -A.n.z) * ss(0.12, 0.35, slopeT) * ss(1350.0, 1150.0, alt) * (1.0 - forest) * ss(0.6, 0.75, pnz);
    let bramble = ss(0.1, 0.4, forest) * ss(0.85, 0.5, forest) * ss(1250.0, 1050.0, alt) * ss(0.5, 0.7, pnz);
    let nettle = ss(F.site.z * 1.1, F.site.z * 0.35, siteD) * ss(0.35, 0.55, pnz + 0.2);
    let tot = heath + under + broom + bramble + nettle * 2.0;
    dens = sat(tot * 0.75);
    let pick = r2 * tot;
    if (pick < heath + under) { layer = 8.0; size *= 0.5; }
    else if (pick < heath + under + broom) { layer = 9.0; size *= 1.5; }
    else if (pick < heath + under + broom + bramble) { layer = 10.0; size *= 1.1; }
    else { layer = 11.0; size *= 1.1; }
    variation = r1;
  }
  // exclusions
  dens *= ss(0.75, 0.5, rockE) * ss(1.3, 1.0, slopeT);
  if (streamW > 0.01) { dens *= ss(streamW + 0.3, streamW + 1.2, streamD); }
  dens *= ss(0.6, 1.4, pathD);
  if (kindI == 0u) { dens *= mix(1.0, 0.5, ss(F.site.z * 0.4, 0.0, siteD)); }
  dens *= G.density;
  if (r3 * 0.999 > dens) { return dead(); }
  // fade out by shrinking into the ground near the ring's far edge
  let fadeIn = select(ss(G.rMin, G.rMin + G.cell * 2.0, dist), 1.0, G.rMin <= 0.0);
  let fadeOut = ss(G.rMax, G.rMax * 0.82, dist);
  let s = size * fadeIn * fadeOut;
  if (s < 0.01) { return dead(); }
  // ---- card geometry: K crossed, bending cards; 2 rows each (12 vertices)
  let K = u32(G.cards);
  let card = vi / 12u;
  if (card >= K) { return dead(); }
  let k = vi % 12u;
  let quad = k / 6u;                     // lower / upper row
  let tri = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let tv = tri[k % 6u];
  let v = (f32(quad) + tv.y) * 0.5;      // 0..1 up the card
  let u = tv.x;
  let ang = (f32(card) / f32(K)) * PI + r0 * 6.28;
  var dir = vec3f(cos(ang), 0.0, sin(ang));
  var upv = vec3f(0.0, 1.0, 0.0);
  var tiltOut = 0.25;
  var width = s * 1.3;
  if (kindI == 1u) {
    // bracken fronds radiate and arch outwards
    let a2 = (f32(card) / f32(K)) * TAU + r0 * 6.28;
    let outd = vec3f(cos(a2), 0.0, sin(a2));
    dir = vec3f(-outd.z, 0.0, outd.x);
    upv = normalize(vec3f(0.0, 1.0, 0.0) + outd * 0.9);
    tiltOut = 0.9;
    width = s * 0.75;
  } else if (kindI == 2u) {
    width = s * 1.0;
    tiltOut = 0.35;
  }
  // bend: the card leans more towards the top (and with the wind)
  let wd = vec2f(F.wind.x, F.wind.y);
  let t = F.camPos.w;
  let gust = 0.6 + 0.4 * sin(t * 1.3 + p2.x * 0.21 + p2.y * 0.17);
  let windB = F.wind.z * gust * (0.35 + 0.15 * sin(t * 3.1 + r1 * 30.0)) * select(0.4, 1.0, kindI == 0u);
  let bendDir = normalize(vec3f(cos(ang + 1.57), 0.0, sin(ang + 1.57))) * tiltOut;
  let off = (bendDir + vec3f(wd.x, 0.0, wd.y) * windB) * v * v * s;
  var wp = root + dir * (u - 0.5) * width + upv * v * s + off;
  if (kindI == 1u) { wp.y -= v * v * s * 0.35; }
  var o: VO;
  o.wp = wp;
  o.cp = F.viewProj * vec4f(wp, 1.0);
  o.uv = vec2f(u, v);
  o.info = vec4f(layer, variation, f32(kindI), gtype);
  o.n = normalize(A.n * 1.5 + cross(dir, vec3f(0.0, 1.0, 0.0)) * 0.3 + vec3f(0.0, 0.5, 0.0));
  o.t = v;
  o.env = vec4f(moist, forest, alt, A.open);
  return o;
}

fn coverColor(layer: i32, var_: f32, gtype: f32, alt: f32, moist: f32, t: f32, id: f32) -> vec3f {
  if (layer == 6) {
    // mat-grass and fescue in autumn: straw tips, greener bases, greener in meadows and wet ground
    let straw = vec3f(0.34, 0.27, 0.12);
    let green = vec3f(0.10, 0.15, 0.05);
    var c = mix(green, straw, sat(0.05 + (1.0 - gtype) * 0.45 + ss(1300.0, 1650.0, alt) * 0.35 - moist * 0.3 + (var_ - 0.5) * 0.5));
    c = mix(c * 0.6, c, t);
    return mix(c, straw * 1.1, ss(0.65, 1.0, t) * ss(0.4, 0.8, id) * 0.5);
  }
  if (layer == 7) {
    // bracken: some fronds still green, most golden to rusty brown
    var c = mix(vec3f(0.14, 0.16, 0.04), vec3f(0.42, 0.24, 0.07), ss(0.15, 0.55, var_ + id * 0.2));
    return mix(c, vec3f(0.26, 0.12, 0.05), ss(0.7, 0.95, var_));
  }
  if (layer == 8) { return mix(vec3f(0.14, 0.13, 0.05), vec3f(0.36, 0.09, 0.05), ss(0.15, 0.55, var_ + id * 0.3)); }   // bilberry turning red
  if (layer == 9) { return vec3f(0.10, 0.15, 0.05) * (0.8 + 0.4 * var_); }                                              // broom
  if (layer == 10) { return mix(vec3f(0.05, 0.09, 0.035), vec3f(0.22, 0.06, 0.05), ss(0.6, 0.9, id)); }                 // bramble
  return vec3f(0.07, 0.13, 0.04);                                                                                         // nettle
}

@fragment
fn fs(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  let tx = textureSample(tLeaf, sRepeat, vec2f(i.uv.x, 1.0 - i.uv.y), i32(i.info.x));
  let a = sat((tx.a - 0.35) / max(fwidth(tx.a), 1e-4) * 0.5 + 0.5);
  if (a < ALPHA_CUT) { discard; }
  let layer = i32(i.info.x + 0.5);
  var alb = coverColor(layer, i.info.y, i.info.w, i.env.z, i.env.x, i.t, tx.g) * (0.65 + 0.45 * tx.r);
  alb = mix(vec3f(0.1, 0.08, 0.05), alb, mix(1.0, tx.b, 0.7));
  let p = i.wp;
  var n = normalize(i.n);
  let V = normalize(F.camPos.xyz - p);
  let L = F.sunDir.xyz;
  let vis = sunVisibility(p, vec3f(0.0, 1.0, 0.0), viewDepthOf(p), ign(i.cp.xy));
  let E = sunIlluminance(p) * vis;
  // self-shadowing towards the base of the tuft, and darker under the canopy
  let ao = mix(0.25, 1.0, i.t) * mix(0.35, 1.0, i.env.w) * mix(1.0, 0.65, i.env.y);
  let ndl = sat(dot(n, L) * 0.6 + 0.4);
  var c = alb / PI * (E * ndl * mix(0.5, 1.0, i.t) + skyIrradiance(n) * ao);
  let back = pow(sat(dot(-V, L)), 4.0);
  c += alb * vec3f(1.1, 1.0, 0.5) / PI * E * back * 0.9 * i.t;
  c = applyAtmosphere(c, p, i.cp.xy);
  return vec4f(c, a);
}
