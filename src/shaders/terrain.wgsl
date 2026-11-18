// ---------------------------------------------------------------------------------------------
// terrain.wgsl — CDLOD terrain: instanced 64x64 grid patches, geomorphing between LOD levels,
// heights sampled from the detail/far heightmaps exactly like the CPU (heightfield.ts).
// ---------------------------------------------------------------------------------------------
#include scene

const G = 64.0;

struct VO {
  @builtin(position) cp: vec4f,
  @location(0) wp: vec3f,
  @location(1) @interpolate(flat) lod: f32,
  @location(2) morph: f32,
};

@vertex
fn vs(@location(0) gp: vec2u, @location(1) node: vec4f) -> VO {
  let g = vec2f(gp);
  let size = node.z;
  let lod = node.w;
  var xz = node.xy + g * (size / G);
  let range = F.lod.z * exp2(lod);
  let h0 = terrainHeight(xz);
  let d = distance(vec3f(xz.x, h0, xz.y), F.camPos.xyz);
  var k = sat((d - range * 0.68) / (range * 0.28));
  if (F.debug.z > 0.5) { k = 0.0; }
  let fr = fract(g * 0.5) * 2.0;
  xz -= fr * (size / G) * k;
  let h = terrainHeight(xz);
  var o: VO;
  o.wp = vec3f(xz.x, h, xz.y);
  o.cp = F.viewProj * vec4f(o.wp, 1.0);
  o.lod = lod;
  o.morph = k;
  return o;
}

// ------------------------------------------------------------------ material helpers
// tNoise: rg = gradient of h (encoded), b = height-like fbm, a = cellular (stones)
struct NS { h: f32, c: f32, g: vec2f };
fn nsamp(uv: vec2f) -> NS {
  let t = textureSample(tNoise, sRepeat, uv);
  var o: NS; o.h = t.b; o.c = t.a; o.g = (t.rg * 2.0 - 1.0);
  return o;
}
fn nsampBias(uv: vec2f, b: f32) -> NS {
  let t = textureSampleBias(tNoise, sRepeat, uv, b);
  var o: NS; o.h = t.b; o.c = t.a; o.g = (t.rg * 2.0 - 1.0);
  return o;
}
// triplanar: returns height-ish value and a world-space normal perturbation
struct TriOut { h: f32, c: f32, dn: vec3f };
fn triplanar(p: vec3f, n: vec3f, scale: f32) -> TriOut {
  var w = pow(abs(n), vec3f(4.0)); w /= (w.x + w.y + w.z);
  let x = nsamp(p.zy * scale); let y = nsamp(p.xz * scale + 0.37); let z = nsamp(p.xy * scale + 0.71);
  var o: TriOut;
  o.h = x.h * w.x + y.h * w.y + z.h * w.z;
  o.c = x.c * w.x + y.c * w.y + z.c * w.z;
  o.dn = vec3f(0.0, x.g.y, x.g.x) * w.x + vec3f(y.g.x, 0.0, y.g.y) * w.y + vec3f(z.g.x, z.g.y, 0.0) * w.z;
  return o;
}

fn ecoFar(p: vec2f, h: f32, slope: f32) -> vec4f {
  // outside the detailed map: land cover from altitude and slope only
  let tl = 1380.0 + 80.0 * gnoise2(p * (1.0 / 2500.0), 5u);
  let forest = ss(tl + 40.0, tl - 80.0, h) * ss(0.08, 0.3, slope) * ss(0.0, 0.3, gnoise2(p * (1.0 / 900.0), 6u) + 0.25);
  return vec4f(0.45, forest, select(0.5, 0.85, h < 1050.0), ss(0.7, 1.0, slope));
}

struct Surf { alb: vec3f, n: vec3f, rough: f32, f0: f32, ao: f32, water: f32 };

fn terrainSurface(p: vec3f, dist: f32, fragXY: vec2f) -> Surf {
  let xz = p.xz;
  let A = terrainAttrGrad(xz);
  var n = A.n;
  let slope = sqrt(max(0.0, 1.0 - n.y * n.y)) / max(n.y, 0.05); // tan(slope)
  let inDetail = detailWeight(xz);
  // (sampled unconditionally: implicit-derivative sampling must stay in uniform control flow)
  let eA = textureSample(tEcoA, sClamp, ecoUV(xz));
  let eB = textureSample(tEcoB, sClamp, ecoUV(xz));
  let eco = mix(ecoFar(xz, p.y, slope), eA, inDetail);
  let ecoB = mix(vec4f(1.0, 0.0, 1.0, 0.0), eB, inDetail);
  let moist = eco.r; let forest = eco.g; let grassType = eco.b; let rockEco = eco.a;
  let fade = ss(1400.0, 250.0, dist);    // fine detail fades out with distance
  let fade2 = ss(120.0, 18.0, dist);

  // multi-scale noise (scales chosen to avoid visible tiling)
  let N0 = nsamp(xz * (1.0 / 97.0));
  let N1 = nsamp(rot2(0.6) * xz * (1.0 / 23.0) + 0.21);
  let N2 = nsamp(rot2(1.7) * xz * (1.0 / 5.3) + 0.53);
  let N3 = nsampBias(rot2(2.9) * xz * (1.0 / 1.1) + 0.11, 0.0);
  let macroV = textureSample(tNoise, sRepeat, xz * (1.0 / 1450.0) + 0.3).b;

  // ---- grassland: straw-coloured mat grass on high pastures, greener grazed pasture, valley meadows
  let straw = vec3f(0.31, 0.25, 0.12);
  let dryGreen = vec3f(0.13, 0.15, 0.06);
  let green = vec3f(0.095, 0.14, 0.05);
  let heath = vec3f(0.17, 0.075, 0.045);   // bilberry turning red
  let heather = vec3f(0.13, 0.10, 0.065);
  var grass = mix(dryGreen, straw, ss(0.45, 1.0, N0.h * 0.6 + macroV * 0.5 + (1.0 - grassType) * 0.35 + ss(1350.0, 1650.0, p.y) * 0.35));
  grass = mix(grass, green, ss(0.55, 0.95, grassType + moist * 0.35 - N1.h * 0.25) * 0.85);
  let heathMask = ss(0.62, 0.8, N1.h * 0.7 + N0.c * 0.4) * (1.0 - grassType) * ss(1300.0, 1500.0, p.y) * (1.0 - moist) * 0.7;
  grass = mix(grass, mix(heath, heather, N2.h), heathMask * 0.85);
  grass *= 0.78 + 0.42 * N2.h * fade + 0.2 * (N3.h - 0.5) * fade2;

  // ---- forest floor: beech litter, moss, conifer needles, dark humus
  let litter = vec3f(0.15, 0.095, 0.05);
  let needles = vec3f(0.11, 0.07, 0.045);
  let moss = vec3f(0.07, 0.11, 0.035);
  let humus = vec3f(0.07, 0.05, 0.035);
  var floorC = mix(litter, needles, sat(ecoB.a + ss(0.6, 0.9, N0.h) * 0.4));
  floorC = mix(floorC, moss, ss(0.4, 0.75, N1.c * 0.6 + moist * 0.5) * 0.7);
  floorC = mix(floorC, vec3f(0.11, 0.085, 0.06), ss(0.3, 0.7, N2.c) * 0.35);
  floorC = mix(floorC, humus, ss(0.6, 0.9, N2.h) * 0.4);
  floorC *= 0.8 + 0.4 * N3.h * fade2;
  // seen from afar the floor is hidden by trees; until vegetation is drawn there this is the canopy tone
  let canopy = mix(vec3f(0.045, 0.06, 0.035), vec3f(0.22, 0.11, 0.03), ss(0.35, 0.75, N0.h * 0.7 + macroV * 0.5 - ecoB.a * 0.6));

  // ---- volcanic rock (triplanar), lichens, scree
  let T0 = triplanar(p, n, 1.0 / 9.0);
  let T1 = triplanar(p, n, 1.0 / 2.1);
  let basalt = vec3f(0.075, 0.075, 0.075);
  let andesite = vec3f(0.17, 0.16, 0.145);
  var rockC = mix(basalt, andesite, ss(0.35, 0.7, T0.h + macroV * 0.4 - 0.2));
  // layered flows: banding with height
  rockC *= 0.8 + 0.35 * fract(p.y * 0.17 + T0.h * 1.5) * ss(0.3, 0.7, T0.c);
  let lichen = ss(0.62, 0.8, T1.c * 0.7 + T0.h * 0.4) * (0.4 + 0.6 * sat(n.y + 0.5));
  rockC = mix(rockC, vec3f(0.32, 0.32, 0.27), lichen * 0.55);
  rockC = mix(rockC, vec3f(0.36, 0.22, 0.09), ss(0.8, 0.9, T1.c) * 0.25);
  rockC *= 0.7 + 0.5 * T1.h;
  let scree = vec3f(0.13, 0.125, 0.115) * (0.75 + 0.5 * N2.c);

  // ---- masks
  let rockBase = max(A.rock, rockEco);
  var rockM = ss(0.35, 0.65, rockBase + (N1.h - 0.5) * 0.55 + (T0.h - 0.5) * 0.35);
  rockM = max(rockM, ss(1.05, 1.35, slope));
  let screeM = ss(0.15, 0.45, rockBase + N0.c * 0.3) * (1.0 - rockM) * ss(0.45, 0.65, slope);
  let forestM = ss(0.35, 0.65, forest + (N1.h - 0.5) * 0.3);

  var alb = grass;
  alb = mix(alb, mix(floorC, canopy, ss(F.veg.w * 0.7, F.veg.w, dist)), forestM);
  alb = mix(alb, scree, screeM);
  alb = mix(alb, rockC, rockM);

  // paths (worn soil, stones)
  let pathM = ss(1.1, 0.55, ecoB.b * 16.0 + (N3.h - 0.5) * 0.5) * (1.0 - rockM);
  let mud = vec3f(0.13, 0.10, 0.07) * (0.8 + 0.4 * N2.c);
  alb = mix(alb, mud, pathM * 0.85);
  // trampled, nitrogen-rich ground around the buron
  let sd = distance(xz, F.site.xy);
  let siteM = ss(F.site.z, F.site.z * 0.3, sd) * (1.0 - rockM);
  alb = mix(alb, mix(vec3f(0.08, 0.13, 0.045), mud, ss(0.5, 0.8, N1.h)), siteM * 0.6);

  // stream channels: wet stones and water
  let sw = ecoB.g * 8.0;
  let sdist = ecoB.r * 16.0;
  let wet = ss(sw + 2.5, sw, sdist) * select(1.0, 0.0, sw <= 0.01);
  let water = ss(sw * 0.95, sw * 0.6, sdist + (N3.c - 0.5) * 0.6) * select(1.0, 0.0, sw <= 0.01);
  alb = mix(alb, alb * 0.6, wet * ss(400.0, 60.0, dist));
  let stones = vec3f(0.12, 0.115, 0.10) * (0.6 + 0.7 * N3.c);
  alb = mix(alb, stones, ss(sw * 1.4, sw * 0.7, sdist) * select(1.0, 0.0, sw <= 0.01) * ss(500.0, 80.0, dist));

  // normal perturbation
  var dn = vec3f(N1.g.x, 0.0, N1.g.y) * 0.12 + vec3f(N2.g.x, 0.0, N2.g.y) * 0.22 * fade + vec3f(N3.g.x, 0.0, N3.g.y) * 0.25 * fade2;
  dn = mix(dn, T0.dn * 0.45 + T1.dn * 0.35 * fade, rockM);
  n = normalize(n + dn * (1.0 - water));

  var s: Surf;
  s.alb = alb;
  s.n = n;
  s.rough = mix(mix(0.95, 0.7, rockM), 0.08, water);
  s.f0 = mix(0.03, 0.02, water);
  s.ao = mix(0.35, 1.0, A.open) * mix(1.0, 0.6, forestM * (1.0 - ss(F.veg.w * 0.7, F.veg.w, dist)));
  s.water = water;
  return s;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
  let fc = i.cp;
  let p = i.wp;
  let dist = distance(p, F.camPos.xyz);
  let s = terrainSurface(p, dist, fc.xy);
  let V = (F.camPos.xyz - p) / dist;
  let L = F.sunDir.xyz;
  let vd = viewDepthOf(p);
  let jit = ign(fc.xy);
  let vis = sunVisibility(p, s.n, vd, jit);
  let sunE = sunIlluminance(p) * vis;
  let ndl = sat(dot(s.n, L));
  let amb = skyIrradiance(s.n) * s.ao;
  var c = s.alb / PI * (sunE * ndl + amb);
  c += sunE * ggxSpec(s.n, V, L, s.rough, s.f0);
  if (s.water > 0.0) {
    let R = reflect(-V, s.n);
    let fr = fresnelSchlick(sat(dot(s.n, V)), 0.02);
    let skyR = mix(atmo.horizon.rgb, atmo.zenith.rgb, sat(R.y * 2.0)) * mix(0.35, 1.0, horizonShadow(p));
    c = mix(c, c * 0.4 + skyR * fr * 1.2, s.water);
  }
  let dv = i32(F.debug.x + 0.5);
  if (dv == 2) { return vec4f(vec3f(vis), 1.0); }
  if (dv == 3) { return vec4f(s.n * 0.5 + 0.5, 1.0); }
  if (dv == 4) { return vec4f(s.alb, 1.0); }
  if (dv == 5) { return vec4f(sunE * 0.1, 1.0); }
  if (dv == 6) { return vec4f(amb * 0.3, 1.0); }
  if (dv == 1) {
    let lc = array<vec3f, 9>(vec3f(1, 0, 0), vec3f(1, 0.5, 0), vec3f(1, 1, 0), vec3f(0, 1, 0), vec3f(0, 1, 1), vec3f(0, 0.4, 1), vec3f(0.5, 0, 1), vec3f(1, 0, 1), vec3f(1, 1, 1));
    c = mix(c, lc[min(u32(i.lod), 8u)] * luma(c) * 2.0, 0.5);
  }
  c = applyAtmosphere(c, p, fc.xy);
  return vec4f(c, 1.0);
}
