// ---------------------------------------------------------------------------------------------
// veg_cull.wgsl — GPU-driven culling and LOD selection for trees, rocks and deadwood.
// One dispatch per view (camera or shadow cascade): every instance is tested against the view's
// frustum, assigned a LOD from its distance to the *camera* (so shadows match what is drawn),
// thinned by the density setting, and appended to a (view, model, lod) bucket. In LOD transition
// bands the instance goes to both LODs with complementary dither fades (no popping).
// finalize_main turns bucket counters into drawIndexedIndirect arguments.
// ---------------------------------------------------------------------------------------------
#include common

struct Inst { x: f32, z: f32, scale: f32, packed: u32 };
struct Model { radius: f32, height: f32, kind: f32, maxDist: f32 };  // kind 0 tree, 1 rock, 2 deadwood
struct CullU {
  planes: array<vec4f, 6>,
  cam: vec4f,          // camera position, view index
  lod: vec4f,          // lod0 end, lod1 end, impostor end, band fraction
  misc: vec4f,         // density, shadow view (1/0), instance count, terrain detail half
  world: vec4f,        // detailHalf, detailSpacing, farHalf, farSpacing
  world2: vec4f,       // detailSize, farSize, blend, propDist
};
@group(0) @binding(0) var<uniform> U: CullU;
@group(0) @binding(1) var<storage, read> inst: array<Inst>;
@group(0) @binding(2) var<storage, read> models: array<Model>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> visible: array<u32>;
@group(0) @binding(5) var<storage, read> buckets: array<vec2u>;   // (base, capacity) per bucket
@group(0) @binding(6) var tHD: texture_2d<f32>;
@group(0) @binding(7) var tHF: texture_2d<f32>;

const NLOD = 3u;

fn bil(t: texture_2d<f32>, n: i32, origin: f32, spacing: f32, p: vec2f) -> f32 {
  let gg = (p - vec2f(origin)) / spacing; let gf = floor(gg); let ii = vec2i(gf); let fr = gg - gf;
  let m = vec2i(n - 1);
  let a = textureLoad(t, clamp(ii, vec2i(0), m), 0).r; let b = textureLoad(t, clamp(ii + vec2i(1, 0), vec2i(0), m), 0).r;
  let c = textureLoad(t, clamp(ii + vec2i(0, 1), vec2i(0), m), 0).r; let d = textureLoad(t, clamp(ii + vec2i(1, 1), vec2i(0), m), 0).r;
  return a + (b - a) * fr.x + (c - a) * fr.y + (a - b - c + d) * fr.x * fr.y;
}
fn terrainH(p: vec2f) -> f32 {
  let e = max(abs(p.x), abs(p.y));
  let a0 = U.world.x - U.world.y * 2.0;
  let w = ss(a0, a0 - U.world2.z, e);
  let hf = bil(tHF, i32(U.world2.y), -U.world.z, U.world.w, p);
  if (w <= 0.0) { return hf; }
  return mix(hf, bil(tHD, i32(U.world2.x), -U.world.x, U.world.y, p), w);
}

fn emit(view: u32, model: u32, lod: u32, idx: u32, fade: f32, invert: bool) {
  let b = (view * arrayLength(&models) + model) * NLOD + lod;
  let slot = atomicAdd(&counters[b], 1u);
  let bc = buckets[b];
  if (slot >= bc.y) { return; }
  let f = u32(sat(fade) * 511.0) | select(0u, 512u, invert);
  visible[bc.x + slot] = idx | (f << 22u);
}

@compute @workgroup_size(64)
fn cull_main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(U.misc.z)) { return; }
  let it = inst[i];
  let model = it.packed & 255u;
  let md = models[model];
  // deterministic thinning by the vegetation density setting (trees only)
  let keep = f32((it.packed >> 24u) & 255u) / 255.0;
  if (md.kind < 0.5 && U.misc.x < 1.0 && keep > U.misc.x) { return; }
  let y = terrainH(vec2f(it.x, it.z));
  let r = md.radius * it.scale;
  let hgt = md.height * it.scale;
  let c = vec3f(it.x, y + hgt * 0.5, it.z);
  let rad = max(r, hgt * 0.5) * 1.15;
  for (var k = 0; k < 6; k++) {
    let p = U.planes[k];
    if (dot(p.xyz, c) + p.w < -rad) { return; }
  }
  let d = distance(c, U.cam.xyz);
  // small things disappear earlier; scale-aware LOD distances (saplings switch sooner)
  let sizeK = clamp(max(hgt, r * 2.0) / 22.0, 0.25, 1.4);
  let view = u32(U.cam.w);
  let shadow = U.misc.y > 0.5;
  if (md.kind > 0.5) {
    let maxD = md.maxDist * clamp(it.scale, 0.5, 2.0);
    if (d > maxD) { return; }
    emit(view, model, select(0u, 1u, d > maxD * 0.25 || shadow), i, 1.0, false);
    return;
  }
  let l0 = U.lod.x * sizeK; let l1 = U.lod.y * sizeK; let l2 = U.lod.z * mix(0.6, 1.0, sizeK);
  let band = U.lod.w;
  if (d > l2) { return; }
  // impostor fade-out at the far end
  if (d > l1) {
    var f = 1.0;
    if (d > l2 * 0.92) { f = 1.0 - (d - l2 * 0.92) / (l2 * 0.08); }
    if (d < l1 * (1.0 + band)) {
      let t = (d - l1) / (l1 * band);
      emit(view, model, 2u, i, t, false);
      emit(view, model, 1u, i, t, true);
      return;
    }
    emit(view, model, 2u, i, f, false);
    return;
  }
  // shadows: simplified mesh only close to the camera, impostors (facing the sun) beyond
  if (shadow) { emit(view, model, select(1u, 2u, d > l0 * 1.3), i, 1.0, false); return; }
  if (d > l0) {
    if (d < l0 * (1.0 + band)) {
      let t = (d - l0) / (l0 * band);
      emit(view, model, 1u, i, t, false);
      emit(view, model, 0u, i, t, true);
      return;
    }
    emit(view, model, 1u, i, 1.0, false);
    return;
  }
  emit(view, model, 0u, i, 1.0, false);
}

// mesh ranges per (model, lod): firstIndexA, countA, firstIndexB, countB ; baseVertex in meshBase
@group(0) @binding(8) var<storage, read> meshRange: array<vec4u>;
@group(0) @binding(9) var<storage, read> meshBase: array<u32>;
@group(0) @binding(10) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(64)
fn finalize_main(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  let nModels = arrayLength(&models);
  let total = arrayLength(&buckets);
  if (b >= total) { return; }
  let ml = b % (nModels * NLOD);
  let cnt = min(atomicLoad(&counters[b]), buckets[b].y);
  let r = meshRange[ml];
  let o = b * 10u;
  args[o + 0u] = r.y; args[o + 1u] = cnt; args[o + 2u] = r.x; args[o + 3u] = meshBase[ml]; args[o + 4u] = 0u;
  args[o + 5u] = r.w; args[o + 6u] = cnt; args[o + 7u] = r.z; args[o + 8u] = meshBase[ml]; args[o + 9u] = 0u;
  atomicStore(&counters[b], 0u);
}
