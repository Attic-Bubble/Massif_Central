// Rule-based placement of trees, saplings, deadwood and rocks (deterministic from the seed).
//
// Trees compete: every candidate (jittered grid, 3.4 m) gets a species from local suitability, a size from
// site quality, and a priority; a candidate survives only if no stronger neighbour's crown overlaps it.
// This gives natural spacing, dense interiors, clearings where suitability drops, and stunted trees near
// the treeline. Spruce plantations are planted in straight rows on their parcels.

import { WORLD } from '../core/config';
import { hash2f, hash2u, vnoise2 } from '../core/rng';
import { smoothstep } from '../core/math';
import { EcoMaps } from '../world/ecology';
import { NSPECIES, Species, VARIANTS } from './treeGen';

export const MODEL = {
  tree: (sp: number, v: number) => sp * VARIANTS + v,
  rock: (v: number) => NSPECIES * VARIANTS + v,
  dead: (v: number) => NSPECIES * VARIANTS + 4 + v,
  count: NSPECIES * VARIANTS + 4 + 3,
};

export interface Placement {
  /** 4 x 32-bit per instance: x f32, z f32, scale f32, packed u32 (model 8 | rot 8 | tint 8 | extra 8) */
  data: ArrayBuffer;
  count: number;
  perModel: Uint32Array;
  bySpecies: number[];
}

export interface PlaceOpts { radii: number[]; exclusions: { x: number; z: number; r: number }[]; paths: (x: number, z: number) => number }

const gauss = (x: number, m: number, s: number) => Math.exp(-((x - m) * (x - m)) / (2 * s * s));

export function placeVegetation(eco: EcoMaps, seed: number, o: PlaceOpts): Placement {
  const E = eco.size, es = eco.spacing;
  const half = WORLD.detailHalf - 40;
  const CELL = 3.4;
  const NC = Math.floor((half * 2) / CELL);
  const out: number[] = [];
  const packed: number[] = [];
  const perModel = new Uint32Array(MODEL.count);
  const bySpecies = new Array(NSPECIES).fill(0);
  const push = (x: number, z: number, scale: number, model: number, rot: number, tint: number, extra: number) => {
    // packed bits stay in an integer array: bit-casting through a JS number would not preserve NaN payloads
    packed.push(((model & 255) | ((Math.floor(rot * 255.99) & 255) << 8) | ((Math.floor(tint * 255.99) & 255) << 16) | ((extra & 255) << 24)) >>> 0);
    out.push(x, z, scale);
    perModel[model]++;
  };
  const ecoIdx = (x: number, z: number) => {
    const i = Math.round((x + WORLD.detailHalf) / es), j = Math.round((z + WORLD.detailHalf) / es);
    return Math.max(0, Math.min(E - 1, j)) * E + Math.max(0, Math.min(E - 1, i));
  };
  const excluded = (x: number, z: number, pad: number) => {
    for (const e of o.exclusions) if ((x - e.x) ** 2 + (z - e.z) ** 2 < (e.r + pad) ** 2) return true;
    return false;
  };

  // ---- per-candidate evaluation
  const TILE = 192, M = 3;
  const W = TILE + 2 * M;
  const cModel = new Int16Array(W * W), cX = new Float32Array(W * W), cZ = new Float32Array(W * W);
  const cR = new Float32Array(W * W), cP = new Float32Array(W * W), cS = new Float32Array(W * W), cT = new Float32Array(W * W);
  const acc = new Uint8Array(W * W);

  const wBuf = new Float64Array(NSPECIES);
  const evaluate = (ci: number, cj: number, w: number) => {
    cModel[w] = -1;
    let x = -half + (ci + 0.15 + 0.7 * hash2f(ci, cj, seed + 101)) * CELL;
    let z = -half + (cj + 0.15 + 0.7 * hash2f(ci, cj, seed + 102)) * CELL;
    let k = ecoIdx(x, z);
    const plant = eco.plantation[k];
    if (plant) {
      // regular rows, rotated per parcel
      const pid = eco.parcelId[k];
      const ang = hash2f(pid & 0xffff, pid >>> 16, seed + 7) * Math.PI;
      const c = Math.cos(ang), s = Math.sin(ang), sp = 3.1;
      const u = c * x + s * z, v = -s * x + c * z;
      const ru = Math.round(u / sp) * sp + (hash2f(ci, cj, seed + 5) - 0.5) * 0.5, rv = Math.round(v / sp) * sp + (hash2f(ci, cj, seed + 6) - 0.5) * 0.5;
      x = c * ru - s * rv; z = s * ru + c * rv;
      k = ecoIdx(x, z);
    }
    const f = eco.forest[k], h = eco.height[k], ts = eco.slope[k], nth = eco.north[k];
    const moist = eco.moisture[k], tl = eco.treeline[k], sd = eco.streamDist[k], sw = eco.streamWidth[k];
    if (ts > 1.25 || eco.rock[k] > 0.65) return;
    if (sd < sw + 0.8) return;
    if (o.paths(x, z) < 2.2) return;
    if (excluded(x, z, 4)) return;
    const r = hash2f(ci, cj, seed + 103);
    // probability that this cell holds a tree
    const riparian = smoothstep(16, 3, sd) * smoothstep(1350, 1250, h) * (sw > 0 ? 1 : 0);
    const edge = smoothstep(0.05, 0.4, f) * smoothstep(0.85, 0.45, f);
    const scatter = 0.012 * smoothstep(0.55, 0.85, vnoise2(x / 160, z / 160, seed + 9)) * smoothstep(tl + 120, tl - 60, h) * (1 - eco.grassType[k] * 0.6);
    const pTree = plant ? 0.98 : f > 0.5 ? 0.93 * f : Math.max(edge * 0.35, riparian * 0.45, scatter);
    if (r > pTree) return;
    // species suitability
    const wS = wBuf;
    const patch = (s: number) => 0.4 + 1.2 * vnoise2(x / 210 + s * 7.1, z / 210 - s * 3.3, seed + 200 + s);
    const belowTL = smoothstep(tl + 60, tl - 40, h);
    wS[Species.Beech] = gauss(h, 1150, 260) * (0.7 + 0.6 * (1 - Math.abs(moist - 0.45))) * patch(0) * (0.35 + 0.65 * belowTL) * 1.25;
    wS[Species.Fir] = gauss(h, 1210, 190) * (0.25 + 1.1 * Math.max(nth, 0)) * (0.35 + moist) * patch(1) * belowTL * 0.95;
    wS[Species.Spruce] = plant ? 50 : gauss(h, 1250, 200) * 0.12 * patch(2) * belowTL;
    wS[Species.Pine] = (0.15 + Math.max(-nth, 0)) * (1.1 - moist) * smoothstep(1320, 1080, h) * (0.4 + Math.min(1, Math.max(0, eco.convex[k] / 6))) * patch(3) * 0.75 + (f < 0.5 ? 0.3 : 0);
    wS[Species.Birch] = (0.12 + edge * 1.6 + (f < 0.5 ? 0.9 : 0) + 0.5 * smoothstep(tl - 150, tl, h) + 0.3 * moist) * patch(4) * 0.55;
    wS[Species.Alder] = riparian * 5 + (moist > 0.75 ? 0.2 : 0) * smoothstep(1300, 1150, h);
    let tot = 0;
    for (const v of wS) tot += v;
    if (tot <= 1e-6) return;
    let pick = hash2f(ci, cj, seed + 104) * tot, sp = 0;
    for (; sp < NSPECIES - 1; sp++) { pick -= wS[sp]; if (pick <= 0) break; }
    // size from site quality: stunted towards the treeline and on poor, exposed soils
    const quality = smoothstep(tl + 80, tl - 260, h) * (0.75 + 0.25 * (1 - Math.min(1, Math.max(0, eco.convex[k] / 8))));
    let scale = (0.3 + 0.72 * quality) * (0.82 + 0.36 * hash2f(ci, cj, seed + 105));
    if (plant) scale = 0.72 + 0.12 * hash2f(ci, cj, seed + 106);
    if (f < 0.5 && !plant) scale *= 0.7 + 0.3 * hash2f(ci, cj, seed + 107);
    const variant = hash2u(ci, cj, seed + 108) % VARIANTS;
    const model = sp * VARIANTS + variant;
    cModel[w] = model;
    cX[w] = x; cZ[w] = z; cS[w] = scale;
    cR[w] = o.radii[model] * scale * (plant ? 0.55 : 0.62);
    cP[w] = scale + hash2f(ci, cj, seed + 109) * 0.35;
    // tint: autumn stage per tree (later at altitude, with noise), stored 0..1
    cT[w] = Math.min(1, Math.max(0, 0.35 + 0.45 * smoothstep(950, 1450, h) + (hash2f(ci, cj, seed + 110) - 0.5) * 0.55 + (vnoise2(x / 90, z / 90, seed + 11) - 0.5) * 0.4));
  };

  for (let tj = 0; tj < NC; tj += TILE) for (let ti = 0; ti < NC; ti += TILE) {
    for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) {
      const ci = ti + i - M, cj = tj + j - M;
      if (ci < 0 || cj < 0 || ci >= NC || cj >= NC) { cModel[j * W + i] = -1; continue; }
      evaluate(ci, cj, j * W + i);
    }
    acc.fill(0);
    for (let j = M; j < W - M; j++) for (let i = M; i < W - M; i++) {
      const w = j * W + i;
      if (cModel[w] < 0) continue;
      let ok = true;
      for (let b = -M; b <= M && ok; b++) for (let a = -M; a <= M; a++) {
        if (!a && !b) continue;
        const q = w + b * W + a;
        if (cModel[q] < 0 || cP[q] <= cP[w]) continue;
        const d2 = (cX[q] - cX[w]) ** 2 + (cZ[q] - cZ[w]) ** 2, rr = cR[q] + cR[w];
        if (d2 < rr * rr * 0.36) { ok = false; break; }
      }
      if (!ok) continue;
      acc[w] = 1;
      const ci = ti + i - M, cj = tj + j - M;
      push(cX[w], cZ[w], cS[w], cModel[w], hash2f(ci, cj, seed + 111), cT[w], Math.floor(hash2f(ci, cj, seed + 112) * 255));
      bySpecies[Math.floor(cModel[w] / VARIANTS)]++;
    }
    // ---- understory: saplings in gaps and at edges, deadwood, rocks
    for (let j = M; j < W - M; j++) for (let i = M; i < W - M; i++) {
      const ci = ti + i - M, cj = tj + j - M;
      const w = j * W + i;
      const x = -half + (ci + hash2f(ci, cj, seed + 301)) * CELL, z = -half + (cj + hash2f(ci, cj, seed + 302)) * CELL;
      const k = ecoIdx(x, z);
      const f = eco.forest[k], ts = eco.slope[k];
      const sd = eco.streamDist[k], sw = eco.streamWidth[k];
      const onPath = o.paths(x, z) < 2;
      const r = hash2f(ci, cj, seed + 303);
      // saplings (no canopy tree accepted in this cell or its 4-neighbours)
      const gap = !acc[w] && !acc[w - 1] && !acc[w + 1] && !acc[w - W] && !acc[w + W];
      if (gap && !onPath && ts < 1.0 && sd > sw + 1 && !excluded(x, z, 3)) {
        const edge = smoothstep(0.05, 0.4, f) * smoothstep(0.9, 0.5, f);
        const pS = (f > 0.5 ? 0.16 : 0) + edge * 0.25;
        if (r < pS) {
          const nth = eco.north[k];
          const wb = 1.2, wf = 0.6 + Math.max(nth, 0) * 0.8, wbi = edge * 1.5 + 0.2;
          const tot = wb + wf + wbi;
          const pk = hash2f(ci, cj, seed + 304) * tot;
          const sp = pk < wb ? Species.Beech : pk < wb + wf ? Species.Fir : Species.Birch;
          const v = hash2u(ci, cj, seed + 305) % VARIANTS;
          push(x, z, 0.07 + 0.22 * hash2f(ci, cj, seed + 306) ** 1.5, MODEL.tree(sp, v), hash2f(ci, cj, seed + 307), 0.3 + 0.4 * hash2f(ci, cj, seed + 308), 0);
          bySpecies[sp]++;
        }
      }
      // fallen trunks and stumps
      if (f > 0.6 && !onPath && ts < 0.8 && r > 0.993) {
        const v = eco.plantation[k] ? 2 : hash2u(ci, cj, seed + 310) % 2;
        // logs come to rest across the slope
        const gx = eco.east[k], gz = eco.north[k];
        const ang = Math.atan2(gz, gx) + Math.PI / 2 + (hash2f(ci, cj, seed + 311) - 0.5) * 0.8;
        push(x, z, 0.8 + 0.5 * hash2f(ci, cj, seed + 312), MODEL.dead(v), (ang / (Math.PI * 2) + 10) % 1, hash2f(ci, cj, seed + 313), 0);
      }
      // rocks: outcrops, scree under cliffs, boulders in pastures and in stream beds
      const rk = eco.rock[k];
      const pRock = rk * 0.12 + smoothstep(0.8, 1.2, ts) * 0.015 + 0.0008 + (sd < sw + 2.5 && sw > 0 ? 0.22 : 0);
      if (!onPath && hash2f(ci, cj, seed + 320) < pRock && !excluded(x, z, 2)) {
        const inStream = sd < sw + 2.5 && sw > 0;
        const big = !inStream && hash2f(ci, cj, seed + 321) < 0.2;
        const sc = inStream ? 0.25 + 0.5 * hash2f(ci, cj, seed + 322) : big ? 1.2 + 1.6 * hash2f(ci, cj, seed + 322) : 0.35 + 0.8 * hash2f(ci, cj, seed + 322);
        push(x, z, sc, MODEL.rock(hash2u(ci, cj, seed + 323) % 4), hash2f(ci, cj, seed + 324), hash2f(ci, cj, seed + 325), Math.floor((0.15 + 0.3 * hash2f(ci, cj, seed + 326)) * 255));
      }
    }
  }
  const n = packed.length;
  const data = new ArrayBuffer(n * 16);
  const fv = new Float32Array(data), uv = new Uint32Array(data);
  for (let i = 0; i < n; i++) { fv[i * 4] = out[i * 3]; fv[i * 4 + 1] = out[i * 3 + 1]; fv[i * 4 + 2] = out[i * 3 + 2]; uv[i * 4 + 3] = packed[i]; }
  return { data, count: n, perModel, bySpecies };
}
