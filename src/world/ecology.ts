// Ecological factor maps on a 4 m grid over the detailed region.
//
// Land cover follows rules typical of the Cantal mountains rather than random noise:
//  - forest mostly on steep valley sides and north-facing slopes (ubac), up to a local treeline (~1350–1450 m,
//    lowered by centuries of summer grazing),
//  - open pastures (estives) on gentle upper slopes, plateaux and ridges; mat-grass / heath at the highest levels,
//  - hay meadows on flat valley floors,
//  - field parcels (Voronoi cells) give straight-edged forest/pasture boundaries, as in a real cadastre,
//  - some parcels were planted with Norway spruce (enrésinement) — regular, dark blocks,
//  - moisture from contributing area and slope (topographic wetness index) plus stream proximity.

import { WORLD } from '../core/config';
import { fbm2, hash2f } from '../core/rng';
import { clamp, smoothstep } from '../core/math';
import { Grid } from './heightfield';
import { Hydrology } from './hydrology';

export interface EcoMaps {
  size: number;
  spacing: number;
  origin: number;
  height: Float32Array;
  slope: Float32Array; // tan
  north: Float32Array; // -1 south-facing .. 1 north-facing
  east: Float32Array;
  convex: Float32Array; // m above local mean (positive = ridge)
  moisture: Float32Array;
  forest: Float32Array;
  grassType: Float32Array; // 0 high mat-grass/heath, 0.5 pasture, 1 meadow
  rock: Float32Array;
  plantation: Uint8Array;
  parcelId: Uint32Array;
  parcelEdge: Float32Array; // distance to parcel boundary (m)
  streamDist: Float32Array;
  streamWidth: Float32Array;
  pathDist: Float32Array;
  treeline: Float32Array;
}

const PARCEL = 230; // mean parcel size (m)

export function parcelAt(x: number, z: number, seed: number): { id: number; edge: number; cx: number; cz: number } {
  const gx = Math.floor(x / PARCEL), gz = Math.floor(z / PARCEL);
  let d1 = 1e18, d2 = 1e18, id = 0, cx = 0, cz = 0;
  for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const ix = gx + i, iz = gz + j;
    const sx = (ix + 0.15 + 0.7 * hash2f(ix, iz, seed + 11)) * PARCEL;
    const sz = (iz + 0.15 + 0.7 * hash2f(ix, iz, seed + 12)) * PARCEL;
    const d = (x - sx) * (x - sx) + (z - sz) * (z - sz);
    if (d < d1) { d2 = d1; d1 = d; id = ((ix & 0xffff) << 16) | (iz & 0xffff); cx = sx; cz = sz; }
    else if (d < d2) d2 = d;
  }
  // distance to the Voronoi edge ≈ (d2 - d1) / (2 * |s2 - s1|); approximated with the sqrt difference
  const edge = (Math.sqrt(d2) - Math.sqrt(d1)) * 0.5;
  return { id: id >>> 0, edge, cx, cz };
}

export function buildEco(detail: Grid, hy: Hydrology, stream: { dist: Float32Array; width: Float32Array }, seed: number): EcoMaps {
  const E = WORLD.ecoSize;
  const sp = (WORLD.detailHalf * 2) / E;
  const n = E * E;
  const m: EcoMaps = {
    size: E, spacing: sp, origin: -WORLD.detailHalf,
    height: new Float32Array(n), slope: new Float32Array(n), north: new Float32Array(n), east: new Float32Array(n),
    convex: new Float32Array(n), moisture: new Float32Array(n), forest: new Float32Array(n), grassType: new Float32Array(n),
    rock: new Float32Array(n), plantation: new Uint8Array(n), parcelId: new Uint32Array(n), parcelEdge: new Float32Array(n),
    streamDist: stream.dist, streamWidth: stream.width, pathDist: new Float32Array(n).fill(64), treeline: new Float32Array(n),
  };
  const H = (x: number, z: number) => detail.bilinear(x, z);
  const hyArea = (x: number, z: number) => {
    const gi = Math.round((x - hy.origin) / hy.spacing), gj = Math.round((z - hy.origin) / hy.spacing);
    const S = hy.size;
    if (gi < 0 || gj < 0 || gi >= S || gj >= S) return 64;
    return hy.area[gj * S + gi];
  };
  // pass 1: terrain factors
  for (let j = 0; j < E; j++) {
    const z = -WORLD.detailHalf + j * sp;
    for (let i = 0; i < E; i++) {
      const x = -WORLD.detailHalf + i * sp;
      const k = j * E + i;
      const h = H(x, z);
      const e = 6;
      const hx = (H(x + e, z) - H(x - e, z)) / (2 * e), hz = (H(x, z + e) - H(x, z - e)) / (2 * e);
      const ts = Math.hypot(hx, hz);
      m.height[k] = h;
      m.slope[k] = ts;
      // north = -Z. downslope direction = -grad; facing north when downslope points to -z (hz > 0)
      const inv = ts > 1e-4 ? 1 / ts : 0;
      m.north[k] = hz * inv * Math.min(1, ts / 0.15);
      m.east[k] = -hx * inv * Math.min(1, ts / 0.15);
      const r = 30;
      const ring = (H(x + r, z) + H(x - r, z) + H(x, z + r) + H(x, z - r)) * 0.25;
      m.convex[k] = h - ring;
    }
  }
  // pass 2: land cover
  for (let j = 0; j < E; j++) {
    const z = -WORLD.detailHalf + j * sp;
    for (let i = 0; i < E; i++) {
      const x = -WORLD.detailHalf + i * sp;
      const k = j * E + i;
      const h = m.height[k], ts = m.slope[k], nth = m.north[k], cv = m.convex[k];
      // moisture: TWI + stream proximity
      const A = hyArea(x, z);
      const twi = Math.log(A / (8 * Math.max(ts, 0.01)));
      let moist = clamp((twi - 6.5) / 7, 0, 1);
      moist = Math.max(moist, smoothstep(30, 0, m.streamDist[k]) * 0.9);
      moist = clamp(moist + 0.12 * nth - 0.15 * clamp(cv / 6, -1, 1), 0, 1);
      m.moisture[k] = moist;
      // parcels
      const pc = parcelAt(x, z, seed);
      m.parcelId[k] = pc.id;
      m.parcelEdge[k] = pc.edge;
      const pr = hash2f(pc.id & 0xffff, pc.id >>> 16, seed + 21);
      const pBias = (pr - 0.5) * 0.5;
      // treeline (grazing-lowered), higher on sheltered north slopes
      const tl = 1370 + 70 * (fbm2(x / 2200, z / 2200, seed + 31, 3) - 0.5) * 2 + 45 * nth - 30 * clamp(cv / 8, -1, 1);
      m.treeline[k] = tl;
      const fa = smoothstep(tl + 25, tl - 80, h);
      const fs = smoothstep(0.16, 0.48, ts);
      const fr = smoothstep(1.45, 1.0, ts);
      const floorM = smoothstep(0.13, 0.05, ts) * smoothstep(1320, 1180, h);
      const nse = (fbm2(x / 380, z / 380, seed + 41, 3) - 0.5) * 0.5;
      let score = (0.08 + 0.5 * fs + 0.27 * (0.5 + 0.5 * nth) + pBias + nse) * fa * fr * (1 - 0.85 * floorM);
      // plantations: some mid-altitude parcels on gentle-moderate slopes
      const plant = pr < 0.11 && h > 950 && h < 1330 && ts < 0.65 && pc.edge > 5 ? 1 : 0;
      if (plant) score = Math.max(score, 0.9 * fr);
      m.plantation[k] = plant;
      let forest = smoothstep(0.34, 0.5, score);
      // some parcels are kept open (grazed): their forest edge is the straight parcel boundary
      if (pr > 0.86 && !plant) forest = 0;
      m.forest[k] = forest;
      // grassland type
      const meadow = floorM * smoothstep(1250, 1100, h) * (0.6 + 0.4 * moist);
      const high = Math.max(smoothstep(1420, 1600, h), smoothstep(3, 9, cv) * smoothstep(1250, 1400, h));
      m.grassType[k] = clamp(0.5 + 0.5 * meadow - 0.5 * high, 0, 1);
      // large-scale rockiness: summit areas, ridge crests, cliff bands
      m.rock[k] = clamp(smoothstep(1.0, 1.5, ts) + smoothstep(1650, 1780, h) * 0.25 + smoothstep(4, 12, cv) * smoothstep(0.5, 0.9, ts) * 0.4, 0, 1);
    }
  }
  return m;
}

/** pack into two rgba8 textures for the GPU (layout documented in shaders/scene.wgsl) */
export function packEco(m: EcoMaps): { a: Uint8Array; b: Uint8Array } {
  const n = m.size * m.size;
  const a = new Uint8Array(n * 4), b = new Uint8Array(n * 4);
  const q = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
  for (let k = 0; k < n; k++) {
    a[k * 4] = q(m.moisture[k]);
    a[k * 4 + 1] = q(m.forest[k]);
    a[k * 4 + 2] = q(m.grassType[k]);
    a[k * 4 + 3] = q(m.rock[k]);
    b[k * 4] = q(Math.min(m.streamDist[k], 16) / 16);
    b[k * 4 + 1] = q(Math.min(m.streamWidth[k], 8) / 8);
    b[k * 4 + 2] = q(Math.min(m.pathDist[k], 16) / 16);
    b[k * 4 + 3] = m.plantation[k] ? 255 : 0;
  }
  return { a, b };
}
