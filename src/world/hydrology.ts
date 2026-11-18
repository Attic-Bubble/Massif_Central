// Drainage analysis on a coarse copy of the heightmap, then ravine + stream carving on the detail grid.
//  1. priority-flood depression filling (Barnes et al. 2014, with epsilon) -> every cell drains out
//  2. D8 steepest descent + flow accumulation (contributing area)
//  3. channel network = cells above an area threshold, traced into smoothed polylines
//  4. ravines (V-shaped, depth ~ A^0.35 * slope) and stream channels carved into the detail grid
// The result is a dendritic, drainage-consistent network of side ravines and real stream courses.

import { Grid } from './heightfield';

export interface StreamPoint { x: number; z: number; area: number; slope: number }
export interface Hydrology {
  size: number;
  spacing: number;
  origin: number;
  filled: Float32Array;
  area: Float32Array; // contributing area, m²
  chains: StreamPoint[][];
  /** stream channels only (area above the visible-water threshold) */
  maxArea: number;
}

const A_RAVINE = 16000; // m² — channels that carve ravines
export const A_STREAM = 120000; // m² — channels that carry visible water

class MinHeap {
  keys: Float64Array; vals: Int32Array; n = 0;
  constructor(cap: number) { this.keys = new Float64Array(cap); this.vals = new Int32Array(cap); }
  push(k: number, v: number) {
    let i = this.n++;
    const K = this.keys, V = this.vals;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (K[p] <= k) break;
      K[i] = K[p]; V[i] = V[p]; i = p;
    }
    K[i] = k; V[i] = v;
  }
  pop(): number {
    const K = this.keys, V = this.vals;
    const top = V[0];
    const k = K[--this.n], v = V[this.n];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= this.n) break;
      if (c + 1 < this.n && K[c + 1] < K[c]) c++;
      if (K[c] >= k) break;
      K[i] = K[c]; V[i] = V[c]; i = c;
    }
    K[i] = k; V[i] = v;
    return top;
  }
}

export function analyseDrainage(detail: Grid): Hydrology {
  const f = Math.max(1, Math.round(8 / detail.spacing));
  const S = detail.size / f;
  const sp = detail.spacing * f;
  const origin = detail.origin + (f - 1) * detail.spacing * 0.5;
  const H = new Float32Array(S * S);
  for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
    let s = 0;
    for (let b = 0; b < f; b++) for (let a = 0; a < f; a++) s += detail.data[(j * f + b) * detail.size + i * f + a];
    H[j * S + i] = s / (f * f);
  }
  // ---- priority flood
  const filled = new Float32Array(H);
  const seen = new Uint8Array(S * S);
  const order = new Int32Array(S * S);
  const heap = new MinHeap(S * S);
  for (let i = 0; i < S; i++) {
    for (const c of [i, (S - 1) * S + i, i * S, i * S + S - 1]) if (!seen[c]) { seen[c] = 1; heap.push(H[c], c); }
  }
  const DX = [1, -1, 0, 0, 1, 1, -1, -1], DZ = [0, 0, 1, -1, 1, -1, 1, -1];
  let k = 0;
  while (heap.n) {
    const c = heap.pop();
    order[k++] = c;
    const ci = c % S, cj = (c / S) | 0;
    for (let d = 0; d < 8; d++) {
      const ni = ci + DX[d], nj = cj + DZ[d];
      if (ni < 0 || nj < 0 || ni >= S || nj >= S) continue;
      const n = nj * S + ni;
      if (seen[n]) continue;
      seen[n] = 1;
      const v = filled[n] <= filled[c] ? filled[c] + 1e-3 : filled[n];
      filled[n] = v;
      heap.push(v, n);
    }
  }
  // ---- D8 + accumulation
  const down = new Int32Array(S * S).fill(-1);
  for (let j = 1; j < S - 1; j++) for (let i = 1; i < S - 1; i++) {
    const c = j * S + i;
    let best = 0, bn = -1;
    for (let d = 0; d < 8; d++) {
      const n = (j + DZ[d]) * S + i + DX[d];
      const drop = (filled[c] - filled[n]) / (d < 4 ? 1 : 1.41421);
      if (drop > best) { best = drop; bn = n; }
    }
    down[c] = bn;
  }
  const area = new Float32Array(S * S).fill(sp * sp);
  for (let q = S * S - 1; q >= 0; q--) {
    const c = order[q];
    const d = down[c];
    if (d >= 0) area[d] += area[c];
  }
  // ---- channel chains
  const isCh = (c: number) => area[c] >= A_RAVINE;
  const hasUp = new Uint8Array(S * S);
  for (let c = 0; c < S * S; c++) if (isCh(c) && down[c] >= 0) hasUp[down[c]] = 1;
  const visited = new Uint8Array(S * S);
  const chains: StreamPoint[][] = [];
  let maxArea = 0;
  // process heads in descending elevation so main stems are traced first from the top
  for (let q = S * S - 1; q >= 0; q--) {
    const c0 = order[q];
    if (!isCh(c0) || hasUp[c0] || visited[c0]) continue;
    const pts: { i: number; j: number; a: number; h: number }[] = [];
    let c = c0;
    for (;;) {
      pts.push({ i: c % S, j: (c / S) | 0, a: area[c], h: filled[c] });
      if (visited[c]) break; // joined an existing chain: keep the junction point
      visited[c] = 1;
      const d = down[c];
      if (d < 0) break;
      c = d;
    }
    if (pts.length < 3) continue;
    // smooth positions (keep the ends) to remove the D8 zig-zag
    let xs = pts.map((p) => p.i), zs = pts.map((p) => p.j);
    for (let it = 0; it < 3; it++) {
      const nx = xs.slice(), nz = zs.slice();
      for (let m = 1; m < pts.length - 1; m++) {
        nx[m] = (xs[m - 1] + 2 * xs[m] + xs[m + 1]) * 0.25;
        nz[m] = (zs[m - 1] + 2 * zs[m] + zs[m + 1]) * 0.25;
      }
      xs = nx; zs = nz;
    }
    const chain: StreamPoint[] = [];
    for (let m = 0; m < pts.length; m++) {
      const m0 = Math.max(0, m - 2), m1 = Math.min(pts.length - 1, m + 2);
      const dist = Math.max(1, Math.hypot(xs[m1] - xs[m0], zs[m1] - zs[m0]) * sp);
      const slope = Math.max(0, (pts[m0].h - pts[m1].h) / dist);
      chain.push({ x: origin + xs[m] * sp, z: origin + zs[m] * sp, area: pts[m].a, slope });
      if (pts[m].a > maxArea) maxArea = pts[m].a;
    }
    chains.push(chain);
  }
  return { size: S, spacing: sp, origin, filled, area, chains, maxArea };
}

function ravineParams(a: number, slope: number) {
  const km = a / 1e6;
  const steep = Math.min(1, Math.max(0, (slope - 0.02) / 0.22));
  const sf = steep * steep * (3 - 2 * steep);
  const depth = (2.0 + 10 * Math.pow(km, 0.33)) * (0.25 + 0.75 * sf) * Math.min(1, km / 0.04 + 0.2);
  const width = Math.min(80, 12 + 30 * Math.pow(km, 0.42)) * (1.6 - 0.6 * sf);
  const chW = a >= A_STREAM ? Math.min(5.5, 0.55 + 1.5 * Math.sqrt(km)) : 0;
  const chD = a >= A_STREAM ? 0.35 + 0.3 * Math.log10(1 + km * 10) : 0;
  return { depth, width, chW, chD };
}

/** Carves ravines and channels into the detail heightmap (in place) and fills the stream distance maps
 *  (distance to the nearest channel centre in metres, and that channel's half width) on an eco grid. */
export function carveStreams(detail: Grid, hy: Hydrology, eco: { size: number; spacing: number; origin: number; dist: Float32Array; width: Float32Array }) {
  const N = detail.size, sp = detail.spacing, o = detail.origin;
  const carve = new Float32Array(N * N);
  for (const chain of hy.chains) {
    for (let m = 0; m < chain.length - 1; m++) {
      const A = chain[m], B = chain[m + 1];
      const pa = ravineParams(A.area, A.slope), pb = ravineParams(B.area, B.slope);
      const R = Math.max(pa.width, pb.width);
      const x0 = Math.min(A.x, B.x) - R, x1 = Math.max(A.x, B.x) + R;
      const z0 = Math.min(A.z, B.z) - R, z1 = Math.max(A.z, B.z) + R;
      const i0 = Math.max(0, Math.floor((x0 - o) / sp)), i1 = Math.min(N - 1, Math.ceil((x1 - o) / sp));
      const j0 = Math.max(0, Math.floor((z0 - o) / sp)), j1 = Math.min(N - 1, Math.ceil((z1 - o) / sp));
      const bx = B.x - A.x, bz = B.z - A.z, bb = Math.max(1e-6, bx * bx + bz * bz);
      for (let j = j0; j <= j1; j++) {
        const z = o + j * sp;
        for (let i = i0; i <= i1; i++) {
          const x = o + i * sp;
          let t = ((x - A.x) * bx + (z - A.z) * bz) / bb;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const dx = x - A.x - bx * t, dz = z - A.z - bz * t;
          const d = Math.sqrt(dx * dx + dz * dz);
          const w = pa.width + (pb.width - pa.width) * t;
          if (d >= w) continue;
          const u = 1 - d / w;
          const dep = pa.depth + (pb.depth - pa.depth) * t;
          let c = dep * Math.pow(u, 1.7);
          const cw = pa.chW + (pb.chW - pa.chW) * t;
          if (cw > 0) {
            const cd = pa.chD + (pb.chD - pa.chD) * t;
            const r = d / (cw * 1.35);
            if (r < 1) c += cd * (1 - r * r * r * r);
          }
          const k = j * N + i;
          if (c > carve[k]) carve[k] = c;
        }
      }
    }
  }
  for (let k = 0; k < N * N; k++) detail.data[k] -= carve[k];

  // stream distance field on the eco grid (only visible-water channels)
  const E = eco.size, es = eco.spacing, eo = eco.origin;
  eco.dist.fill(64);
  eco.width.fill(0);
  const RANGE = 24;
  for (const chain of hy.chains) {
    for (let m = 0; m < chain.length - 1; m++) {
      const A = chain[m], B = chain[m + 1];
      if (B.area < A_STREAM) continue;
      const wa = ravineParams(Math.max(A.area, A_STREAM), A.slope).chW, wb = ravineParams(B.area, B.slope).chW;
      const x0 = Math.min(A.x, B.x) - RANGE, x1 = Math.max(A.x, B.x) + RANGE;
      const z0 = Math.min(A.z, B.z) - RANGE, z1 = Math.max(A.z, B.z) + RANGE;
      const i0 = Math.max(0, Math.floor((x0 - eo) / es)), i1 = Math.min(E - 1, Math.ceil((x1 - eo) / es));
      const j0 = Math.max(0, Math.floor((z0 - eo) / es)), j1 = Math.min(E - 1, Math.ceil((z1 - eo) / es));
      const bx = B.x - A.x, bz = B.z - A.z, bb = Math.max(1e-6, bx * bx + bz * bz);
      for (let j = j0; j <= j1; j++) {
        const z = eo + j * es;
        for (let i = i0; i <= i1; i++) {
          const x = eo + i * es;
          let t = ((x - A.x) * bx + (z - A.z) * bz) / bb;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const d = Math.hypot(x - A.x - bx * t, z - A.z - bz * t);
          const k = j * E + i;
          if (d < eco.dist[k]) { eco.dist[k] = d; eco.width[k] = wa + (wb - wa) * t; }
        }
      }
    }
  }
}
