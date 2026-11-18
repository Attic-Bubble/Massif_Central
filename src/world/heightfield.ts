// CPU copy of the terrain heightmaps with queries that match the GPU sampling exactly
// (shaders/terrain_sample.wgsl uses the same bilinear taps and the same detail/far blend).

import { WORLD } from '../core/config';

export class Grid {
  constructor(
    readonly data: Float32Array,
    readonly size: number,
    readonly spacing: number,
    readonly origin: number, // world coordinate of sample 0 (same for x and z)
  ) {}

  at(i: number, j: number): number {
    const n = this.size - 1;
    i = i < 0 ? 0 : i > n ? n : i;
    j = j < 0 ? 0 : j > n ? n : j;
    return this.data[j * this.size + i];
  }

  bilinear(x: number, z: number): number {
    const gx = (x - this.origin) / this.spacing, gz = (z - this.origin) / this.spacing;
    const ix = Math.floor(gx), iz = Math.floor(gz);
    const fx = gx - ix, fz = gz - iz;
    const a = this.at(ix, iz), b = this.at(ix + 1, iz), c = this.at(ix, iz + 1), d = this.at(ix + 1, iz + 1);
    return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz;
  }
}

export class Heightfield {
  /** per 64x64-texel block min/max of the detail grid (for terrain node culling) */
  readonly blockMin: Float32Array;
  readonly blockMax: Float32Array;
  readonly blocks: number;
  readonly farBlockMin: Float32Array;
  readonly farBlockMax: Float32Array;
  readonly farBlocks: number;

  constructor(readonly detail: Grid, readonly far: Grid) {
    const B = 64;
    this.blocks = detail.size / B;
    this.blockMin = new Float32Array(this.blocks * this.blocks).fill(1e9);
    this.blockMax = new Float32Array(this.blocks * this.blocks).fill(-1e9);
    this.computeBlocks(detail, B, this.blocks, this.blockMin, this.blockMax);
    const FB = 16;
    this.farBlocks = far.size / FB;
    this.farBlockMin = new Float32Array(this.farBlocks * this.farBlocks).fill(1e9);
    this.farBlockMax = new Float32Array(this.farBlocks * this.farBlocks).fill(-1e9);
    this.computeBlocks(far, FB, this.farBlocks, this.farBlockMin, this.farBlockMax);
  }

  recomputeBlocks() {
    this.blockMin.fill(1e9); this.blockMax.fill(-1e9);
    this.computeBlocks(this.detail, 64, this.blocks, this.blockMin, this.blockMax);
  }

  private computeBlocks(g: Grid, B: number, nb: number, mn: Float32Array, mx: Float32Array) {
    const n = g.size, d = g.data;
    for (let j = 0; j < n; j++) {
      const bj = Math.min(nb - 1, Math.floor(j / B));
      for (let i = 0; i < n; i++) {
        const bi = Math.min(nb - 1, Math.floor(i / B));
        const v = d[j * n + i], k = bj * nb + bi;
        if (v < mn[k]) mn[k] = v;
        if (v > mx[k]) mx[k] = v;
      }
    }
  }

  /** weight of the detailed map at (x,z): 1 inside, 0 outside, smooth band at the edge */
  detailWeight(x: number, z: number): number {
    const e = Math.max(Math.abs(x), Math.abs(z));
    const a = WORLD.detailHalf - this.detail.spacing * 2, b = a - WORLD.detailBlend;
    const t = Math.min(1, Math.max(0, (e - a) / (b - a)));
    return t * t * (3 - 2 * t);
  }

  height(x: number, z: number): number {
    const w = this.detailWeight(x, z);
    if (w >= 1) return this.detail.bilinear(x, z);
    const hf = this.far.bilinear(x, z);
    if (w <= 0) return hf;
    return hf + (this.detail.bilinear(x, z) - hf) * w;
  }

  normal(x: number, z: number, e = 2): [number, number, number] {
    const hx = this.height(x + e, z) - this.height(x - e, z);
    const hz = this.height(x, z + e) - this.height(x, z - e);
    const l = Math.hypot(hx, 2 * e, hz);
    return [-hx / l, (2 * e) / l, -hz / l];
  }

  slope(x: number, z: number, e = 2): number {
    const n = this.normal(x, z, e);
    return Math.acos(Math.min(1, n[1]));
  }

  /** min/max height over a world-space square (conservative) */
  rangeOver(x0: number, z0: number, x1: number, z1: number): [number, number] {
    const g = this.detail;
    const inDetail = x0 >= -WORLD.detailHalf && z0 >= -WORLD.detailHalf && x1 <= WORLD.detailHalf && z1 <= WORLD.detailHalf;
    let mn = 1e9, mx = -1e9;
    const scan = (gr: Grid, B: number, nb: number, bmn: Float32Array, bmx: Float32Array) => {
      const span = gr.spacing * B;
      const bi0 = Math.max(0, Math.floor((x0 - gr.origin) / span)), bi1 = Math.min(nb - 1, Math.floor((x1 - gr.origin) / span));
      const bj0 = Math.max(0, Math.floor((z0 - gr.origin) / span)), bj1 = Math.min(nb - 1, Math.floor((z1 - gr.origin) / span));
      for (let j = bj0; j <= bj1; j++) for (let i = bi0; i <= bi1; i++) {
        const k = j * nb + i;
        if (bmn[k] < mn) mn = bmn[k];
        if (bmx[k] > mx) mx = bmx[k];
      }
    };
    if (inDetail) scan(g, 64, this.blocks, this.blockMin, this.blockMax);
    // the far map is always included (blend band / outside)
    if (!inDetail || Math.max(Math.abs(x0), Math.abs(x1), Math.abs(z0), Math.abs(z1)) > WORLD.detailHalf - WORLD.detailBlend - 8) {
      scan(this.far, 16, this.farBlocks, this.farBlockMin, this.farBlockMax);
    }
    if (mn > mx) { mn = 0; mx = 2000; }
    return [mn - 2, mx + 2];
  }
}
