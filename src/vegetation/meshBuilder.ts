// Vertex format shared by tree, rock and deadwood meshes (24 bytes):
//   pos f32x3 | normal snorm8x3 + flex snorm8 | uv unorm16x2 | material, phase, rand, layer (unorm8x4)
// flex: 0 at the trunk base .. 1 at branch tips (wind sway weight)
// material: 0 bark/wood, 1 leaf card, 2 rock

export type V3 = [number, number, number];
export const VSTRIDE = 24;

export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scl = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
export const nrm = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const lerp3 = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
/** rotate v around unit axis k by angle a (Rodrigues) */
export const rotAxis = (v: V3, k: V3, a: number): V3 => {
  const c = Math.cos(a), s = Math.sin(a), d = dot(k, v) * (1 - c);
  const x = crs(k, v);
  return [v[0] * c + x[0] * s + k[0] * d, v[1] * c + x[1] * s + k[1] * d, v[2] * c + x[2] * s + k[2] * d];
};
export const perp = (v: V3): V3 => nrm(Math.abs(v[1]) < 0.9 ? crs(v, [0, 1, 0]) : crs(v, [1, 0, 0]));

export class MeshBuilder {
  pos: number[] = [];
  nor: number[] = [];
  uv: number[] = [];
  misc: number[] = [];
  flex: number[] = [];
  idxA: number[] = []; // bark / wood / rock
  idxB: number[] = []; // leaf cards
  minY = 1e9; maxY = -1e9; maxR = 0;

  get nv() { return this.pos.length / 3; }

  v(p: V3, n: V3, u: number, w: number, flex: number, mat: number, phase: number, rnd: number, layer: number): number {
    this.pos.push(p[0], p[1], p[2]);
    this.nor.push(n[0], n[1], n[2]);
    this.uv.push(u, w);
    this.flex.push(flex);
    this.misc.push(mat, phase, rnd, layer);
    if (p[1] < this.minY) this.minY = p[1];
    if (p[1] > this.maxY) this.maxY = p[1];
    const r = Math.hypot(p[0], p[2]);
    if (r > this.maxR) this.maxR = r;
    return this.nv - 1;
  }

  /** tube along a polyline with per-point radius and flex (parallel transport frames). uv.y in metres/2 */
  tube(pts: V3[], rad: number[], flex: number[], sides: number, phase: number, capTip = true, uvScale = 1) {
    const rings: number[][] = [];
    let s = 0;
    let t0 = nrm(sub(pts[1], pts[0]));
    let nx = perp(t0);
    for (let i = 0; i < pts.length; i++) {
      const t = nrm(sub(pts[Math.min(i + 1, pts.length - 1)], pts[Math.max(i - 1, 0)]));
      // parallel transport the normal
      const b = crs(t0, t);
      const bl = len(b);
      if (bl > 1e-5) nx = rotAxis(nx, scl(b, 1 / bl), Math.asin(Math.min(1, bl)));
      t0 = t;
      const bx = crs(t, nx);
      if (i > 0) s += len(sub(pts[i], pts[i - 1]));
      const ring: number[] = [];
      for (let k = 0; k <= sides; k++) {
        const a = (k / sides) * Math.PI * 2;
        const d: V3 = add(scl(nx, Math.cos(a)), scl(bx, Math.sin(a)));
        ring.push(this.v(add(pts[i], scl(d, rad[i])), d, (k / sides) * uvScale, s * 0.5, flex[i], 0, phase, 0.5, 0));
      }
      rings.push(ring);
    }
    for (let i = 0; i < rings.length - 1; i++) for (let k = 0; k < sides; k++) {
      const a = rings[i][k], b = rings[i][k + 1], c = rings[i + 1][k], d = rings[i + 1][k + 1];
      this.idxA.push(a, c, b, b, c, d);
    }
    if (capTip) {
      const e = pts.length - 1;
      const tip = this.v(pts[e], nrm(sub(pts[e], pts[e - 1])), 0.5, s * 0.5, flex[e], 0, phase, 0.5, 0);
      for (let k = 0; k < sides; k++) this.idxA.push(rings[e][k], tip, rings[e][k + 1]);
    }
  }

  /** two-sided card: base point, width axis (half-width vector), height axis (full height vector).
   *  `bend` curls the card tip along the normal (in fraction of the height). Normal given for shading. */
  card(base: V3, hw: V3, ht: V3, n: V3, flex0: number, flex1: number, layer: number, rnd: number, phase: number, uvScale = 1, bend = 0) {
    const rows = bend !== 0 ? 2 : 1;
    const first = this.nv;
    for (let r = 0; r <= rows; r++) {
      const f = r / rows;
      const off = scl(n, bend * f * f * len(ht));
      const c = add(add(base, scl(ht, f)), off);
      const fl = flex0 + (flex1 - flex0) * f;
      this.v(sub(c, hw), n, 0, f * uvScale, fl, 1, phase, rnd, layer);
      this.v(add(c, hw), n, uvScale, f * uvScale, fl, 1, phase, rnd, layer);
    }
    for (let r = 0; r < rows; r++) {
      const a = first + r * 2;
      this.idxB.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
  }

  build(): { vb: ArrayBuffer; ibA: Uint32Array; ibB: Uint32Array; nv: number; minY: number; maxY: number; maxR: number } {
    const n = this.nv;
    const vb = new ArrayBuffer(n * VSTRIDE);
    const f = new Float32Array(vb), s8 = new Int8Array(vb), u16 = new Uint16Array(vb), u8 = new Uint8Array(vb);
    const q8 = (x: number) => Math.max(-127, Math.min(127, Math.round(x * 127)));
    for (let i = 0; i < n; i++) {
      const o = i * VSTRIDE;
      f[o / 4] = this.pos[i * 3]; f[o / 4 + 1] = this.pos[i * 3 + 1]; f[o / 4 + 2] = this.pos[i * 3 + 2];
      const nx = this.nor[i * 3], ny = this.nor[i * 3 + 1], nz = this.nor[i * 3 + 2], l = Math.hypot(nx, ny, nz) || 1;
      s8[o + 12] = q8(nx / l); s8[o + 13] = q8(ny / l); s8[o + 14] = q8(nz / l); s8[o + 15] = q8(Math.min(1, Math.max(0, this.flex[i])));
      u16[(o + 16) / 2] = Math.round(Math.min(1, Math.max(0, this.uv[i * 2] / 4)) * 65535);
      u16[(o + 18) / 2] = Math.round(Math.min(1, Math.max(0, this.uv[i * 2 + 1] / 64)) * 65535);
      u8[o + 20] = this.misc[i * 4] * 85;
      u8[o + 21] = Math.round((this.misc[i * 4 + 1] % 1) * 255);
      u8[o + 22] = Math.round(Math.min(1, Math.max(0, this.misc[i * 4 + 2])) * 255);
      u8[o + 23] = this.misc[i * 4 + 3];
    }
    return { vb, ibA: new Uint32Array(this.idxA), ibB: new Uint32Array(this.idxB), nv: n, minY: this.minY, maxY: this.maxY, maxR: this.maxR };
  }
}
