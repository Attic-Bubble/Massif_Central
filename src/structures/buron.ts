// The abandoned buron: a Cantal summer dairy hut of volcanic stone with a steep lauze (stone-slab) roof.
// Built stone by stone (irregular courses, quoins, openings with lintels), partly collapsed: one gable
// and part of the back wall have fallen, the roof over that end is gone (broken rafters, sagging ridge),
// rubble and slabs lie around. Set into the slope on a high pasture near a spring, with a ruined stone
// enclosure (parc), dry-stone walls and an old footpath down to the valley.

import { Rng } from '../core/rng';
import { smoothstep, clamp } from '../core/math';
import { add, crs, MeshBuilder, nrm, scl, sub, V3 } from '../vegetation/meshBuilder';
import { Heightfield } from '../world/heightfield';
import { EcoMaps } from '../world/ecology';
import { Hydrology, A_STREAM } from '../world/hydrology';
import { WORLD } from '../core/config';

export interface Site {
  x: number; z: number;
  angle: number;       // direction of the long axis (radians, world XZ)
  floor: number;       // interior floor elevation
  L: number; W: number;
  eave: number; ridge: number;
  ux: [number, number]; // long axis unit vector
  vx: [number, number]; // across, pointing uphill
}

export interface Segment { ax: number; az: number; bx: number; bz: number; half: number; top: number }

// ------------------------------------------------------------------------------------------ site
export function findSite(eco: EcoMaps, hf: Heightfield, seed: number): Site {
  const E = eco.size;
  const rng = new Rng(seed ^ 0xb0b0);
  let best = -1e9, bx = 0, bz = 0;
  const lim = WORLD.playHalf * 0.75;
  for (let j = 0; j < E; j += 2) {
    const z = -WORLD.detailHalf + j * eco.spacing;
    if (Math.abs(z) > lim) continue;
    for (let i = 0; i < E; i += 2) {
      const x = -WORLD.detailHalf + i * eco.spacing;
      if (Math.abs(x) > lim) continue;
      const k = j * E + i;
      const h = eco.height[k], ts = eco.slope[k];
      if (h < 1230 || h > 1480 || ts < 0.07 || ts > 0.26 || eco.forest[k] > 0.02 || eco.rock[k] > 0.1) continue;
      if (Math.abs(eco.convex[k]) > 3.5) continue;
      // near (not in) a stream head: burons sit next to a spring
      const sd = eco.streamDist[k];
      const spring = sd > 25 && sd < 160 ? 1 - sd / 200 : 0;
      // a little sheltered, with forest not too far below (wood) and a view
      const s = spring * 1.2 + (1 - Math.abs(ts - 0.15) / 0.15) * 0.5 - Math.hypot(x - 200, z - 200) / 6000 + rng.next() * 0.05;
      if (s > best) { best = s; bx = x; bz = z; }
    }
  }
  // gradient -> uphill direction; long axis along the contour
  const e = 6;
  const gx = (hf.height(bx + e, bz) - hf.height(bx - e, bz)) / (2 * e), gz = (hf.height(bx, bz + e) - hf.height(bx, bz - e)) / (2 * e);
  const gl = Math.hypot(gx, gz) || 1;
  const vx: [number, number] = [gx / gl, gz / gl];
  const ux: [number, number] = [-vx[1], vx[0]];
  const L = 12.4, W = 6.6;
  const floor = hf.height(bx, bz) - 0.25;
  return { x: bx, z: bz, angle: Math.atan2(ux[1], ux[0]), floor, L, W, eave: 2.7, ridge: 2.7 + (W / 2) * Math.tan((52 * Math.PI) / 180), ux, vx };
}

/** set the building into the slope: flat interior, uphill side cut, downhill side filled, smooth blend */
export function flattenSite(hf: Heightfield, s: Site) {
  const g = hf.detail, N = g.size, sp = g.spacing;
  const R = 16;
  const i0 = Math.floor((s.x - R - g.origin) / sp), i1 = Math.ceil((s.x + R - g.origin) / sp);
  const j0 = Math.floor((s.z - R - g.origin) / sp), j1 = Math.ceil((s.z + R - g.origin) / sp);
  for (let j = Math.max(0, j0); j <= Math.min(N - 1, j1); j++) for (let i = Math.max(0, i0); i <= Math.min(N - 1, i1); i++) {
    const x = g.origin + i * sp, z = g.origin + j * sp;
    const dx = x - s.x, dz = z - s.z;
    const u = dx * s.ux[0] + dz * s.ux[1], v = dx * s.vx[0] + dz * s.vx[1];
    const qu = Math.abs(u) - (s.L / 2 + 0.4), qv = Math.abs(v) - (s.W / 2 + 0.4);
    const d = Math.hypot(Math.max(qu, 0), Math.max(qv, 0)) + Math.min(Math.max(qu, qv), 0);
    const k = j * N + i;
    const h = g.data[k];
    if (d < 0) { g.data[k] = s.floor; continue; }
    const w = smoothstep(7, 0, d);
    // uphill of the back wall the slope comes right down to the wall
    if (v > 0 && h > s.floor) g.data[k] = h + (Math.min(h, s.floor + 1.1 + d * 0.35) - h) * smoothstep(5, 0, d);
    else g.data[k] = h + (s.floor - h) * w;
  }
}

// ------------------------------------------------------------------------------------------ geometry helpers
class Stones {
  constructor(public m: MeshBuilder, public rng: Rng) {}
  /** rough block centred at c, axes a (length), b (height), d (depth) as half-extents with directions */
  block(c: V3, ax: V3, ay: V3, az0: V3, sx: number, sy: number, sz: number, mat: number, ao: number) {
    const r = this.rng;
    // keep the frame right-handed so triangle winding (and computed normals) face outwards
    const az = crs(ax, ay)[0] * az0[0] + crs(ax, ay)[1] * az0[1] + crs(ax, ay)[2] * az0[2] < 0 ? scl(az0, -1) : az0;
    const stoneRnd = r.next();
    // 3x3 per face subdivided cube with jitter and bevelled corners
    const n = 2;
    const P = (fx: number, fy: number, fz: number): V3 => {
      // round the corners
      const k = 0.2;
      const bx = clamp(Math.abs(fx) - (1 - k), 0, k) / k, by = clamp(Math.abs(fy) - (1 - k), 0, k) / k, bz = clamp(Math.abs(fz) - (1 - k), 0, k) / k;
      const shrink = 1 - 0.22 * Math.min(1, (bx * by + by * bz + bx * bz));
      const j = 0.07;
      const px = fx * shrink + (r.next() - 0.5) * j, py = fy * shrink + (r.next() - 0.5) * j, pz = fz * shrink + (r.next() - 0.5) * j;
      return add(c, add(scl(ax, px * sx), add(scl(ay, py * sy), scl(az, pz * sz))));
    };
    const faces: [V3, V3, V3][] = [
      [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
      [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
      [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    ];
    const cache = new Map<string, V3>();
    const get = (x: number, y: number, z: number) => {
      const key = `${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}`;
      let p = cache.get(key);
      if (!p) { p = P(x, y, z); cache.set(key, p); }
      return p;
    };
    for (const [nn, uu, vv] of faces) {
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
        const q = (ia: number, ib: number): V3 => {
          const fa = -1 + (2 * ia) / n, fb = -1 + (2 * ib) / n;
          return get(nn[0] + uu[0] * fa + vv[0] * fb, nn[1] + uu[1] * fa + vv[1] * fb, nn[2] + uu[2] * fa + vv[2] * fb);
        };
        const p0 = q(a, b), p1 = q(a + 1, b), p2 = q(a, b + 1), p3 = q(a + 1, b + 1);
        for (const [A, B, C] of [[p0, p1, p2], [p1, p3, p2]] as [V3, V3, V3][]) {
          const fn = nrm(crs(sub(B, A), sub(C, A)));
          const i0 = this.m.v(A, fn, 0, 0, 0, mat, stoneRnd, ao, 0);
          const i1 = this.m.v(B, fn, 0, 0, 0, mat, stoneRnd, ao, 0);
          const i2 = this.m.v(C, fn, 0, 0, 0, mat, stoneRnd, ao, 0);
          this.m.idxA.push(i0, i1, i2);
        }
      }
    }
  }
  /** plain oriented box (beams, core fill, door planks) */
  box(c: V3, ax: V3, ay: V3, az: V3, sx: number, sy: number, sz: number, mat: number, ao = 0.8) {
    const corners: V3[] = [];
    for (let k = 0; k < 8; k++) corners.push(add(c, add(scl(ax, (k & 1 ? 1 : -1) * sx), add(scl(ay, (k & 2 ? 1 : -1) * sy), scl(az, (k & 4 ? 1 : -1) * sz)))));
    const quads = [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]];
    for (const q of quads) {
      let A = corners[q[0]], B = corners[q[1]], C = corners[q[2]], D = corners[q[3]];
      let fn = nrm(crs(sub(B, A), sub(D, A)));
      const fc = scl(add(add(A, B), add(C, D)), 0.25);
      if ((fc[0] - c[0]) * fn[0] + (fc[1] - c[1]) * fn[1] + (fc[2] - c[2]) * fn[2] < 0) { fn = scl(fn, -1); [B, D] = [D, B]; }
      const rnd = this.rng.next();
      const ii = [A, B, C, D].map((p) => this.m.v(p, fn, 0, 0, 0, mat, rnd, ao, 0));
      this.m.idxA.push(ii[0], ii[1], ii[2], ii[0], ii[2], ii[3]);
    }
  }
}

// ------------------------------------------------------------------------------------------ the building
export interface BuronResult { mesh: MeshBuilder; colliders: Segment[]; door: [number, number]; doorIn: [number, number] }

export function buildBuron(s: Site, hf: Heightfield, seed: number): BuronResult {
  const rng = new Rng(seed ^ 0x5701e);
  const m = new MeshBuilder();
  const st = new Stones(m, rng);
  const U: V3 = [s.ux[0], 0, s.ux[1]], V: V3 = [s.vx[0], 0, s.vx[1]], Y: V3 = [0, 1, 0];
  const at = (u: number, y: number, v: number): V3 => [s.x + U[0] * u + V[0] * v, s.floor + y, s.z + U[2] * u + V[2] * v];
  const L = s.L, W = s.W, T = 0.8;
  const colliders: Segment[] = [];
  const pitch = (s.ridge - s.eave) / (W / 2);
  // collapse: the +u gable and the adjacent end of the back wall
  const collapseTop = (t: number) => 0.7 + 0.9 * Math.abs(Math.sin(t * 7.3 + 1.1)) + 0.3 * rng.next();

  type Opening = { a: number; b: number; y0: number; y1: number };
  const wall = (A: [number, number], B: [number, number], heightAt: (t: number, x: number) => number, openings: Opening[], face: V3) => {
    // A, B in (u, v) building coordinates of the wall's centre line
    const dirU = B[0] - A[0], dirV = B[1] - A[1];
    const len = Math.hypot(dirU, dirV);
    const du = dirU / len, dv = dirV / len;
    const ax: V3 = nrm(add(scl(U, du), scl(V, dv)));
    const az = face;
    let y = 0;
    let course = 0;
    const maxH = Math.max(...Array.from({ length: 24 }, (_, i) => heightAt(i / 23, (i / 23) * len)));
    while (y < maxH) {
      const ch = rng.range(0.2, 0.3);
      let x = course % 2 ? -rng.range(0.1, 0.3) : 0;
      while (x < len) {
        const sl = rng.range(0.28, 0.62);
        const xc = Math.min(len, x + sl * 0.5);
        const t = xc / len;
        const top = heightAt(t, xc);
        const yc = y + ch * 0.5;
        const inOpening = openings.some((o) => xc > o.a - 0.05 && xc < o.b + 0.05 && yc > o.y0 && yc < o.y1);
        const corner = x < 0.6 || x > len - 0.6;
        if (yc + ch * 0.3 < top && !inOpening) {
          const uC = A[0] + du * xc, vC = A[1] + dv * xc;
          const ao = clamp(0.55 + yc * 0.25, 0.5, 1);
          if (corner || rng.next() < 0.12) {
            // quoins / through-stones span the wall
            const c = at(uC, yc, vC);
            st.block(c, ax, Y, az, sl * 0.5 * (corner ? 1.15 : 1), ch * 0.5, T * 0.5, 0, ao);
          } else {
            for (const side of [-1, 1]) {
              const dep = rng.range(0.24, 0.38);
              const off = side * (T / 2 - dep / 2);
              const c = add(at(uC, yc, vC), scl(az, off + side * rng.range(-0.02, 0.03)));
              st.block(c, ax, Y, az, sl * 0.5, ch * 0.5, dep * 0.5, 0, ao);
            }
          }
        }
        x += sl + rng.range(0.0, 0.03);
      }
      y += ch;
      course++;
    }
    // rubble core (hidden behind the face stones, prevents see-through gaps)
    const cols = Math.ceil(len / 0.5);
    for (let k = 0; k < cols; k++) {
      const x0 = (k / cols) * len, x1 = ((k + 1) / cols) * len, xc = (x0 + x1) / 2;
      const top = heightAt(xc / len, xc) - 0.18;
      if (top <= 0.1) continue;
      const open = openings.find((o) => xc > o.a && xc < o.b);
      const segs: [number, number][] = open ? [[0, open.y0], [open.y1, top]] : [[0, top]];
      for (const [ya, yb] of segs) {
        if (yb - ya < 0.05) continue;
        const uC = A[0] + du * xc, vC = A[1] + dv * xc;
        st.box(at(uC, (ya + yb) / 2, vC), ax, Y, az, (x1 - x0) * 0.5, (yb - ya) / 2, T * 0.3, 3, 0.5);
      }
    }
    // lintels over openings
    for (const o of openings) {
      if (o.y1 > maxH - 0.2) continue;
      const xc = (o.a + o.b) / 2;
      const uC = A[0] + du * xc, vC = A[1] + dv * xc;
      const wood = o.b - o.a > 0.9;
      st.box(at(uC, o.y1 + 0.1, vC), ax, Y, az, (o.b - o.a) / 2 + 0.25, 0.11, T * 0.48, wood ? 1 : 0, 0.7);
    }
    // colliders: runs of wall that block (not across doors or collapsed gaps)
    let run0 = -1, runTop = 0;
    for (let x = 0; x <= len + 1e-6; x += 0.25) {
      const blocked = x < len && heightAt(x / len, x) > 0.55 && !openings.some((o) => o.y0 < 0.3 && x > o.a && x < o.b);
      if (blocked) { if (run0 < 0) { run0 = x; runTop = 0; } runTop = Math.max(runTop, heightAt(x / len, x)); }
      if ((!blocked || x + 0.25 > len) && run0 >= 0) {
        const xe = Math.min(len, x);
        const pa = at(A[0] + du * run0, 0, A[1] + dv * run0), pb = at(A[0] + du * xe, 0, A[1] + dv * xe);
        colliders.push({ ax: pa[0], az: pa[2], bx: pb[0], bz: pb[2], half: T / 2 + 0.05, top: s.floor + runTop });
        run0 = -1;
      }
    }
  };

  const hu = L / 2 - T / 2, hv = W / 2 - T / 2;
  // front wall (downhill, v = -hv): door + window
  wall([-hu, -hv], [hu, -hv], (t) => s.eave + 0.05 * Math.sin(t * 9), [
    { a: L * 0.28, b: L * 0.28 + 1.15, y0: -1, y1: 1.95 },
    { a: L * 0.62, b: L * 0.62 + 0.55, y0: 1.0, y1: 1.6 },
  ], nrm(scl(V, -1)));
  // back wall (uphill): partly collapsed towards the +u end
  wall([-hu, hv], [hu, hv], (t) => t > 0.72 ? Math.min(s.eave, collapseTop(t) + (s.eave - 1.0) * smoothstep(0.9, 0.72, t)) : s.eave, [], V);
  // -u gable: intact, full triangle, small upper opening (hay loft)
  wall([-hu, -hv - T / 2], [-hu, hv + T / 2], (t, x) => s.eave + Math.max(0, (W / 2 - Math.abs(x - W / 2 - T / 2))) * pitch, [
    { a: W * 0.5, b: W * 0.5 + 0.6, y0: 3.4, y1: 4.1 },
  ], nrm(scl(U, -1)));
  // +u gable: collapsed to a ragged stump with a gap
  wall([hu, -hv - T / 2], [hu, hv + T / 2], (t) => (t > 0.35 && t < 0.62 ? 0.3 : collapseTop(t) + 0.6 * (1 - Math.abs(t - 0.5) * 2)), [], U);

  // ---- roof: rafters, ridge, purlins; lauzes on the intact part
  const ridgeY = s.ridge;
  const damageU = L * 0.12; // roof gone for u > damageU
  const beam = (a: V3, b: V3, w: number, h: number) => {
    const d = sub(b, a), l = Math.hypot(d[0], d[1], d[2]);
    const ax = nrm(d);
    const side = nrm(crs(ax, Y));
    const up = nrm(crs(side, ax));
    st.box(scl(add(a, b), 0.5), ax, up, side, l / 2, h / 2, w / 2, 1, 0.75);
  };
  for (let u = -L / 2 + 0.45; u <= L / 2 - 0.4; u += 0.9) {
    for (const side of [-1, 1]) {
      const eaveP = at(u, s.eave - 0.05, side * (W / 2 - 0.2));
      const ridgeP = at(u, ridgeY - 0.12, 0);
      if (u < damageU) beam(eaveP, ridgeP, 0.13, 0.15);
      else if (rng.next() < 0.55) {
        // broken rafter: lower stub, or fallen inside leaning on the floor
        if (rng.next() < 0.5) beam(eaveP, add(eaveP, scl(sub(ridgeP, eaveP), rng.range(0.25, 0.55))), 0.13, 0.15);
        else beam(at(u + rng.range(-0.3, 0.3), 0.15, side * rng.range(0.5, 2.2)), at(u + rng.range(-0.6, 0.6), rng.range(0.6, 1.6), side * (W / 2 - 0.5)), 0.13, 0.15);
      }
    }
  }
  // ridge beam: intact part, then sagging broken end
  beam(at(-L / 2 + 0.2, ridgeY - 0.05, 0), at(damageU + 0.6, ridgeY - 0.12, 0), 0.18, 0.2);
  beam(at(damageU + 0.6, ridgeY - 0.12, 0), at(damageU + 2.6, ridgeY - 1.3, 0.2), 0.17, 0.19);
  // purlins
  for (const side of [-1, 1]) for (const f of [0.35, 0.7]) {
    const vv = side * (W / 2 - 0.2) * (1 - f);
    const yy = s.eave + (ridgeY - s.eave) * f - 0.1;
    beam(at(-L / 2 + 0.2, yy, vv), at(damageU - rng.range(0, 0.6), yy, vv), 0.12, 0.14);
  }
  // lauzes: overlapping rows of thick irregular slabs
  for (const side of [-1, 1]) {
    const rows = 17;
    for (let r = 0; r < rows; r++) {
      const f = r / rows;
      const vv = side * (W / 2 + 0.35) * (1 - f);
      const yy = s.eave + 0.08 + (ridgeY - s.eave) * f + (W / 2 + 0.35 - W / 2) * pitch * (1 - f) * -0.0;
      let u = -L / 2 - 0.35 + (r % 2) * 0.22;
      // ragged edge of the hole
      const edge = damageU - 0.5 + 1.2 * Math.sin(r * 1.7) + rng.range(-0.3, 0.3) - f * 1.5;
      while (u < Math.min(L / 2 + 0.35, edge)) {
        const w = rng.range(0.38, 0.62);
        const c = at(u + w / 2, yy + 0.02, vv);
        const down: V3 = nrm([V[0] * side, -pitch, V[2] * side]);
        const up = scl(down, -1);
        const nrmv = nrm(crs(U, up));
        const n = nrmv[1] < 0 ? scl(nrmv, -1) : nrmv;
        st.block(add(c, scl(n, 0.02)), U, n, up, w * 0.5, 0.035, 0.27, 2, clamp(0.6 + f * 0.4, 0, 1));
        u += w * 0.92;
      }
    }
  }
  // ridge cap
  for (let u = -L / 2 - 0.3; u < damageU - 0.8; u += 0.45) st.block(at(u + 0.22, ridgeY + 0.12, 0), U, Y, V, 0.24, 0.06, 0.32, 2, 1);

  // ---- door leaf (broken, leaning), rubble, fallen slabs, a trough
  {
    const du0 = L * 0.28 - L / 2;
    const base = at(du0 + 0.6, 0, -W / 2 - 0.55);
    const lean = nrm([-V[0] * 0.35, 1, -V[2] * 0.35]);
    for (let p = 0; p < 4; p++) {
      if (p === 2) continue; // a missing plank
      st.box(add(base, add(scl(U, (p - 1.5) * 0.24), scl(lean, 0.9 - (p === 3 ? 0.25 : 0)))), U, lean, nrm(crs(U, lean)), 0.11, 0.9 - (p === 3 ? 0.25 : 0), 0.025, 1, 0.8);
    }
  }
  const rubble = (cu: number, cv: number, rad: number, n: number) => {
    for (let k = 0; k < n; k++) {
      const a = rng.range(0, 6.283), r = rad * Math.sqrt(rng.next());
      const u = cu + Math.cos(a) * r, v = cv + Math.sin(a) * r * 0.7;
      const p = at(u, 0, v);
      const g = Math.max(hf.height(p[0], p[2]), s.floor - 3);
      const pile = (1 - r / rad) * 0.7;
      const y = g - s.floor + rng.range(0.05, 0.15) + pile * rng.next();
      const ax = nrm([rng.range(-1, 1), rng.range(-0.3, 0.3), rng.range(-1, 1)]);
      const az = nrm(crs(ax, Y));
      st.block(at(u, y, v), ax, nrm(crs(az, ax)), az, rng.range(0.15, 0.3), rng.range(0.1, 0.16), rng.range(0.12, 0.22), 0, 0.65);
    }
  };
  rubble(L / 2 + 1.2, 0, 2.6, 90);         // fallen gable, outside
  rubble(L / 2 - 1.6, 0.6, 2.0, 45);       // inside
  rubble(L * 0.35, W / 2 + 1.0, 1.6, 30);  // behind the collapsed back wall
  for (let k = 0; k < 40; k++) {           // fallen lauzes inside under the hole and outside
    const u = rng.range(damageU, L / 2), v = rng.range(-W / 2 + 0.6, W / 2 - 0.6);
    const ax = nrm([rng.range(-1, 1), rng.range(-0.15, 0.15), rng.range(-1, 1)]);
    const az = nrm(crs(ax, Y));
    st.block(at(u, rng.range(0.05, 0.5), v), ax, nrm(crs(az, ax)), az, rng.range(0.2, 0.3), 0.035, rng.range(0.15, 0.25), 2, 0.6);
  }
  const ud = -L / 2 + L * 0.28 + 0.575;
  const door = at(ud, 0, -W / 2 - 2.5), doorIn = at(ud, 0, -W / 2 + 1.5);
  return { mesh: m, colliders, door: [door[0], door[2]], doorIn: [doorIn[0], doorIn[2]] };
}

// ------------------------------------------------------------------------------------------ dry-stone walls
export function buildDryWalls(m: MeshBuilder, s: Site, hf: Heightfield, seed: number, colliders: Segment[]) {
  const rng = new Rng(seed ^ 0xd2a11);
  const st = new Stones(m, rng);
  const Y: V3 = [0, 1, 0];
  const lines: [number, number][][] = [];
  // the parc: an enclosure on the downhill side of the buron
  const c = (u: number, v: number): [number, number] => [s.x + s.ux[0] * u + s.vx[0] * v, s.z + s.ux[1] * u + s.vx[1] * v];
  lines.push([c(-9, -6), c(-11, -26), c(13, -29), c(12, -6), c(7.5, -5.2)]);
  // field walls running along the contour and downhill from the parc
  for (let k = 0; k < 3; k++) {
    const pts: [number, number][] = [];
    let [x, z] = k === 0 ? c(-11, -26) : k === 1 ? c(13, -29) : c(-40, 10);
    let dir = k === 0 ? Math.atan2(-s.ux[1], -s.ux[0]) : k === 1 ? Math.atan2(-s.vx[1], -s.vx[0]) + 0.4 : Math.atan2(s.ux[1], s.ux[0]) + Math.PI;
    const len = rng.range(90, 220);
    for (let d = 0; d <= len; d += 6) {
      pts.push([x, z]);
      dir += rng.range(-0.08, 0.08);
      x += Math.cos(dir) * 6; z += Math.sin(dir) * 6;
    }
    lines.push(pts);
  }
  for (const pts of lines) {
    for (let p = 0; p < pts.length - 1; p++) {
      const [ax, az] = pts[p], [bx, bz] = pts[p + 1];
      const len = Math.hypot(bx - ax, bz - az);
      const dir: V3 = [(bx - ax) / len, 0, (bz - az) / len];
      const side: V3 = [-dir[2], 0, dir[0]];
      // gaps where the wall has fallen
      const gap = rng.next() < 0.12;
      const H = 0.95 + rng.range(-0.15, 0.15);
      for (let x = 0; x < len; x += 0.42) {
        const t = x / len;
        const px = ax + (bx - ax) * t, pz = az + (bz - az) * t;
        const g = hf.height(px, pz);
        const top = gap ? 0.25 + 0.2 * rng.next() : H * (0.75 + 0.25 * Math.abs(Math.sin(x * 0.7 + p)));
        let y = 0;
        while (y < top) {
          const ch = rng.range(0.17, 0.28);
          const sl = rng.range(0.3, 0.5);
          const w = 0.6 * (1 - (y / H) * 0.35);
          st.block([px + rng.range(-0.05, 0.05), g + y + ch * 0.45, pz], dir, Y, side, sl * 0.5, ch * 0.5, w * 0.5, 0, clamp(0.55 + y * 0.4, 0, 1));
          y += ch * 0.92;
        }
        if (gap) {
          // fallen stones beside the gap
          if (rng.next() < 0.5) st.block([px + side[0] * rng.range(-1, 1), g + 0.1, pz + side[2] * rng.range(-1, 1)], dir, Y, side, 0.2, 0.12, 0.18, 0, 0.6);
        }
      }
      if (!gap) colliders.push({ ax, az, bx, bz, half: 0.35, top: hf.height(ax, az) + H });
    }
  }
  return lines;
}

// ------------------------------------------------------------------------------------------ footpath
/** least-cost path on the drainage grid (switchbacks emerge from the slope penalty) */
export function buildPath(hy: Hydrology, hf: Heightfield, from: [number, number], seed: number): [number, number][] {
  const S = hy.size, sp = hy.spacing, o = hy.origin;
  const gi = (x: number) => Math.round((x - o) / sp);
  const si = gi(from[0]), sj = gi(from[1]);
  const h0 = hf.height(from[0], from[1]);
  // target: nearest point on a main stream at least 150 m lower, within 2.5 km
  let ti = -1, tj = -1, bd = 1e18;
  const R = Math.round(2500 / sp);
  for (let j = Math.max(1, sj - R); j < Math.min(S - 1, sj + R); j++) for (let i = Math.max(1, si - R); i < Math.min(S - 1, si + R); i++) {
    const k = j * S + i;
    if (hy.area[k] < A_STREAM * 6) continue;
    const x = o + i * sp, z = o + j * sp;
    if (Math.abs(x) > WORLD.playHalf * 1.1 || Math.abs(z) > WORLD.playHalf * 1.1) continue;
    if (h0 - hf.height(x, z) < 150) continue;
    const d = (i - si) ** 2 + (j - sj) ** 2;
    if (d < bd) { bd = d; ti = i; tj = j; }
  }
  if (ti < 0) return [];
  const i0 = Math.max(1, Math.min(si, ti) - 60), i1 = Math.min(S - 2, Math.max(si, ti) + 60);
  const j0 = Math.max(1, Math.min(sj, tj) - 60), j1 = Math.min(S - 2, Math.max(sj, tj) + 60);
  const W = i1 - i0 + 1, H = j1 - j0 + 1;
  const cost = new Float32Array(W * H).fill(1e30), prev = new Int32Array(W * H).fill(-1), done = new Uint8Array(W * H);
  const idx = (i: number, j: number) => (j - j0) * W + (i - i0);
  const open: number[] = [];
  const heapPush = (k: number) => { open.push(k); let i = open.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (cost[open[p]] <= cost[open[i]]) break; [open[p], open[i]] = [open[i], open[p]]; i = p; } };
  const heapPop = () => { const top = open[0]; const last = open.pop()!; if (open.length) { open[0] = last; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= open.length) break; if (c + 1 < open.length && cost[open[c + 1]] < cost[open[c]]) c++; if (cost[open[c]] >= cost[open[i]]) break; [open[c], open[i]] = [open[i], open[c]]; i = c; } } return top; };
  const rng = new Rng(seed ^ 0xa7a7);
  void rng;
  const start = idx(si, sj), goal = idx(ti, tj);
  cost[start] = 0; heapPush(start);
  const DX = [1, -1, 0, 0, 1, 1, -1, -1], DZ = [0, 0, 1, -1, 1, -1, 1, -1];
  while (open.length) {
    const k = heapPop();
    if (done[k]) continue;
    done[k] = 1;
    if (k === goal) break;
    const i = (k % W) + i0, j = Math.floor(k / W) + j0;
    const hk = hy.filled[j * S + i];
    for (let d = 0; d < 8; d++) {
      const ni = i + DX[d], nj = j + DZ[d];
      if (ni < i0 || nj < j0 || ni > i1 || nj > j1) continue;
      const nk = idx(ni, nj);
      if (done[nk]) continue;
      const run = d < 4 ? sp : sp * 1.414;
      const grade = Math.abs(hy.filled[nj * S + ni] - hk) / run;
      const stream = hy.area[nj * S + ni] > A_STREAM ? 6 : 0;
      const c = cost[k] + run * (1 + 60 * Math.max(0, grade - 0.08) ** 2 + 4 * Math.max(0, grade - 0.35)) + stream * sp;
      if (c < cost[nk]) { cost[nk] = c; prev[nk] = k; heapPush(nk); }
    }
  }
  const out: [number, number][] = [];
  for (let k = goal; k >= 0; k = prev[k]) out.push([o + ((k % W) + i0) * sp, o + (Math.floor(k / W) + j0) * sp]);
  out.reverse();
  if (out.length < 3) return [];
  out[0] = [from[0], from[1]];
  // smooth
  let p = out;
  for (let it = 0; it < 4; it++) {
    const q = p.map((v) => [v[0], v[1]] as [number, number]);
    for (let m = 1; m < p.length - 1; m++) { q[m][0] = (p[m - 1][0] + 2 * p[m][0] + p[m + 1][0]) / 4; q[m][1] = (p[m - 1][1] + 2 * p[m][1] + p[m + 1][1]) / 4; }
    p = q;
  }
  return p;
}

/** distance field to the paths on the eco grid (and a cheap lookup for vegetation exclusion) */
export function rasterizePaths(eco: EcoMaps, paths: [number, number][][]) {
  const E = eco.size, es = eco.spacing, eo = -WORLD.detailHalf;
  const R = 16;
  for (const pts of paths) for (let m = 0; m < pts.length - 1; m++) {
    const [ax, az] = pts[m], [bx, bz] = pts[m + 1];
    const i0 = Math.max(0, Math.floor((Math.min(ax, bx) - R - eo) / es)), i1 = Math.min(E - 1, Math.ceil((Math.max(ax, bx) + R - eo) / es));
    const j0 = Math.max(0, Math.floor((Math.min(az, bz) - R - eo) / es)), j1 = Math.min(E - 1, Math.ceil((Math.max(az, bz) + R - eo) / es));
    const dx = bx - ax, dz = bz - az, dd = Math.max(1e-6, dx * dx + dz * dz);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const x = eo + i * es, z = eo + j * es;
      let t = ((x - ax) * dx + (z - az) * dz) / dd;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const d = Math.hypot(x - ax - dx * t, z - az - dz * t);
      const k = j * E + i;
      if (d < eco.pathDist[k]) eco.pathDist[k] = d;
    }
  }
}
