// Macro structure of a Cantal-like eroded stratovolcano, generated deterministically from the seed.
//
// The real Monts du Cantal are the remains of a very large stratovolcano: glaciers cut deep U-shaped
// valleys that radiate from the old centre, leaving sharp ridges and summits near the centre and broad
// basalt plateaux (planèzes) between the valleys further out. We reproduce that *structure* procedurally:
//  - a broad cone (the old volcano surface),
//  - 7–9 radial glacial troughs with cirque heads, flat floors and steep walls,
//  - hanging tributary valleys,
//  - summits on the ridges between valley heads, one higher pyramid peak.
// This is not a reproduction of real topography.

import { Rng } from '../core/rng';

export interface Summit { x: number; z: number; h: number; slope: number; main: boolean }

export interface ValleyNet {
  center: [number, number];
  /** 12 floats per segment: ax,az,bx,bz | floorA,floorB,w0A,w0B | wallA,wallB,kindA,kindB */
  segments: Float32Array;
  /** 4 u32 per valley: firstSegment, segmentCount, kind(0 main,1 tributary), 0 */
  valleys: Uint32Array;
  summits: Summit[];
  /** polylines for later use (paths, streams, viewpoints) */
  lines: { pts: [number, number][]; floor: number[]; kind: number; wScale: number; WScale: number }[];
}

/** Base cone of the old volcano (also implemented in WGSL — keep in sync with terrain_gen.wgsl). */
export function coneHeight(r: number): number {
  return 700 + 1100 * Math.exp(-r / 11000);
}

export function buildValleyNet(seed: number): ValleyNet {
  const rng = new Rng(seed ^ 0x5a17e11);
  const center: [number, number] = [-820 + rng.range(-150, 150), -1150 + rng.range(-150, 150)];
  const lines: ValleyNet['lines'] = [];
  const K = 8;
  const rot = rng.range(0, Math.PI * 2);
  const heads: { ang: number; r: number }[] = [];

  // -------------------------------------------------- main radial valleys
  for (let k = 0; k < K; k++) {
    const ang = rot + (k / K) * Math.PI * 2 + rng.range(-0.22, 0.22) * (Math.PI * 2 / K);
    const rHead = rng.range(420, 950);
    heads.push({ ang, r: rHead });
    const headFloor = coneHeight(rHead) - rng.range(290, 360);
    const endFloor = rng.range(520, 600);
    const L = rng.range(4300, 5600);
    const ph1 = rng.range(0, 6.28), ph2 = rng.range(0, 6.28);
    const m1 = rng.range(0.22, 0.42), m2 = rng.range(0.06, 0.16);
    const wScale = rng.range(0.65, 1.35), WScale = rng.range(0.8, 1.25);
    const pts: [number, number][] = [];
    const floor: number[] = [];
    let x = center[0] + Math.cos(ang) * rHead, z = center[1] + Math.sin(ang) * rHead;
    const step = 350;
    for (let s = 0; s <= 26000; s += step) {
      pts.push([x, z]);
      floor.push(endFloor + (headFloor - endFloor) * Math.exp(-s / L));
      const a = ang + m1 * Math.sin(s / 2700 + ph1) + m2 * Math.sin(s / 900 + ph2);
      x += Math.cos(a) * step;
      z += Math.sin(a) * step;
    }
    lines.push({ pts, floor, kind: 0, wScale, WScale });
  }

  // -------------------------------------------------- hanging tributaries
  const mains = lines.slice();
  for (const main of mains) {
    const nT = rng.int(3, 5);
    for (let t = 0; t < nT; t++) {
      const j = rng.int(4, 30); // junction vertex index along main (1.4 km .. 10 km)
      const [jx, jz] = main.pts[j];
      const [px, pz] = main.pts[j - 1];
      const dAng = Math.atan2(jz - pz, jx - px); // downstream direction
      const side = rng.next() < 0.5 ? -1 : 1;
      // tributary comes in from upstream-sideways: its head points back toward the massif
      const tAng = dAng + Math.PI + side * rng.range(0.75, 1.15);
      const len = rng.range(900, 2600);
      const n = Math.max(4, Math.round(len / 300));
      const hx = jx + Math.cos(tAng) * len, hz = jz + Math.sin(tAng) * len;
      const maxInc = rng.range(28, 70);
      const bend = rng.range(-0.25, 0.25);
      const pts: [number, number][] = [];
      const floor: number[] = []; // for tributaries: incision depth below the surrounding surface
      for (let i = 0; i <= n; i++) {
        const u = i / n;
        const bx = hx + (jx - hx) * u, bz = hz + (jz - hz) * u;
        const off = Math.sin(u * Math.PI) * bend * len;
        const nx = -Math.sin(tAng), nz = Math.cos(tAng);
        pts.push([bx + nx * off, bz + nz * off]);
        const a = Math.min(1, u / 0.35), up = a * a * (3 - 2 * a);
        floor.push(maxInc * up * (1 - 0.45 * Math.max(0, (u - 0.8) / 0.2)));
      }
      const [lx, lz] = pts[pts.length - 1];
      pts.push([lx + Math.cos(dAng + side * 0.3) * 250, lz + Math.sin(dAng + side * 0.3) * 250]);
      floor.push(0);
      lines.push({ pts, floor, kind: 1, wScale: rng.range(0.8, 1.3), WScale: rng.range(0.85, 1.3) });
    }
  }

  // -------------------------------------------------- pack segments
  const segs: number[] = [];
  const vals: number[] = [];
  for (const L of lines) {
    const first = segs.length / 12;
    let s = 0;
    const total = L.pts.length;
    for (let i = 0; i < total - 1; i++) {
      const [ax, az] = L.pts[i], [bx, bz] = L.pts[i + 1];
      const len = Math.hypot(bx - ax, bz - az);
      const sA = s, sB = s + len;
      s = sB;
      let w0A: number, w0B: number, wA: number, wB: number;
      if (L.kind === 0) {
        w0A = (35 + 230 * (1 - Math.exp(-sA / 6000))) * L.wScale;
        w0B = (35 + 230 * (1 - Math.exp(-sB / 6000))) * L.wScale;
        wA = (640 + 1150 * (1 - Math.exp(-sA / 5200))) * L.WScale;
        wB = (640 + 1150 * (1 - Math.exp(-sB / 5200))) * L.WScale;
      } else {
        const u0 = i / (total - 1), u1 = (i + 1) / (total - 1);
        w0A = (6 + 22 * u0) * L.wScale; w0B = (6 + 22 * u1) * L.wScale;
        wA = (380 + 320 * u0) * L.WScale; wB = (380 + 320 * u1) * L.WScale;
      }
      segs.push(ax, az, bx, bz, L.floor[i], L.floor[i + 1], w0A, w0B, wA, wB, L.kind, L.kind);
    }
    vals.push(first, total - 1, L.kind, 0);
  }

  // -------------------------------------------------- summits on the ridges between valley heads
  const summits: Summit[] = [];
  const sorted = heads.map((h, i) => ({ ...h, i })).sort((a, b) => a.ang - b.ang);
  // which inter-valley ridge points toward the world origin (the explorable area)? that one gets the pyramid peak
  const toOrigin = Math.atan2(-center[1], -center[0]);
  let best = -1, bestD = 1e9;
  const ridgeAng: number[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const a = sorted[i], b = sorted[(i + 1) % sorted.length];
    let da = b.ang - a.ang;
    if (da < 0) da += Math.PI * 2;
    const ra = a.ang + da * 0.5;
    ridgeAng.push(ra);
    let d = Math.abs(((ra - toOrigin + Math.PI * 3) % (Math.PI * 2)) - Math.PI);
    if (d < bestD) { bestD = d; best = i; }
  }
  for (let i = 0; i < ridgeAng.length; i++) {
    const ra = ridgeAng[i];
    const main = i === best;
    const r = main ? rng.range(850, 1150) : rng.range(650, 1500);
    const x = center[0] + Math.cos(ra) * r, z = center[1] + Math.sin(ra) * r;
    summits.push({ x, z, h: main ? 1787 : rng.range(1640, 1770), slope: main ? 0.95 : rng.range(0.4, 0.62), main });
    // a secondary rounded summit further out on some ridges
    if (rng.next() < 0.6) {
      const r2 = r + rng.range(1100, 2400);
      const x2 = center[0] + Math.cos(ra + rng.range(-0.05, 0.05)) * r2, z2 = center[1] + Math.sin(ra) * r2;
      summits.push({ x: x2, z: z2, h: coneHeight(r2) + rng.range(30, 80), slope: rng.range(0.14, 0.24), main: false });
    }
  }

  return {
    center,
    segments: new Float32Array(segs),
    valleys: new Uint32Array(vals),
    summits,
    lines,
  };
}
