// Procedural tree, rock and deadwood meshes. Each species has its own growth model:
//  - conifers (silver fir, Norway spruce, Scots pine): monopodial trunk with whorls of branches
//  - broadleaves (beech, birch, alder): trunk forking into ascending limbs inside a crown envelope
// Foliage is built from alpha-tested cards that sample a procedurally drawn twig atlas.
// Every mesh has two LODs built from the same skeleton (LOD1: fewer sides, fewer/larger cards).

import { Rng } from '../core/rng';
import { add, crs, len, lerp3, MeshBuilder, nrm, perp, rotAxis, scl, sub, V3 } from './meshBuilder';

export const enum Species { Beech = 0, Fir = 1, Spruce = 2, Pine = 3, Birch = 4, Alder = 5 }
export const SPECIES_NAMES = ['beech', 'silver fir', 'Norway spruce', 'Scots pine', 'birch', 'alder'];
export const NSPECIES = 6;
export const VARIANTS = 3;
/** atlas layers for foliage cards (shaders/leaf_atlas.wgsl) */
export const LAYER = { beech: 0, fir: 1, spruce: 2, pine: 3, birch: 4, alder: 5, grass: 6, fern: 7, shrub: 8, broom: 9, bramble: 10, nettle: 11 } as const;

export interface BuiltMesh { vb: ArrayBuffer; ibA: Uint32Array; ibB: Uint32Array; nv: number; minY: number; maxY: number; maxR: number }
export interface TreeModel { lod: BuiltMesh[]; height: number; radius: number }

const UP: V3 = [0, 1, 0];

function polyline(start: V3, dir0: V3, length: number, n: number, bendFn: (t: number, d: V3) => V3): V3[] {
  const pts: V3[] = [start];
  let d = nrm(dir0);
  let p = start;
  const step = length / (n - 1);
  for (let i = 1; i < n; i++) {
    d = nrm(bendFn(i / (n - 1), d));
    p = add(p, scl(d, step));
    pts.push(p);
  }
  return pts;
}
function along(pts: V3[], t: number): { p: V3; d: V3 } {
  const f = t * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  const u = f - i;
  return { p: lerp3(pts[i], pts[i + 1], u), d: nrm(sub(pts[i + 1], pts[i])) };
}

// ------------------------------------------------------------------------------------------ conifers
function conifer(sp: Species, rng: Rng, lod: number): MeshBuilder {
  const m = new MeshBuilder();
  const H = sp === Species.Fir ? rng.range(26, 34) : sp === Species.Spruce ? rng.range(24, 31) : rng.range(17, 23);
  const R0 = H * (sp === Species.Pine ? 0.0125 : 0.0135);
  const crownBase = H * (sp === Species.Pine ? rng.range(0.5, 0.62) : sp === Species.Fir ? rng.range(0.22, 0.32) : rng.range(0.12, 0.22));
  const sides = lod === 0 ? 10 : 6;
  // trunk with slight lean and sinuosity (pines more)
  const wob = sp === Species.Pine ? 0.06 : 0.015;
  const lean = [rng.range(-1, 1) * 0.02, 0, rng.range(-1, 1) * 0.02];
  const ph = rng.range(0, 6.28);
  const trunk: V3[] = [], trR: number[] = [], trF: number[] = [];
  const NT = 14;
  for (let i = 0; i < NT; i++) {
    const t = i / (NT - 1);
    const y = t * H * (sp === Species.Fir ? 0.985 : 1);
    const w = wob * H * Math.sin(t * 5 + ph) * t;
    trunk.push([lean[0] * y + w * 0.6, y, lean[2] * y + w * 0.4]);
    const flare = 1 + 0.45 * Math.exp(-t * 28);
    trR.push(Math.max(0.03, R0 * Math.pow(1 - t, 0.95) * flare + 0.02 * (1 - t)));
    trF.push(Math.pow(t, 2) * 0.35);
  }
  m.tube(trunk, trR, trF, sides, rng.next(), true, 2);
  const trunkAt = (y: number) => along(trunk, Math.min(1, y / H)).p;
  const radAt = (y: number) => R0 * Math.pow(1 - Math.min(1, y / H), 0.95);

  // dead lower branches (shaded out in a forest)
  const nDead = lod === 0 ? (sp === Species.Pine ? 4 : 10) : 0;
  for (let i = 0; i < nDead; i++) {
    const y = rng.range(1.5, crownBase * 0.95);
    const a = rng.range(0, Math.PI * 2);
    const d: V3 = nrm([Math.cos(a), rng.range(-0.25, 0.05), Math.sin(a)]);
    const L = rng.range(0.4, 1.4);
    const pts = polyline(trunkAt(y), d, L, 3, (_t, dd) => add(dd, [0, -0.05, 0]));
    m.tube(pts, [0.025, 0.016, 0.006], [0.05, 0.1, 0.15], 3, rng.next(), false);
  }

  // whorls
  const crownH = H - crownBase;
  const nWhorl = sp === Species.Pine ? rng.int(8, 11) : Math.round(crownH / rng.range(0.6, 0.75));
  const Lmax = sp === Species.Fir ? H * rng.range(0.2, 0.24) : sp === Species.Spruce ? H * rng.range(0.18, 0.21) : H * rng.range(0.2, 0.26);
  const flatTop = sp === Species.Fir && rng.next() < 0.7; // old silver firs flatten ("stork's nest")
  let whorlRot = rng.range(0, 6.28);
  for (let w = 0; w < nWhorl; w++) {
    const rel = (w + rng.range(0, 0.6)) / nWhorl; // 0 at the crown base, 1 at the top
    const y = crownBase + rel * crownH * 0.97;
    let shape: number;
    if (sp === Species.Spruce) shape = Math.pow(1 - rel, 0.95) * 0.95 + 0.05;
    else if (sp === Species.Fir) shape = (flatTop ? Math.min(1, Math.pow(1 - rel, 0.7) * 1.15) * (rel > 0.85 ? 0.75 : 1) : Math.pow(1 - rel, 0.85)) * 0.93 + 0.07;
    else shape = Math.pow(Math.sin(Math.PI * Math.min(1, rel * 0.95 + 0.05)), 0.6);
    const nB = sp === Species.Pine ? rng.int(3, 4) : rng.int(4, 6);
    whorlRot += 2.39996; // golden angle between whorls
    for (let b = 0; b < nB; b++) {
      if (lod === 1 && sp !== Species.Pine && b % 2 === 1 && rel > 0.2) continue;
      const az = whorlRot + (b / nB) * Math.PI * 2 + rng.range(-0.3, 0.3);
      const out: V3 = [Math.cos(az), 0, Math.sin(az)];
      const L = Lmax * shape * rng.range(0.78, 1.15);
      if (L < 0.25) continue;
      const elev = sp === Species.Spruce ? rng.range(-0.45, -0.15) * (1 - rel * 0.7) : sp === Species.Fir ? rng.range(-0.15, 0.08) : rng.range(0.15, 0.55);
      const d0 = nrm(add(out, [0, Math.sin(elev), 0]));
      const start = add(trunkAt(y), scl(out, radAt(y) * 0.8));
      const pts = polyline(start, d0, L, lod === 0 ? 6 : 4, (t, d) => {
        if (sp === Species.Spruce) return add(d, [0, t < 0.6 ? -0.12 : 0.2, 0]); // droop, then upturned tip
        if (sp === Species.Fir) return add(d, [0, t > 0.7 ? 0.06 : -0.02, 0]);
        return add(d, [0, 0.08, 0]); // pine: ascending, curving up
      });
      const br0 = Math.max(0.02, radAt(y) * 0.32);
      const flex0 = 0.15 + rel * 0.3;
      const fl = pts.map((_, i) => flex0 + (i / (pts.length - 1)) * (0.75 - flex0 * 0.4));
      m.tube(pts, pts.map((_, i) => br0 * (1 - (i / (pts.length - 1)) * 0.85)), fl, lod === 0 ? 5 : 3, rng.next(), true);
      // foliage
      const phase = rng.next();
      const side = nrm(crs(d0, UP));
      if (sp === Species.Pine) {
        // twigs in the outer half ending in needle tufts
        const nTw = lod === 0 ? rng.int(8, 12) : rng.int(2, 3);
        for (let k = 0; k < nTw; k++) {
          const t = rng.range(0.35, 1);
          const a = along(pts, t);
          const sd = rotAxis(side, a.d, rng.range(0, 6.28));
          const dir = nrm(add(add(a.d, scl(sd, 0.8)), [0, 0.45, 0]));
          const tl = L * rng.range(0.18, 0.32);
          const tip = add(a.p, scl(dir, tl));
          if (lod === 0) m.tube([a.p, tip], [0.012, 0.005], [fl[0] + 0.3, 0.9], 3, phase, false);
          const s = (lod === 0 ? 0.6 : 1.25) * rng.range(0.85, 1.2);
          for (let c = 0; c < 3; c++) {
            const ra = (c / 3) * Math.PI + rng.range(0, 0.4);
            const hw = scl(nrm(rotAxis(perp(dir), dir, ra)), s * 0.5);
            const n = nrm(add(sub(tip, [0, H * 0.82, 0]), [0, 0, 0]));
            m.card(sub(tip, scl(dir, s * 0.45)), hw, scl(dir, s), n, 0.7, 0.95, 3, rng.next(), phase, 1, 0.12);
          }
        }
      } else {
        const spacing = lod === 0 ? 0.27 : 0.95;
        const size = lod === 0 ? (sp === Species.Fir ? 0.85 : 0.8) : 2.0;
        for (let t = 0.12 + rng.range(0, 0.1); t < 1.02; t += spacing / L) {
          const a = along(pts, Math.min(1, t));
          const f = 0.3 + 0.7 * Math.min(1, t);
          const crownN = nrm(sub(a.p, [0, y, 0]));
          if (sp === Species.Fir) {
            // flat two-ranked sprays: horizontal cards on both sides, a little tilted
            for (const sgn of [-1, 1]) {
              if (lod === 1 && sgn > 0 && rng.next() < 0.3) continue;
              const sd = scl(side, sgn);
              const base = add(a.p, scl(sd, 0.03));
              const ht = scl(nrm(add(sd, scl(a.d, 0.6))), size * f);
              const hw = scl(nrm(crs(ht, [0, 1, 0])), size * 0.32 * f);
              const n = nrm(add([0, 1, 0], scl(crownN, 0.6)));
              m.card(base, hw, ht, n, Math.min(1, fl[0] + t * 0.6), Math.min(1, fl[0] + t * 0.6 + 0.15), 1, rng.next(), phase, lod === 0 ? 1 : 1.6, -0.08);
            }
          } else {
            // spruce: pendulous comb hanging under the branch + an upward-facing layer on top
            const hang = nrm(add([0, -1, 0], scl(a.d, 0.2)));
            const hw = scl(a.d, size * 0.42 * f);
            const n = nrm(add(crownN, [0, 0.3, 0]));
            m.card(add(a.p, [0, 0.05, 0]), hw, scl(hang, size * 0.85 * f), n, Math.min(1, fl[0] + t * 0.6), Math.min(1, fl[0] + t * 0.6 + 0.25), 2, rng.next(), phase, lod === 0 ? 1 : 1.6, 0.1);
            if (lod === 0 || rng.next() < 0.25) {
              const ht = scl(nrm(add(side, scl(a.d, 0.3))), size * 0.6 * f);
              m.card(sub(a.p, scl(ht, 0.5)), scl(a.d, size * 0.3 * f), ht, nrm(add([0, 1, 0], crownN)), Math.min(1, fl[0] + t * 0.6), Math.min(1, fl[0] + t * 0.6), 2, rng.next(), phase, lod === 0 ? 1 : 1.6, 0);
            }
          }
        }
      }
    }
  }
  // leader / top
  if (sp !== Species.Pine) {
    const top = trunk[trunk.length - 1];
    const s = lod === 0 ? 0.9 : 1.6;
    for (let c = 0; c < 3; c++) {
      const hw = scl(rotAxis([1, 0, 0], UP, (c / 3) * Math.PI), s * 0.3);
      m.card(sub(top, [0, s * 0.6, 0]), hw, [0, s, 0], nrm(rotAxis([1, 0.4, 0], UP, (c / 3) * Math.PI)), 0.5, 0.7, sp === Species.Fir ? 1 : 2, rng.next(), rng.next(), 1, 0);
    }
  }
  return m;
}

// ------------------------------------------------------------------------------------------ broadleaves
function broadleaf(sp: Species, rng: Rng, lod: number): MeshBuilder {
  const m = new MeshBuilder();
  const H = sp === Species.Beech ? rng.range(21, 29) : sp === Species.Birch ? rng.range(14, 19) : rng.range(12, 17);
  const R0 = H * (sp === Species.Beech ? 0.0155 : sp === Species.Birch ? 0.01 : 0.0125);
  const crownBase = H * (sp === Species.Beech ? rng.range(0.32, 0.45) : sp === Species.Birch ? rng.range(0.3, 0.42) : rng.range(0.25, 0.35));
  const crownR = H * (sp === Species.Beech ? rng.range(0.3, 0.38) : sp === Species.Birch ? rng.range(0.17, 0.22) : rng.range(0.2, 0.25));
  const cy = (crownBase + H) / 2, ry = (H - crownBase) / 2;
  const center: V3 = [rng.range(-0.5, 0.5), cy, rng.range(-0.5, 0.5)];
  // distance along a ray from p to the crown ellipsoid surface
  const toEnvelope = (p: V3, d: V3) => {
    const q: V3 = [(p[0] - center[0]) / crownR, (p[1] - center[1]) / ry, (p[2] - center[2]) / crownR];
    const dd: V3 = [d[0] / crownR, d[1] / ry, d[2] / crownR];
    const a = dd[0] ** 2 + dd[1] ** 2 + dd[2] ** 2, b = 2 * (q[0] * dd[0] + q[1] * dd[1] + q[2] * dd[2]), c = q[0] ** 2 + q[1] ** 2 + q[2] ** 2 - 1;
    const disc = b * b - 4 * a * c;
    if (disc < 0) return 0.5;
    return Math.max(0.3, (-b + Math.sqrt(disc)) / (2 * a));
  };
  const sides = lod === 0 ? 10 : 6;
  const forkH = H * (sp === Species.Beech ? rng.range(0.5, 0.68) : sp === Species.Birch ? rng.range(0.82, 0.9) : rng.range(0.75, 0.86));
  const lean: V3 = [rng.range(-1, 1) * 0.03, 1, rng.range(-1, 1) * 0.03];
  const trunk = polyline([0, 0, 0], lean, forkH, 9, (_t, d) => add(d, [rng.range(-0.02, 0.02), 0, rng.range(-0.02, 0.02)]));
  const trR = trunk.map((_, i) => { const t = i / (trunk.length - 1); return R0 * (1 - 0.35 * t) * (1 + 0.5 * Math.exp(-t * 18)); });
  m.tube(trunk, trR, trunk.map((_, i) => (i / (trunk.length - 1)) ** 2 * 0.2), sides, rng.next(), false, 2);
  const leafLayer = sp === Species.Beech ? 0 : sp === Species.Birch ? 4 : 5;
  const cardSize = lod === 0 ? (sp === Species.Beech ? 0.95 : sp === Species.Birch ? 0.7 : 0.8) : (sp === Species.Beech ? 2.3 : 1.8);
  const cardSpacing = lod === 0 ? 0.48 : 1.15;
  const pendulous = sp === Species.Birch;

  const leaves = (pts: V3[], from: number, flex0: number, phase: number) => {
    const L = pts.length > 1 ? len(sub(pts[pts.length - 1], pts[0])) : 0;
    const clump = lod === 0 ? 2 : 1;
    for (let t = from + rng.range(0, 0.1); t <= 1.0001; t += cardSpacing / Math.max(L, 0.5)) {
      const a = along(pts, Math.min(1, t));
      const out = nrm(sub(a.p, center));
      for (let c = 0; c < clump; c++) {
        const s = cardSize * rng.range(0.75, 1.2);
        const jit: V3 = [rng.range(-0.5, 0.5), rng.range(-0.3, 0.5), rng.range(-0.5, 0.5)];
        let ht: V3;
        if (pendulous) ht = scl(nrm(add([0, -1, 0], add(scl(out, 0.45), scl(jit, 0.6)))), s);
        else ht = scl(nrm(add(add(scl(out, 0.7), scl(a.d, 0.45)), add(jit, [0, 0.3, 0]))), s);
        const side = nrm(crs(ht, out));
        const hw = scl(nrm(rotAxis(side, nrm(ht), rng.range(-0.9, 0.9))), s * 0.5);
        const n = nrm(add(out, [0, 0.45, 0]));
        const base = add(pendulous ? a.p : sub(a.p, scl(ht, 0.2)), scl(out, rng.range(-0.15, 0.25) * s));
        m.card(base, hw, ht, n, flex0 + 0.25, Math.min(1, flex0 + 0.45), leafLayer, rng.next(), phase, lod === 0 ? 1 : 1.6, pendulous ? 0.1 : -0.12);
      }
    }
  };

  const limb = (start: V3, dir: V3, length: number, r0: number, level: number, flex0: number) => {
    const n = lod === 0 ? (level === 0 ? 6 : 4) : (level === 0 ? 4 : 3);
    const photo = sp === Species.Birch ? (level === 0 ? 0.06 : -0.18) : 0.1;
    const pts = polyline(start, dir, length, n, (_t, d) => add(d, [rng.range(-0.08, 0.08), photo, rng.range(-0.08, 0.08)]));
    const phase = rng.next();
    const fl = pts.map((_, i) => Math.min(1, flex0 + (i / (n - 1)) * (0.45 - level * 0.1)));
    if (lod === 0 || level === 0) m.tube(pts, pts.map((_, i) => r0 * (1 - (i / (n - 1)) * 0.8)), fl, lod === 0 ? (level === 0 ? 6 : 4) : 4, phase, true);
    if (level < (lod === 0 ? 2 : 1)) {
      const nSub = lod === 0 ? rng.int(4, 7) : rng.int(3, 5);
      for (let k = 0; k < nSub; k++) {
        const t = rng.range(0.3, 0.92);
        const a = along(pts, t);
        const sd = rotAxis(perp(a.d), a.d, rng.range(0, 6.28));
        const d = nrm(add(scl(a.d, 1.0), scl(sd, rng.range(0.6, 1.1))));
        const l = Math.min(length * rng.range(0.35, 0.6), toEnvelope(a.p, d) * rng.range(0.7, 1.0));
        if (l > 0.4) limb(a.p, d, l, r0 * 0.45, level + 1, fl[Math.round(t * (n - 1))]);
      }
    }
    if (level >= 1 || lod === 1) leaves(pts, level >= 1 ? 0.25 : 0.55, flex0, phase);
    else leaves(pts, 0.7, flex0, phase);
  };

  // main limbs from the crown base up the trunk, then the leaders at the fork
  const nLimb = lod === 0 ? (sp === Species.Beech ? rng.int(7, 10) : rng.int(8, 12)) : (sp === Species.Beech ? rng.int(5, 7) : rng.int(5, 7));
  let az = rng.range(0, 6.28);
  for (let i = 0; i < nLimb; i++) {
    const y = crownBase + (forkH - crownBase) * ((i + rng.range(0.2, 0.8)) / nLimb);
    const a = along(trunk, Math.min(1, y / forkH));
    az += 2.39996 + rng.range(-0.3, 0.3);
    const up = sp === Species.Beech ? rng.range(0.55, 1.0) : sp === Species.Birch ? rng.range(0.35, 0.7) : rng.range(0.2, 0.55);
    const d = nrm([Math.cos(az), up, Math.sin(az)]);
    const l = toEnvelope(a.p, d) * rng.range(0.75, 0.98);
    limb(a.p, d, l, R0 * 0.38, 0, 0.12);
  }
  const top = trunk[trunk.length - 1];
  const nLead = sp === Species.Beech ? rng.int(2, 4) : 1;
  for (let i = 0; i < nLead; i++) {
    const a = rng.range(0, 6.28);
    const tilt = nLead === 1 ? 0.08 : rng.range(0.25, 0.5);
    const d = nrm([Math.cos(a) * tilt, 1, Math.sin(a) * tilt]);
    const l = toEnvelope(top, d) * rng.range(0.85, 0.98);
    limb(top, d, l, R0 * (nLead === 1 ? 0.6 : 0.45), 0, 0.15);
  }
  return m;
}

export function buildTree(sp: Species, variant: number, seed: number): TreeModel {
  const lod: BuiltMesh[] = [];
  let height = 0, radius = 0;
  for (let l = 0; l < 2; l++) {
    const rng = new Rng(seed * 7919 + sp * 131 + variant * 17);
    const mb = sp === Species.Beech || sp === Species.Birch || sp === Species.Alder ? broadleaf(sp, rng, l) : conifer(sp, rng, l);
    const b = mb.build();
    lod.push(b);
    height = Math.max(height, b.maxY);
    radius = Math.max(radius, b.maxR);
  }
  return { lod, height, radius };
}

// ------------------------------------------------------------------------------------------ props
/** angular volcanic block: subdivided octahedron, noise-displaced then cut by random planes */
export function buildRock(variant: number, seed: number): TreeModel {
  const lod: BuiltMesh[] = [];
  for (let l = 0; l < 2; l++) {
    const rng = new Rng(seed * 31 + variant * 977 + 5);
    const m = new MeshBuilder();
    const subdiv = l === 0 ? 3 : 2;
    // build icosphere
    const t = (1 + Math.sqrt(5)) / 2;
    let V: V3[] = ([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]] as V3[]).map(nrm);
    let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let s = 0; s < subdiv; s++) {
      const cache = new Map<number, number>(); const F2: number[][] = [];
      const mid = (a: number, b: number) => { const k = a < b ? a * 65536 + b : b * 65536 + a; let r = cache.get(k); if (r === undefined) { V.push(nrm(lerp3(V[a], V[b], 0.5))); r = V.length - 1; cache.set(k, r); } return r; };
      for (const [a, b, c] of F) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); F2.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      F = F2;
    }
    const sx = rng.range(0.9, 1.5), sy = rng.range(0.45, 0.8), sz = rng.range(0.8, 1.3);
    const planes: [V3, number][] = [];
    for (let i = 0; i < 7; i++) planes.push([nrm([rng.range(-1, 1), rng.range(-0.6, 1), rng.range(-1, 1)]), rng.range(0.55, 0.85)]);
    V = V.map((v) => {
      let r = 1 + 0.12 * Math.sin(v[0] * 5 + variant) * Math.sin(v[1] * 4.3) * Math.sin(v[2] * 5.7 + 1);
      for (const [n, d] of planes) { const k = v[0] * n[0] + v[1] * n[1] + v[2] * n[2]; if (k * r > d) r = d / k; }
      return [v[0] * r * sx, v[1] * r * sy + sy * 0.35, v[2] * r * sz] as V3;
    });
    // flat-ish shading per face (faceted basalt) — duplicate vertices per face
    for (const [a, b, c] of F) {
      const n = nrm(crs(sub(V[b], V[a]), sub(V[c], V[a])));
      const ia = m.v(V[a], n, V[a][0] + V[a][2], V[a][1], 0, 2, 0, rng.next(), 0);
      const ib = m.v(V[b], n, V[b][0] + V[b][2], V[b][1], 0, 2, 0, rng.next(), 0);
      const ic = m.v(V[c], n, V[c][0] + V[c][2], V[c][1], 0, 2, 0, rng.next(), 0);
      m.idxA.push(ia, ib, ic);
    }
    lod.push(m.build());
  }
  return { lod, height: lod[0].maxY, radius: lod[0].maxR };
}

/** fallen trunk with broken ends (variant 0-1) or a cut stump (variant 2) */
export function buildDeadwood(variant: number, seed: number): TreeModel {
  const lod: BuiltMesh[] = [];
  for (let l = 0; l < 2; l++) {
    const rng = new Rng(seed * 13 + variant * 101 + 3);
    const m = new MeshBuilder();
    if (variant < 2) {
      const L = rng.range(4, 9), r = rng.range(0.16, 0.32);
      const pts: V3[] = [];
      for (let i = 0; i <= 6; i++) { const t = i / 6; pts.push([(t - 0.5) * L, r * 0.85 + Math.sin(t * 3) * 0.05, Math.sin(t * 2.2 + variant) * 0.25]); }
      m.tube(pts, pts.map((_, i) => r * (1 - 0.3 * i / 6)), pts.map(() => 0), l === 0 ? 9 : 5, rng.next(), false, 2);
      // a couple of broken branch stubs
      for (let k = 0; k < (l === 0 ? 3 : 1); k++) {
        const a = along(pts, rng.range(0.2, 0.8));
        const d = nrm([rng.range(-0.3, 0.3), rng.range(0.4, 1), rng.range(-1, 1)]);
        m.tube([a.p, add(a.p, scl(d, rng.range(0.4, 1.0)))], [r * 0.3, r * 0.12], [0, 0], 4, 0, true);
      }
    } else {
      const r = rng.range(0.25, 0.4), h = rng.range(0.3, 0.6);
      m.tube([[0, 0, 0], [0, h * 0.6, 0], [0, h, 0]], [r * 1.3, r, r * 0.97], [0, 0, 0], l === 0 ? 10 : 6, 0, true, 2);
    }
    lod.push(m.build());
  }
  return { lod, height: lod[0].maxY, radius: lod[0].maxR };
}
