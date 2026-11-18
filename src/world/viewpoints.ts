// Deterministic viewpoints chosen from the generated landscape (forest floor, pasture, ridge, ...).

import { WORLD } from '../core/config';
import { Viewpoint } from '../camera/camera';
import { World } from './world';

function yawToward(dx: number, dz: number) { return Math.atan2(dx, -dz); }

export function findViewpoints(w: World): Viewpoint[] {
  const e = w.eco, hf = w.hf;
  const E = e.size;
  const half = WORLD.playHalf * 0.85;
  const best = (score: (k: number, x: number, z: number) => number) => {
    let bk = -1, bs = -1e9, bx = 0, bz = 0;
    for (let j = 0; j < E; j += 3) {
      const z = -WORLD.detailHalf + j * e.spacing;
      if (Math.abs(z) > half) continue;
      for (let i = 0; i < E; i += 3) {
        const x = -WORLD.detailHalf + i * e.spacing;
        if (Math.abs(x) > half) continue;
        const k = j * E + i;
        const s = score(k, x, z);
        if (s > bs) { bs = s; bk = k; bx = x; bz = z; }
      }
    }
    return bk >= 0 ? { x: bx, z: bz, k: bk } : { x: 0, z: 0, k: 0 };
  };
  const downhill = (x: number, z: number) => {
    // direction of steepest descent over ~200 m (the view out over the valley)
    let bd = 0, ba = 0;
    for (let a = 0; a < 16; a++) {
      const an = (a / 16) * Math.PI * 2;
      const d = hf.height(x, z) - hf.height(x + Math.sin(an) * 250, z - Math.cos(an) * 250);
      if (d > bd) { bd = d; ba = an; }
    }
    return ba;
  };
  const vps: Viewpoint[] = [];
  // 1. forest floor in a mid-altitude mixed forest, not too steep
  {
    const p = best((k, x, z) => (e.forest[k] > 0.95 && !e.plantation[k] ? 1 : 0) * (1 - Math.min(1, e.slope[k] / 0.45)) * (e.height[k] > 1050 && e.height[k] < 1320 ? 1 : 0) - Math.hypot(x - 300, z - 400) / 8000);
    const g = hf.height(p.x, p.z);
    const a = downhill(p.x, p.z) + Math.PI / 2;
    vps.push({ name: 'Forest floor', pos: [p.x, g + 1.7, p.z], yaw: a, pitch: 0.02, walk: true });
  }
  // 2. high pasture with a view
  {
    const p = best((k, x, z) => (e.forest[k] < 0.02 && e.grassType[k] > 0.3 && e.grassType[k] < 0.7 ? 1 : 0) * (e.height[k] > 1300 && e.height[k] < 1480 ? 1 : 0) * (1 - Math.min(1, e.slope[k] / 0.3)) + e.convex[k] * 0.02 - Math.hypot(x + 300, z) / 9000);
    const g = hf.height(p.x, p.z);
    vps.push({ name: 'High pasture', pos: [p.x, g + 1.7, p.z], yaw: downhill(p.x, p.z), pitch: -0.06, walk: true });
  }
  // 3. ridge above the valleys (the main summit's shoulder)
  {
    const s = w.net.summits.find((q) => q.main) ?? w.net.summits[0];
    const dx = -s.x, dz = -s.z, l = Math.hypot(dx, dz) || 1;
    const x = s.x + (dx / l) * 220, z = s.z + (dz / l) * 220;
    const g = hf.height(x, z);
    vps.push({ name: 'Ridge', pos: [x, g + 1.7, z], yaw: yawToward(dx, dz), pitch: -0.1, walk: true });
  }
  // 4. valley overlook: a spur above a deep, forested valley holding the morning fog, side-lit by the low sun
  {
    let bs = -1e9, bp: [number, number, number, number] = [0, 0, 0, 0];
    const sunAz = Math.atan2(0.75, -0.25); // morning sun roughly east-south-east (yaw convention: atan2(dx, -dz))
    for (let z = -half; z <= half; z += 60) for (let x = -half; x <= half; x += 60) {
      const h = hf.height(x, z);
      if (h < 1230 || h > 1500) continue;
      for (let a = 0; a < 16; a++) {
        const yaw = (a / 16) * Math.PI * 2;
        const dx = Math.sin(yaw), dz = -Math.cos(yaw);
        let mn = 1e9, forest = 0, blocked = false;
        for (let d = 150; d <= 2400; d += 150) {
          const px = x + dx * d, pz = z + dz * d;
          const hh = hf.height(px, pz);
          if (d < 900 && hh > h + 15) blocked = true;
          mn = Math.min(mn, hh);
          const k = Math.round((pz + WORLD.detailHalf) / e.spacing) * E + Math.round((px + WORLD.detailHalf) / e.spacing);
          if (k >= 0 && k < E * E) forest += e.forest[k];
        }
        if (blocked) continue;
        const drop = h - mn;
        const side = 1 - Math.abs(Math.cos(yaw - sunAz));
        const sc = Math.min(drop, 480) + forest * 9 + side * 90 - Math.hypot(x, z) / 25;
        if (sc > bs) { bs = sc; bp = [x, z, yaw, drop]; }
      }
    }
    const [x, z, yaw, drop] = bp;
    const g = hf.height(x, z);
    vps.push({ name: 'Valley view', pos: [x, g + 28, z], yaw, pitch: -Math.atan(Math.max(80, drop * 0.55) / 1500), walk: false });
  }
  // 5. summit
  {
    const s = w.net.summits.find((q) => q.main) ?? w.net.summits[0];
    vps.push({ name: 'Summit', pos: [s.x, hf.height(s.x, s.z) + 2, s.z], yaw: yawToward(-s.x, -s.z), pitch: -0.12, walk: false });
  }
  // 6. aerial overview
  {
    vps.push({ name: 'Aerial', pos: [2600, 2350, 2900], yaw: yawToward(-2600, -2900), pitch: -0.3, walk: false });
  }
  return vps;
}
