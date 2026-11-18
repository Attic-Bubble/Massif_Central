// Dev helper: draw a hillshade / map of the generated heightfield into a 2D canvas (?preview=map).
import { Grid } from './heightfield';

export function hillshade(g: Grid, out: HTMLCanvasElement, opts: { x0: number; z0: number; size: number; px: number; lines?: { pts: [number, number][]; kind: number }[]; overlay?: (x: number, z: number) => [number, number, number] | null }) {
  const { px } = opts;
  out.width = px; out.height = px;
  const ctx = out.getContext('2d')!;
  const img = ctx.createImageData(px, px);
  const L = [-0.6, 0.55, -0.55];
  const ll = Math.hypot(L[0], L[1], L[2]);
  L[0] /= ll; L[1] /= ll; L[2] /= ll;
  const step = opts.size / px;
  for (let j = 0; j < px; j++) {
    for (let i = 0; i < px; i++) {
      const x = opts.x0 + i * step, z = opts.z0 + j * step;
      const e = Math.max(step, g.spacing);
      const hx = g.bilinear(x + e, z) - g.bilinear(x - e, z);
      const hz = g.bilinear(x, z + e) - g.bilinear(x, z - e);
      const nx = -hx, ny = 2 * e, nz = -hz, nl = Math.hypot(nx, ny, nz);
      const d = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) / nl);
      const h = g.bilinear(x, z);
      // hypsometric tint
      const t = Math.min(1, Math.max(0, (h - 800) / 1000));
      let r = 90 + 120 * t, gg = 120 + 80 * t, b = 80 + 100 * t;
      if (h > 1450) { r = 175 + (h - 1450) * 0.15; gg = 170; b = 140; }
      const ov = opts.overlay?.(x, z);
      if (ov) { r = ov[0]; gg = ov[1]; b = ov[2]; }
      const s = 0.25 + 0.95 * d;
      const k = (j * px + i) * 4;
      // contour every 50 m
      const c = Math.abs(((h / 50) % 1) - 0.5) > 0.47 ? 0.8 : 1;
      img.data[k] = Math.min(255, r * s * c);
      img.data[k + 1] = Math.min(255, gg * s * c);
      img.data[k + 2] = Math.min(255, b * s * c);
      img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  if (opts.lines) {
    for (const L of opts.lines) {
      ctx.strokeStyle = L.kind === 0 ? 'rgba(40,80,255,0.8)' : 'rgba(0,200,255,0.8)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      L.pts.forEach(([x, z], i) => { const u = (x - opts.x0) / step, v = (z - opts.z0) / step; if (i) ctx.lineTo(u, v); else ctx.moveTo(u, v); });
      ctx.stroke();
    }
  }
}
