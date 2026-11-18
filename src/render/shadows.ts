// Cascaded shadow maps for the sun (stable, texel-snapped bounding-sphere cascades).
// Terrain-on-terrain shadows come from the horizon map; cascades carry vegetation, rocks and buildings.

import { settings } from '../core/config';
import { Mat4, mat4, mul4, ortho, viewFromBasis, Vec3, cross3, normalize3 } from '../core/math';
import { BU, Gpu } from '../gpu/gpu';
import { CameraState } from './frame';

export interface ShadowCaster {
  /** draw into cascade `c` (light view-projection already in the shadow uniform for that cascade) */
  drawShadow(pass: GPURenderPassEncoder, cascade: number, bg: GPUBindGroup): number;
}

export class Shadows {
  tex!: GPUTexture;
  size = 0;
  count = 0;
  readonly mats: Mat4[] = [mat4(), mat4(), mat4(), mat4()];
  readonly splits: number[] = [0, 0, 0, 0];
  readonly centers: Vec3[] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
  readonly radii = [0, 0, 0, 0];
  /** per-cascade uniform: shadowVP + light dir + cascade index (used by caster vertex shaders) */
  readonly cascadeU: GPUBuffer;
  private tmpV = mat4();
  private tmpP = mat4();
  casters: ShadowCaster[] = [];

  constructor(private gpu: Gpu) {
    this.cascadeU = gpu.buffer(256 * 4, BU.UNIFORM | BU.COPY_DST, 'cascadeU');
    this.resize(settings.q.shadowSize, settings.q.cascades);
  }

  resize(size: number, count: number) {
    if (size === this.size && count === this.count && this.tex) return;
    this.tex?.destroy();
    this.size = size;
    this.count = count;
    this.tex = this.gpu.device.createTexture({
      size: [size, size, 4],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      label: 'csm' + size,
    });
    this.views = [0, 1, 2, 3].map((l) => this.tex.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));
    this.version++;
  }
  views: GPUTextureView[] = [];
  version = 0;

  update(cam: CameraState, sun: Vec3) {
    const q = settings.q;
    const n = this.count;
    const far = q.shadowDistance;
    const near = 0.5;
    for (let i = 0; i < 4; i++) {
      const f = (i + 1) / n;
      const lg = near * Math.pow(far / near, f), un = near + (far - near) * f;
      this.splits[i] = i < n ? lg * 0.78 + un * 0.22 : far;
    }
    const tanY = Math.tan(cam.fovY / 2), tanX = tanY * 16 / 9;
    const L = normalize3([sun[0], Math.max(sun[1], 0.05), sun[2]] as Vec3);
    const up: Vec3 = Math.abs(L[1]) > 0.99 ? [1, 0, 0] : [0, 1, 0];
    const rt = normalize3(cross3([0, 0, 0], up, L));
    const uu = cross3([0, 0, 0], L, rt);
    let prev = near;
    for (let i = 0; i < n; i++) {
      const d0 = prev, d1 = this.splits[i];
      prev = d1;
      // bounding sphere of the frustum slice (centre on the view axis)
      const k = (tanX * tanX + tanY * tanY);
      let zc = 0.5 * (d0 + d1) * (1 + k);
      if (zc > d1) zc = d1;
      const r = Math.sqrt((d1 - zc) * (d1 - zc) + d1 * d1 * k);
      const c: Vec3 = [cam.pos[0] + cam.fwd[0] * zc, cam.pos[1] + cam.fwd[1] * zc, cam.pos[2] + cam.fwd[2] * zc];
      // snap the centre to shadow texels in light space
      const texel = (2 * r) / this.size;
      const cx = rt[0] * c[0] + rt[1] * c[1] + rt[2] * c[2];
      const cy = uu[0] * c[0] + uu[1] * c[1] + uu[2] * c[2];
      const sx = Math.round(cx / texel) * texel - cx, sy = Math.round(cy / texel) * texel - cy;
      const cs: Vec3 = [c[0] + rt[0] * sx + uu[0] * sy, c[1] + rt[1] * sx + uu[1] * sy, c[2] + rt[2] * sx + uu[2] * sy];
      const back = r + 600; // include casters between the slice and the sun
      const eye: Vec3 = [cs[0] + L[0] * back, cs[1] + L[1] * back, cs[2] + L[2] * back];
      const fwd: Vec3 = [-L[0], -L[1], -L[2]];
      viewFromBasis(this.tmpV, eye, rt, uu, fwd);
      ortho(this.tmpP, -r, r, -r, r, 1, back + r + 50);
      mul4(this.mats[i], this.tmpP, this.tmpV);
      this.centers[i] = cs;
      this.radii[i] = r;
    }
    for (let i = n; i < 4; i++) this.mats[i].set(this.mats[Math.max(0, n - 1)]);
    // per-cascade uniform blocks (256-byte aligned for dynamic offsets)
    const data = new Float32Array(256);
    for (let i = 0; i < 4; i++) {
      data.set(this.mats[i], i * 64);
      data.set([L[0], L[1], L[2], i], i * 64 + 16);
      const cc = this.centers[i];
      data.set([cc[0], cc[1], cc[2], this.radii[i]], i * 64 + 20);
    }
    this.gpu.queue.writeBuffer(this.cascadeU, 0, data);
  }

  render(enc: GPUCommandEncoder, bgFor: (cascade: number) => GPUBindGroup): number {
    let calls = 0;
    for (let i = 0; i < this.count; i++) {
      const pass = enc.beginRenderPass({
        label: 'shadow' + i,
        colorAttachments: [],
        depthStencilAttachment: { view: this.views[i], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      for (const c of this.casters) calls += c.drawShadow(pass, i, bgFor(i));
      pass.end();
    }
    return calls;
  }
}
