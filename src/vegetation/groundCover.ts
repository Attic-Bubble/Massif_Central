// Ground cover rings around the camera (grass, bracken, shrubs). See shaders/groundcover.wgsl.

import { settings } from '../core/config';
import { BU, Gpu, HDR_FORMAT } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Globals } from '../render/globals';
import { Drawable, FrameContext } from '../render/renderer';

interface Ring { cell: number; rMin: number; rMax: number; kind: number; cards: number; size: number }

export class GroundCover implements Drawable {
  name = 'groundcover';
  private pipe: GPURenderPipeline | null = null;
  private layout: GPUBindGroupLayout;
  private ubuf: GPUBuffer;
  private bg: GPUBindGroup | null = null;
  private rings: Ring[] = [];
  private grids: number[] = [];
  instances = 0;

  constructor(private gpu: Gpu, private globals: Globals, private atlas: GPUTexture) {
    const d = gpu.device;
    this.layout = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, texture: { viewDimension: '2d-array' } },
    ] });
    this.ubuf = gpu.buffer(256 * 8, BU.UNIFORM | BU.COPY_DST, 'gcU');
  }

  createPipelines(sampleCount: number) {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('groundcover'), 'groundcover');
    this.pipe = d.createRenderPipeline({
      label: 'groundcover',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.globals.layout, this.layout] }),
      vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format: HDR_FORMAT }], constants: { ALPHA_CUT: sampleCount > 1 ? 0.02 : 0.5 } },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      multisample: { count: sampleCount, alphaToCoverageEnabled: sampleCount > 1 },
    });
    this.bg = d.createBindGroup({ layout: this.layout, entries: [
      { binding: 0, resource: { buffer: this.ubuf, size: 32 } },
      { binding: 1, resource: this.atlas.createView({ dimension: '2d-array' }) },
    ] });
  }

  private updateRings() {
    const q = settings.q;
    const k = Math.max(0.2, q.groundCover * Math.min(1.5, settings.vegetationDensity));
    const D = q.groundCoverDistance * settings.renderDistance;
    const c = 1 / Math.sqrt(k);
    this.rings = [
      { cell: 0.26 * c, rMin: 0, rMax: Math.min(18, D * 0.25), kind: 0, cards: 3, size: 0.3 },
      { cell: 0.6 * c, rMin: Math.min(18, D * 0.25), rMax: Math.min(45, D * 0.55), kind: 0, cards: 2, size: 0.42 },
      { cell: 1.4 * c, rMin: Math.min(45, D * 0.55), rMax: D, kind: 0, cards: 2, size: 0.6 },
      { cell: 1.1 * c, rMin: 0, rMax: D * 0.8, kind: 1, cards: 5, size: 0.9 },
      { cell: 1.5 * c, rMin: 0, rMax: D * 0.7, kind: 2, cards: 3, size: 0.55 },
    ];
    const data = new Float32Array(64 * this.rings.length);
    this.grids = [];
    this.rings.forEach((r, i) => {
      const grid = Math.ceil((r.rMax * 2) / r.cell) + 2;
      this.grids.push(grid);
      data.set([r.cell, grid, r.rMin, r.rMax, r.kind, r.cards, 1, r.size], i * 64);
    });
    this.gpu.queue.writeBuffer(this.ubuf, 0, data);
  }

  draw(pass: GPURenderPassEncoder, ctx: FrameContext): number {
    if (!this.pipe || !this.bg || settings.q.groundCover <= 0) return 0;
    this.updateRings();
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, ctx.globalsBG);
    let n = 0;
    this.rings.forEach((r, i) => {
      if (r.rMax <= r.rMin) return;
      const g = this.grids[i];
      pass.setBindGroup(1, this.bg!, [i * 256]);
      pass.draw(r.cards * 12, g * g);
      n += g * g;
    });
    this.instances = n;
    return this.rings.length;
  }
}
