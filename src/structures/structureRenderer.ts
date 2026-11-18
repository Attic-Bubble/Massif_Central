// Static structure mesh (buron, walls, debris): one draw call, also rendered into the near cascades.

import { BU, Gpu, HDR_FORMAT } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Globals } from '../render/globals';
import { Drawable, FrameContext } from '../render/renderer';
import { MeshBuilder, VSTRIDE } from '../vegetation/meshBuilder';
import { Collider } from '../camera/camera';
import { Segment } from './buron';

export class StructureRenderer implements Drawable, Collider {
  name = 'structures';
  private vb: GPUBuffer;
  private ib: GPUBuffer;
  private count: number;
  private pipe: GPURenderPipeline | null = null;
  private shadowPipe: GPURenderPipeline | null = null;
  private layout1: GPUBindGroupLayout;
  private bg1: GPUBindGroup;
  private ub: GPUBuffer;
  readonly triangles: number;
  center: [number, number] = [0, 0];

  constructor(private gpu: Gpu, private globals: Globals, mesh: MeshBuilder, readonly segments: Segment[]) {
    const b = mesh.build();
    this.vb = gpu.bufferFrom(new Uint8Array(b.vb), BU.VERTEX, 'structVB');
    this.ib = gpu.bufferFrom(b.ibA, BU.INDEX, 'structIB');
    this.count = b.ibA.length;
    this.triangles = this.count / 3;
    const d = gpu.device;
    this.layout1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }] });
    const u = new Uint32Array(64 * 5);
    for (let v = 0; v < 5; v++) u[v * 64] = v;
    this.ub = gpu.bufferFrom(u, BU.UNIFORM, 'structU');
    this.bg1 = d.createBindGroup({ layout: this.layout1, entries: [{ binding: 0, resource: { buffer: this.ub, size: 16 } }] });
  }

  createPipelines(sampleCount: number) {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('structure'), 'structure');
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.globals.layout, this.layout1] });
    const vbl: GPUVertexBufferLayout = { arrayStride: VSTRIDE, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'snorm8x4' },
      { shaderLocation: 2, offset: 16, format: 'unorm16x2' }, { shaderLocation: 3, offset: 20, format: 'unorm8x4' },
    ] };
    this.pipe = d.createRenderPipeline({
      label: 'structure', layout,
      vertex: { module: m, entryPoint: 'vs', buffers: [vbl] },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      multisample: { count: sampleCount },
    });
    this.shadowPipe = d.createRenderPipeline({
      label: 'structure-shadow', layout,
      vertex: { module: m, entryPoint: 'vs', buffers: [vbl] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2 },
    });
  }

  private far(ctx: { cam: { pos: number[] } }) {
    return Math.hypot(ctx.cam.pos[0] - this.center[0], ctx.cam.pos[2] - this.center[1]) > 1800;
  }

  draw(pass: GPURenderPassEncoder, ctx: FrameContext): number {
    if (!this.pipe || this.far(ctx)) return 0;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, ctx.globalsBG);
    pass.setBindGroup(1, this.bg1, [0]);
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, 'uint32');
    pass.drawIndexed(this.count);
    return 1;
  }

  drawShadow(pass: GPURenderPassEncoder, cascade: number, bg: GPUBindGroup): number {
    if (!this.shadowPipe || cascade > 2) return 0;
    pass.setPipeline(this.shadowPipe);
    pass.setBindGroup(0, bg);
    pass.setBindGroup(1, this.bg1, [(1 + cascade) * 256]);
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, 'uint32');
    pass.drawIndexed(this.count);
    return 1;
  }

  /** camera collision against wall segments (capsule vs. thick segment in XZ) */
  resolve(x: number, y: number, z: number, radius: number) {
    for (const s of this.segments) {
      if (y > s.top) continue;
      const dx = s.bx - s.ax, dz = s.bz - s.az;
      const dd = dx * dx + dz * dz || 1;
      let t = ((x - s.ax) * dx + (z - s.az) * dz) / dd;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const px = s.ax + dx * t, pz = s.az + dz * t;
      const ex = x - px, ez = z - pz;
      const d = Math.hypot(ex, ez);
      const min = s.half + radius;
      if (d < min && d > 1e-5) { x = px + (ex / d) * min; z = pz + (ez / d) * min; }
    }
    return { x, z, floor: null };
  }
}
