// Post-processing: bloom pyramid and the tone-mapped composite to the canvas.

import { BU, Gpu, HDR_FORMAT, TU } from '../gpu/gpu';
import { wgsl } from '../shaders';

const LEVELS = 6;

export class Post {
  private pDownFirst!: GPURenderPipeline;
  private pDown!: GPURenderPipeline;
  private pUp!: GPURenderPipeline;
  private pComposite!: GPURenderPipeline;
  private sampler: GPUSampler;
  private chain: GPUTexture[] = [];
  private chainBG: GPUBindGroup[] = [];
  private upBG: GPUBindGroup[] = [];
  private inputBG: GPUBindGroup | null = null;
  private compositeBG0: GPUBindGroup | null = null;
  private compositeBG1: GPUBindGroup | null = null;
  readonly uniform: GPUBuffer;
  private u = new Float32Array(8);
  exposure = 1;
  bloom = 0.035;
  saturation = 0.96;
  vignette = 0.28;

  constructor(private gpu: Gpu) {
    this.sampler = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniform = gpu.buffer(32, BU.UNIFORM | BU.COPY_DST, 'postU');
  }

  async init() {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('post'), 'post');
    const l0 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    ] });
    const l1 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
    ] });
    this.l0 = l0; this.l1 = l1;
    const lay = d.createPipelineLayout({ bindGroupLayouts: [l0] });
    const blend: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
    const mk = (entry: string, format: GPUTextureFormat, add = false, layout = lay) => d.createRenderPipelineAsync({
      label: entry, layout,
      vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: entry, targets: [{ format, blend: add ? blend : undefined }] },
    });
    [this.pDownFirst, this.pDown, this.pUp, this.pComposite] = await Promise.all([
      mk('fs_down_first', HDR_FORMAT), mk('fs_down', HDR_FORMAT), mk('fs_up', HDR_FORMAT, true),
      mk('fs_composite', this.gpu.canvasFormat, false, d.createPipelineLayout({ bindGroupLayouts: [l0, l1] })),
    ]);
  }
  private l0!: GPUBindGroupLayout;
  private l1!: GPUBindGroupLayout;

  resize(hdr: GPUTexture) {
    for (const t of this.chain) t.destroy();
    this.chain = [];
    let w = hdr.width, h = hdr.height;
    for (let i = 0; i < LEVELS; i++) {
      w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
      this.chain.push(this.gpu.device.createTexture({ size: [w, h], format: HDR_FORMAT, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING, label: 'bloom' + i }));
    }
    const bg = (t: GPUTexture) => this.gpu.device.createBindGroup({ layout: this.l0, entries: [{ binding: 0, resource: t.createView() }, { binding: 1, resource: this.sampler }] });
    this.inputBG = bg(hdr);
    this.chainBG = this.chain.map(bg);
    this.upBG = this.chainBG;
    this.compositeBG0 = this.inputBG;
    this.compositeBG1 = this.gpu.device.createBindGroup({ layout: this.l1, entries: [{ binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: this.chain[0].createView() }] });
  }

  render(enc: GPUCommandEncoder, target: GPUTextureView, time: number) {
    const pass = (view: GPUTextureView, load: GPULoadOp, pipe: GPURenderPipeline, bgs: GPUBindGroup[]) => {
      const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: load, storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      p.setPipeline(pipe);
      bgs.forEach((b, i) => p.setBindGroup(i, b));
      p.draw(3);
      p.end();
    };
    // down
    pass(this.chain[0].createView(), 'clear', this.pDownFirst, [this.inputBG!]);
    for (let i = 1; i < LEVELS; i++) pass(this.chain[i].createView(), 'clear', this.pDown, [this.chainBG[i - 1]]);
    // up (additive)
    for (let i = LEVELS - 1; i > 0; i--) pass(this.chain[i - 1].createView(), 'load', this.pUp, [this.upBG[i]]);
    this.u[0] = this.exposure; this.u[1] = this.bloom; this.u[2] = time; this.u[3] = 0;
    this.u[4] = this.saturation; this.u[5] = this.vignette; this.u[6] = 0; this.u[7] = 0;
    this.gpu.queue.writeBuffer(this.uniform, 0, this.u);
    pass(target, 'clear', this.pComposite, [this.compositeBG0!, this.compositeBG1!]);
  }
}
