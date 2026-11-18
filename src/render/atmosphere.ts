// Atmosphere renderer: LUTs (once), sky-view LUT + ambient SH + froxel volume (per frame), sky draw.

import { settings } from '../core/config';
import { BU, Gpu, HDR_FORMAT, TU } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Globals } from './globals';

export class Atmosphere {
  readonly transmit: GPUTexture;
  readonly ms: GPUTexture;
  readonly skyView: GPUTexture;
  readonly out: GPUBuffer;
  froxScat!: GPUTexture;
  froxTrans!: GPUTexture;
  skyFog!: GPUTexture;
  readonly froxNear = 1.5;
  readonly froxFar = 36000;
  private pipes!: Record<'transmittance' | 'multiscatter' | 'skyview' | 'ambient' | 'froxel', GPUComputePipeline>;
  private skyPipe: GPURenderPipeline | null = null;
  private skyBG1: GPUBindGroup | null = null;
  private dims: [number, number, number] = [0, 0, 0];
  private readback: GPUBuffer;
  private readbackBusy = false;
  /** last known sun illuminance at the camera and sky irradiance (for auto exposure) */
  sunLuma = 5;
  skyLuma = 0.8;

  constructor(private gpu: Gpu, private globals: Globals) {
    const d = gpu.device;
    const st = TU.TEXTURE_BINDING | TU.STORAGE_BINDING;
    this.transmit = d.createTexture({ size: [256, 64], format: 'rgba16float', usage: st, label: 'transmittance' });
    this.ms = d.createTexture({ size: [32, 32], format: 'rgba16float', usage: st, label: 'multiscatter' });
    this.skyView = d.createTexture({ size: [192, 108], format: 'rgba16float', usage: st, label: 'skyview' });
    this.out = gpu.buffer(128, BU.STORAGE | BU.COPY_SRC, 'atmoOut');
    this.readback = gpu.buffer(128, BU.MAP_READ | BU.COPY_DST, 'atmoReadback');
    this.resizeFroxels(settings.q.froxels);
  }

  resizeFroxels(f: [number, number, number]) {
    if (f[0] === this.dims[0] && f[1] === this.dims[1] && f[2] === this.dims[2]) return;
    this.froxScat?.destroy(); this.froxTrans?.destroy(); this.skyFog?.destroy();
    const d = this.gpu.device;
    const usage = TU.TEXTURE_BINDING | TU.STORAGE_BINDING;
    this.froxScat = d.createTexture({ size: f, dimension: '3d', format: 'rgba16float', usage, label: 'froxScat' });
    this.froxTrans = d.createTexture({ size: f, dimension: '3d', format: 'rgba16float', usage, label: 'froxTrans' });
    this.skyFog = d.createTexture({ size: [f[0], f[1]], format: 'rgba16float', usage, label: 'skyFog' });
    this.dims = [...f];
    this.skyBG1 = null;
    this.bgCache.clear();
  }
  get slices() { return this.dims[2]; }

  async init() {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('atmosphere'), 'atmosphere');
    const mk = (e: string) => d.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: e + '_main' } });
    const [a, b, c, e, f] = await Promise.all([mk('transmittance'), mk('multiscatter'), mk('skyview'), mk('ambient'), mk('froxel')]);
    this.pipes = { transmittance: a, multiscatter: b, skyview: c, ambient: e, froxel: f };
    // one-time LUTs
    const enc = d.createCommandEncoder();
    this.dispatch(enc, 'transmittance', null, [32, 8, 1]);
    this.dispatch(enc, 'multiscatter', null, [4, 4, 1]);
    this.gpu.queue.submit([enc.finish()]);
    await this.gpu.queue.onSubmittedWorkDone();
  }

  private bgCache = new Map<string, GPUBindGroup>();
  private bg(name: keyof Atmosphere['pipes'], frame: GPUBuffer | null, shadow: GPUTexture | null): GPUBindGroup {
    const key = name + (shadow ? shadow.label : '');
    let g = this.bgCache.get(key);
    if (g) return g;
    const G = this.globals;
    const all: Record<number, GPUBindingResource> = {
      0: { buffer: frame ?? this.out },
      1: G.sClamp,
      2: this.transmit.createView(),
      3: this.ms.createView(),
      4: this.skyView.createView(),
      5: this.transmit.createView(),
      6: this.ms.createView(),
      7: this.skyView.createView(),
      8: { buffer: this.out },
      9: this.froxScat.createView(),
      10: this.froxTrans.createView(),
      11: this.skyFog.createView(),
      12: G.horizon.createView(),
      13: G.horizonFar.createView(),
      14: (shadow ?? G.dummyShadow).createView({ dimension: '2d-array' }),
      15: G.sShadow,
    };
    const used: Record<string, number[]> = {
      transmittance: [5],
      multiscatter: [1, 2, 6],
      skyview: [0, 1, 2, 3, 7],
      ambient: [0, 1, 2, 4, 8],
      froxel: [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15],
    };
    g = this.gpu.device.createBindGroup({ layout: this.pipes[name].getBindGroupLayout(0), entries: used[name].map((b) => ({ binding: b, resource: all[b] })) });
    if (frame || name === 'transmittance' || name === 'multiscatter') this.bgCache.set(key, g);
    return g;
  }
  private frameBuf: GPUBuffer | null = null;
  private dispatch(enc: GPUCommandEncoder, name: keyof Atmosphere['pipes'], shadow: GPUTexture | null, wg: [number, number, number]) {
    const p = enc.beginComputePass({ label: name });
    p.setPipeline(this.pipes[name]);
    p.setBindGroup(0, this.bg(name, this.frameBuf, shadow));
    p.dispatchWorkgroups(wg[0], wg[1], wg[2]);
    p.end();
  }

  /** per frame: sky-view LUT + ambient (+ readback for exposure) */
  updateSky(enc: GPUCommandEncoder, frame: GPUBuffer) {
    this.frameBuf = frame;
    this.dispatch(enc, 'skyview', null, [24, 14, 1]);
    this.dispatch(enc, 'ambient', null, [1, 1, 1]);
    if (!this.readbackBusy) {
      enc.copyBufferToBuffer(this.out, 0, this.readback, 0, 128);
      this.readbackPending = true;
    }
  }
  private readbackPending = false;
  afterSubmit() {
    if (!this.readbackPending || this.readbackBusy) return;
    this.readbackPending = false;
    this.readbackBusy = true;
    this.readback.mapAsync(GPUMapMode.READ).then(() => {
      const f = new Float32Array(this.readback.getMappedRange());
      const l = (o: number) => 0.2126 * f[o] + 0.7152 * f[o + 1] + 0.0722 * f[o + 2];
      this.sunLuma = l(16);
      this.skyLuma = l(0) + l(4); // irradiance on an up-facing surface ≈ sh0 + sh1
      this.readback.unmap();
      this.readbackBusy = false;
    }).catch(() => { this.readbackBusy = false; });
  }

  /** per frame: froxel volume (after shadow maps) */
  updateFroxels(enc: GPUCommandEncoder, frame: GPUBuffer, shadow: GPUTexture) {
    this.frameBuf = frame;
    this.dispatch(enc, 'froxel', shadow, [Math.ceil(this.dims[0] / 8), Math.ceil(this.dims[1] / 8), 1]);
  }

  createSkyPipeline(sampleCount: number) {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('sky'), 'sky');
    const l1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} }] });
    this.skyPipe = d.createRenderPipeline({
      label: 'sky',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.globals.layout, l1] }),
      vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' },
      multisample: { count: sampleCount },
    });
    this.skyBG1 = null;
  }

  drawSky(pass: GPURenderPassEncoder, globalsBG: GPUBindGroup) {
    if (!this.skyPipe) return;
    if (!this.skyBG1) this.skyBG1 = this.gpu.device.createBindGroup({ layout: this.skyPipe.getBindGroupLayout(1), entries: [{ binding: 0, resource: this.skyFog.createView() }, { binding: 1, resource: this.skyView.createView() }] });
    pass.setPipeline(this.skyPipe);
    pass.setBindGroup(0, globalsBG);
    pass.setBindGroup(1, this.skyBG1);
    pass.draw(3);
  }
}
