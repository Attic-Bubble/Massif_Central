// Global GPU resources shared by every scene pass: terrain textures, eco maps, shadow maps,
// atmosphere outputs, samplers, and the group(0) bind group layout (mirrors shaders/scene.wgsl).

import { WORLD } from '../core/config';
import { BU, Gpu, SS, TU } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Heightfield } from '../world/heightfield';

export class Globals {
  readonly sRepeat: GPUSampler;
  readonly sClamp: GPUSampler;
  readonly sShadow: GPUSampler;
  readonly sPoint: GPUSampler;
  readonly hDetail: GPUTexture;
  readonly hFar: GPUTexture;
  readonly nDetail: GPUTexture;
  readonly nFar: GPUTexture;
  readonly ecoA: GPUTexture;
  readonly ecoB: GPUTexture;
  readonly horizon: GPUTexture;
  readonly horizonFar: GPUTexture;
  readonly noise: GPUTexture;
  readonly dummyShadow: GPUTexture;
  readonly layout: GPUBindGroupLayout;
  readonly pipelineLayoutBase: GPUPipelineLayout;
  private attrPipe!: GPUComputePipeline;
  private horizonPipe!: GPUComputePipeline;
  private attrU: GPUBuffer;
  horizonSunKey = '';

  constructor(private gpu: Gpu) {
    const d = gpu.device;
    this.sRepeat = d.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8 });
    this.sClamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
    this.sShadow = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
    this.sPoint = d.createSampler({});
    const DS = WORLD.detailSize, FS = WORLD.farSize, ES = WORLD.ecoSize;
    const tex = (w: number, f: GPUTextureFormat, usage: number, label: string, mips = 1) => d.createTexture({ size: [w, w], format: f, usage, label, mipLevelCount: mips });
    this.hDetail = tex(DS, 'r32float', TU.TEXTURE_BINDING | TU.COPY_DST | TU.COPY_SRC, 'hDetail');
    this.hFar = tex(FS, 'r32float', TU.TEXTURE_BINDING | TU.COPY_DST, 'hFar');
    this.nDetail = tex(DS, 'rgba8unorm', TU.TEXTURE_BINDING | TU.STORAGE_BINDING, 'nDetail');
    this.nFar = tex(FS, 'rgba8unorm', TU.TEXTURE_BINDING | TU.STORAGE_BINDING, 'nFar');
    this.ecoA = tex(ES, 'rgba8unorm', TU.TEXTURE_BINDING | TU.COPY_DST, 'ecoA');
    this.ecoB = tex(ES, 'rgba8unorm', TU.TEXTURE_BINDING | TU.COPY_DST, 'ecoB');
    this.horizon = tex(ES / 2, 'rgba8unorm', TU.TEXTURE_BINDING | TU.STORAGE_BINDING, 'horizon');
    this.horizonFar = tex(FS / 2, 'rgba8unorm', TU.TEXTURE_BINDING | TU.STORAGE_BINDING, 'horizonFar');
    this.noise = tex(512, 'rgba8unorm', TU.TEXTURE_BINDING | TU.STORAGE_BINDING, 'noise', 10);
    this.dummyShadow = d.createTexture({ size: [1, 1, 1], format: 'depth32float', usage: TU.TEXTURE_BINDING | TU.RENDER_ATTACHMENT, label: 'dummyShadow' });
    this.attrU = gpu.buffer(96, BU.UNIFORM | BU.COPY_DST, 'attrU');

    const VF = SS.VERTEX | SS.FRAGMENT;
    const t = (binding: number, sampleType: GPUTextureSampleType = 'float', viewDimension: GPUTextureViewDimension = '2d'): GPUBindGroupLayoutEntry => ({ binding, visibility: VF, texture: { sampleType, viewDimension } });
    this.layout = d.createBindGroupLayout({
      label: 'globals',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: VF, sampler: { type: 'filtering' } },
        { binding: 2, visibility: VF, sampler: { type: 'filtering' } },
        { binding: 3, visibility: VF, sampler: { type: 'comparison' } },
        t(4, 'unfilterable-float'), t(5, 'unfilterable-float'),
        t(6), t(7), t(8), t(9),
        t(10, 'depth', '2d-array'),
        t(11), t(12), t(13),
        t(14, 'float', '3d'), t(15, 'float', '3d'),
        { binding: 16, visibility: VF, buffer: { type: 'read-only-storage' } },
        t(17),
      ],
    });
    this.pipelineLayoutBase = d.createPipelineLayout({ bindGroupLayouts: [this.layout] });
  }

  async init() {
    const d = this.gpu.device;
    const attrMod = this.gpu.shader(wgsl('terrain_attr'), 'terrain_attr');
    this.attrPipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: attrMod, entryPoint: 'attr_main' } });
    this.horizonPipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: attrMod, entryPoint: 'horizon_main' } });
    await this.bakeNoise();
  }

  private async bakeNoise() {
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('noise_bake'), 'noise_bake');
    const bake = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'bake_main' } });
    const mip = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'mip_main' } });
    const enc = d.createCommandEncoder();
    let p = enc.beginComputePass();
    p.setPipeline(bake);
    p.setBindGroup(0, d.createBindGroup({ layout: bake.getBindGroupLayout(0), entries: [{ binding: 0, resource: this.noise.createView({ baseMipLevel: 0, mipLevelCount: 1 }) }] }));
    p.dispatchWorkgroups(64, 64);
    p.end();
    for (let l = 1; l < 10; l++) {
      const sz = 512 >> l;
      p = enc.beginComputePass();
      p.setPipeline(mip);
      p.setBindGroup(0, d.createBindGroup({ layout: mip.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.noise.createView({ baseMipLevel: l, mipLevelCount: 1 }) },
        { binding: 1, resource: this.noise.createView({ baseMipLevel: l - 1, mipLevelCount: 1 }) },
      ] }));
      p.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8));
      p.end();
    }
    this.gpu.queue.submit([enc.finish()]);
    await this.gpu.queue.onSubmittedWorkDone();
  }

  /** upload heightmaps and derive normals / rock / openness on the GPU */
  async uploadTerrain(hf: Heightfield) {
    const q = this.gpu.queue;
    const DS = WORLD.detailSize, FS = WORLD.farSize;
    q.writeTexture({ texture: this.hDetail }, hf.detail.data.buffer as ArrayBuffer, { bytesPerRow: DS * 4, rowsPerImage: DS }, [DS, DS]);
    q.writeTexture({ texture: this.hFar }, hf.far.data.buffer as ArrayBuffer, { bytesPerRow: FS * 4, rowsPerImage: FS }, [FS, FS]);
    for (const [src, dst, size, spacing] of [[this.hDetail, this.nDetail, DS, WORLD.detailSpacing], [this.hFar, this.nFar, FS, WORLD.farSpacing]] as const) {
      const u = new ArrayBuffer(96), uu = new Uint32Array(u), uf = new Float32Array(u);
      uu[0] = size; uf[2] = spacing;
      q.writeBuffer(this.attrU, 0, u);
      const enc = this.gpu.device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(this.attrPipe);
      p.setBindGroup(0, this.gpu.device.createBindGroup({ layout: this.attrPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.attrU } },
        { binding: 1, resource: src.createView() },
        { binding: 2, resource: dst.createView() },
      ] }));
      p.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8));
      p.end();
      q.submit([enc.finish()]);
      await q.onSubmittedWorkDone();
    }
  }

  uploadEco(a: Uint8Array, b: Uint8Array) {
    const E = WORLD.ecoSize;
    this.gpu.queue.writeTexture({ texture: this.ecoA }, a.buffer as ArrayBuffer, { bytesPerRow: E * 4, rowsPerImage: E }, [E, E]);
    this.gpu.queue.writeTexture({ texture: this.ecoB }, b.buffer as ArrayBuffer, { bytesPerRow: E * 4, rowsPerImage: E }, [E, E]);
  }

  /** (re)compute soft terrain shadows for the sun direction; encodes into the given encoder */
  updateHorizon(enc: GPUCommandEncoder, sun: [number, number, number]) {
    const d = this.gpu.device;
    const passes: [GPUTexture, number, number][] = [
      [this.horizon, WORLD.detailHalf, 7000],
      [this.horizonFar, WORLD.farHalf, 16000],
    ];
    // one uniform buffer per pass (written before encoding)
    for (let k = 0; k < passes.length; k++) {
      const [tex, region, maxDist] = passes[k];
      const u = new ArrayBuffer(96), uu = new Uint32Array(u), uf = new Float32Array(u);
      uf[4] = sun[0]; uf[5] = sun[1]; uf[6] = sun[2];
      uu[8] = tex.width; uf[10] = maxDist; uf[11] = region;
      uf[12] = WORLD.detailHalf; uf[13] = WORLD.detailSpacing; uf[14] = WORLD.detailSize; uf[15] = WORLD.farHalf;
      uf[16] = WORLD.farSpacing; uf[17] = WORLD.farSize;
      const ub = this.horizonU[k] ?? (this.horizonU[k] = this.gpu.buffer(96, BU.UNIFORM | BU.COPY_DST, 'horizonU'));
      this.gpu.queue.writeBuffer(ub, 0, u);
      const p = enc.beginComputePass();
      p.setPipeline(this.horizonPipe);
      p.setBindGroup(0, d.createBindGroup({ layout: this.horizonPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: ub } },
        { binding: 2, resource: tex.createView() },
        { binding: 3, resource: this.hDetail.createView() },
        { binding: 4, resource: this.hFar.createView() },
      ] }));
      p.dispatchWorkgroups(Math.ceil(tex.width / 8), Math.ceil(tex.width / 8));
      p.end();
    }
  }
  private horizonU: GPUBuffer[] = [];

  makeBindGroup(frame: GPUBuffer, shadow: GPUTexture, atmo: { transmit: GPUTexture; froxScat: GPUTexture; froxTrans: GPUTexture; out: GPUBuffer; skyView: GPUTexture }, label: string): GPUBindGroup {
    return this.gpu.device.createBindGroup({
      label,
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: frame } },
        { binding: 1, resource: this.sRepeat },
        { binding: 2, resource: this.sClamp },
        { binding: 3, resource: this.sShadow },
        { binding: 4, resource: this.hDetail.createView() },
        { binding: 5, resource: this.hFar.createView() },
        { binding: 6, resource: this.nDetail.createView() },
        { binding: 7, resource: this.nFar.createView() },
        { binding: 8, resource: this.ecoA.createView() },
        { binding: 9, resource: this.ecoB.createView() },
        { binding: 10, resource: shadow.createView({ dimension: '2d-array' }) },
        { binding: 11, resource: this.horizon.createView() },
        { binding: 12, resource: this.horizonFar.createView() },
        { binding: 13, resource: atmo.transmit.createView() },
        { binding: 14, resource: atmo.froxScat.createView() },
        { binding: 15, resource: atmo.froxTrans.createView() },
        { binding: 16, resource: { buffer: atmo.out } },
        { binding: 17, resource: this.noise.createView() },
      ],
    });
  }
}
