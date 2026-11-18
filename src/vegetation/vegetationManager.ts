// Vegetation manager: procedural meshes + foliage atlas + impostor bake (load time), instance buffers,
// GPU culling per view (camera + shadow cascades) and indirect drawing.

import { settings, WORLD } from '../core/config';
import { frustumPlanes, mat4, mul4, ortho, viewFromBasis, Vec3 } from '../core/math';
import { BU, Gpu, HDR_FORMAT, TU } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Globals } from '../render/globals';
import { Drawable, FrameContext } from '../render/renderer';
import { VSTRIDE } from './meshBuilder';
import { buildDeadwood, buildRock, buildTree, NSPECIES, SPECIES_NAMES, TreeModel, VARIANTS } from './treeGen';
import { MODEL, Placement } from './placement';

const NLOD = 3;
const NVIEWS = 5; // camera + 4 cascades
const DRAW_STRIDE = 256;

export class VegetationManager implements Drawable {
  name = 'vegetation';
  models: TreeModel[] = [];
  kinds: number[] = [];
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private modelBuf!: GPUBuffer;
  private instBuf!: GPUBuffer;
  private visBuf!: GPUBuffer;
  private counters!: GPUBuffer;
  private bucketBuf!: GPUBuffer;
  private rangeBuf!: GPUBuffer;
  private baseBuf!: GPUBuffer;
  private argsBuf!: GPUBuffer;
  private drawU!: GPUBuffer;
  private cullU!: GPUBuffer;
  private cullData = new Float32Array((NVIEWS * 256) / 4);
  private statsRead: GPUBuffer[] = [];
  private statsBusy = [false, false];
  private statsIdx = 0;
  leafAtlas!: GPUTexture;
  impA!: GPUTexture;
  impN!: GPUTexture;
  private cullPipe!: GPUComputePipeline;
  private finPipe!: GPUComputePipeline;
  private finBG!: GPUBindGroup;
  private layout1!: GPUBindGroupLayout;
  private bg1!: GPUBindGroup;
  private pipes: Record<string, GPURenderPipeline> = {};
  private shadowPipes: Record<string, GPURenderPipeline> = {};
  private nModels = 0;
  private nBuckets = 0;
  count = 0;
  /** visible instance counts per LOD (camera view), read back asynchronously */
  visibleLod = [0, 0, 0];
  visibleProps = 0;
  bySpecies: number[] = [];
  private planes = new Float32Array(24);

  constructor(private gpu: Gpu, private globals: Globals) {}

  /** build meshes (CPU) — needed before placement for crown radii */
  buildModels(seed: number) {
    for (let sp = 0; sp < NSPECIES; sp++) for (let v = 0; v < VARIANTS; v++) { this.models.push(buildTree(sp, v, seed)); this.kinds.push(0); }
    for (let v = 0; v < 4; v++) { this.models.push(buildRock(v, seed)); this.kinds.push(1); }
    for (let v = 0; v < 3; v++) { this.models.push(buildDeadwood(v, seed)); this.kinds.push(2); }
    this.nModels = this.models.length;
    if (this.nModels !== MODEL.count) throw new Error('model table mismatch');
  }
  get radii() { return this.models.map((m) => m.radius); }

  async init(place: Placement) {
    const d = this.gpu.device;
    this.count = place.count;
    this.bySpecies = place.bySpecies;
    // ---- geometry: all models, both LODs, then a quad for impostors
    let nv = 0, ni = 0;
    for (const m of this.models) for (const l of m.lod) { nv += l.nv; ni += l.ibA.length + l.ibB.length; }
    const vbData = new Uint8Array(nv * VSTRIDE + 4 * VSTRIDE);
    const ibData = new Uint32Array(ni + 6);
    const range = new Uint32Array(this.nModels * NLOD * 4);
    const base = new Uint32Array(this.nModels * NLOD);
    let vo = 0, io = 0;
    this.models.forEach((m, mi) => {
      m.lod.forEach((l, li) => {
        vbData.set(new Uint8Array(l.vb), vo * VSTRIDE);
        ibData.set(l.ibA, io);
        ibData.set(l.ibB, io + l.ibA.length);
        const k = mi * NLOD + li;
        range.set([io, l.ibA.length, io + l.ibA.length, l.ibB.length], k * 4);
        base[k] = vo;
        vo += l.nv;
        io += l.ibA.length + l.ibB.length;
      });
    });
    ibData.set([0, 1, 2, 2, 1, 3], io);
    for (let mi = 0; mi < this.nModels; mi++) {
      const k = mi * NLOD + 2;
      if (this.kinds[mi] === 0) range.set([io, 6, io, 0], k * 4);
      base[k] = 0;
    }
    this.vb = this.gpu.bufferFrom(vbData, BU.VERTEX, 'vegVB');
    this.ib = this.gpu.bufferFrom(ibData, BU.INDEX, 'vegIB');
    this.rangeBuf = this.gpu.bufferFrom(range, BU.STORAGE, 'vegRange');
    this.baseBuf = this.gpu.bufferFrom(base, BU.STORAGE, 'vegBase');
    const md = new Float32Array(this.nModels * 4);
    this.models.forEach((m, i) => md.set([m.radius, m.height, this.kinds[i], this.kinds[i] === 1 ? 420 : this.kinds[i] === 2 ? 200 : 1e9], i * 4));
    this.modelBuf = this.gpu.bufferFrom(md, BU.STORAGE, 'vegModels');
    this.instBuf = this.gpu.bufferFrom(new Uint8Array(place.data), BU.STORAGE, 'vegInst');

    // ---- buckets (view, model, lod) with capacities
    this.nBuckets = NVIEWS * this.nModels * NLOD;
    const buckets = new Uint32Array(this.nBuckets * 2);
    let off = 0;
    for (let v = 0; v < NVIEWS; v++) for (let m = 0; m < this.nModels; m++) for (let l = 0; l < NLOD; l++) {
      const n = place.perModel[m];
      const tree = this.kinds[m] === 0;
      let cap = 0;
      if (tree) cap = l === 0 ? (v === 0 ? Math.min(n, 6000) : 0) : l === 1 ? Math.min(n, v === 0 ? 40000 : 30000) : n;
      else cap = l === 2 ? 0 : v === 0 ? Math.min(n, l === 0 ? 30000 : 60000) : v <= 2 ? Math.min(n, 40000) : 0;
      const b = (v * this.nModels + m) * NLOD + l;
      // 64-entry alignment so bind offsets / reads stay tidy
      buckets[b * 2] = off;
      buckets[b * 2 + 1] = cap;
      off += Math.ceil(cap / 64) * 64;
    }
    console.log(`[veg] ${this.count} instances, visible-list capacity ${off} (${(off * 4 / 1048576).toFixed(1)} MB)`);
    this.bucketBuf = this.gpu.bufferFrom(buckets, BU.STORAGE, 'vegBuckets');
    this.visBuf = this.gpu.buffer(Math.max(64, off) * 4, BU.STORAGE, 'vegVisible');
    this.counters = this.gpu.buffer(this.nBuckets * 4, BU.STORAGE | BU.COPY_SRC | BU.COPY_DST, 'vegCounters');
    this.argsBuf = this.gpu.buffer(this.nBuckets * 10 * 4, BU.STORAGE | BU.INDIRECT | BU.COPY_SRC, 'vegArgs');
    this.statsRead = [0, 1].map(() => this.gpu.buffer(this.nModels * NLOD * 40, BU.MAP_READ | BU.COPY_DST, 'vegStatsRead'));
    // per-bucket draw uniforms (dynamic offsets)
    const du = new Uint32Array((this.nBuckets * DRAW_STRIDE) / 4);
    for (let v = 0; v < NVIEWS; v++) for (let m = 0; m < this.nModels; m++) for (let l = 0; l < NLOD; l++) {
      const b = (v * this.nModels + m) * NLOD + l;
      du.set([buckets[b * 2], m, l, v], (b * DRAW_STRIDE) / 4);
    }
    this.drawU = this.gpu.bufferFrom(du, BU.UNIFORM, 'vegDraw');
    this.cullU = this.gpu.buffer(NVIEWS * 256, BU.UNIFORM | BU.COPY_DST, 'vegCullU');

    // ---- textures
    await this.bakeLeafAtlas();
    const cullMod = this.gpu.shader(wgsl('veg_cull'), 'veg_cull');
    this.cullPipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: cullMod, entryPoint: 'cull_main' } });
    this.finPipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: cullMod, entryPoint: 'finalize_main' } });
    this.finBG = d.createBindGroup({ layout: this.finPipe.getBindGroupLayout(0), entries: [
      { binding: 2, resource: { buffer: this.modelBuf } },
      { binding: 3, resource: { buffer: this.counters } },
      { binding: 5, resource: { buffer: this.bucketBuf } },
      { binding: 8, resource: { buffer: this.rangeBuf } },
      { binding: 9, resource: { buffer: this.baseBuf } },
      { binding: 10, resource: { buffer: this.argsBuf } },
    ] });
    // render bind group (group 1)
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.layout1 = d.createBindGroupLayout({ label: 'veg1', entries: [
      { binding: 0, visibility: VF, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: VF, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
      { binding: 4, visibility: VF, texture: { viewDimension: '2d-array' } },
      { binding: 5, visibility: VF, texture: { viewDimension: '2d-array' } },
      { binding: 6, visibility: VF, texture: { viewDimension: '2d-array' } },
    ] });
    await this.bakeImpostors(settings.q.msaa > 1 && settings.qualityName !== 'medium' ? 96 : 64);
    this.bg1 = d.createBindGroup({ layout: this.layout1, entries: [
      { binding: 0, resource: { buffer: this.instBuf } },
      { binding: 1, resource: { buffer: this.modelBuf } },
      { binding: 2, resource: { buffer: this.visBuf } },
      { binding: 3, resource: { buffer: this.drawU, size: 16 } },
      { binding: 4, resource: this.leafAtlas.createView({ dimension: '2d-array' }) },
      { binding: 5, resource: this.impA.createView({ dimension: '2d-array' }) },
      { binding: 6, resource: this.impN.createView({ dimension: '2d-array' }) },
    ] });
  }

  // ------------------------------------------------------------------ load-time bakes
  private atlasPipes: { draw: GPUComputePipeline; mip: GPUComputePipeline; mipPlain: GPUComputePipeline } | null = null;
  private async atlasPipelines() {
    if (this.atlasPipes) return this.atlasPipes;
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('leaf_atlas'), 'leaf_atlas');
    const [draw, mip, mipPlain] = await Promise.all(['atlas_main', 'mip_main', 'mip_plain_main'].map((e) => d.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: e } })));
    this.atlasPipes = { draw, mip, mipPlain };
    return this.atlasPipes;
  }
  private mipChain(tex: GPUTexture, layers: number, pipe: GPUComputePipeline, levels: number) {
    const d = this.gpu.device;
    const ub = this.gpu.buffer(256 * layers * levels, BU.UNIFORM | BU.COPY_DST, 'mipU');
    const enc = d.createCommandEncoder();
    let slot = 0;
    for (let L = 0; L < layers; L++) for (let lv = 1; lv < levels; lv++) {
      this.gpu.queue.writeBuffer(ub, slot * 256, new Uint32Array([L, lv, 0, 0]));
      const p = enc.beginComputePass();
      p.setPipeline(pipe);
      p.setBindGroup(0, d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: tex.createView({ dimension: '2d-array', baseMipLevel: lv, mipLevelCount: 1 }) },
        { binding: 1, resource: tex.createView({ dimension: '2d-array', baseMipLevel: lv - 1, mipLevelCount: 1 }) },
        { binding: 2, resource: { buffer: ub, offset: slot * 256, size: 16 } },
      ] }));
      const sz = Math.max(1, tex.width >> lv);
      p.dispatchWorkgroups(Math.ceil(sz / 8), Math.ceil(sz / 8));
      p.end();
      slot++;
    }
    this.gpu.queue.submit([enc.finish()]);
  }

  private async bakeLeafAtlas() {
    const d = this.gpu.device;
    const LAYERS = 12, MIPS = 9;
    this.leafAtlas = d.createTexture({ size: [512, 512, LAYERS], format: 'rgba8unorm', mipLevelCount: MIPS, usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING | TU.COPY_SRC, label: 'leafAtlas' });
    const P = await this.atlasPipelines();
    const ub = this.gpu.buffer(256 * LAYERS, BU.UNIFORM | BU.COPY_DST, 'atlasU');
    for (let L = 0; L < LAYERS; L++) this.gpu.queue.writeBuffer(ub, L * 256, new Uint32Array([L, 0, 0, 0]));
    for (let L = 0; L < LAYERS; L++) {
      const enc = d.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(P.draw);
      p.setBindGroup(0, d.createBindGroup({ layout: P.draw.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.leafAtlas.createView({ dimension: '2d-array', baseMipLevel: 0, mipLevelCount: 1 }) },
        { binding: 2, resource: { buffer: ub, offset: L * 256, size: 16 } },
      ] }));
      p.dispatchWorkgroups(64, 64);
      p.end();
      this.gpu.queue.submit([enc.finish()]);
      await this.gpu.queue.onSubmittedWorkDone();
    }
    this.mipChain(this.leafAtlas, LAYERS, P.mip, MIPS);
    await this.gpu.queue.onSubmittedWorkDone();
  }

  private async bakeImpostors(F: number) {
    const d = this.gpu.device;
    const N = 8, S = F * N;
    const nTrees = NSPECIES * VARIANTS;
    const MIPS = Math.max(1, Math.log2(F) - 1);
    const usage = TU.TEXTURE_BINDING | TU.RENDER_ATTACHMENT | TU.STORAGE_BINDING | TU.COPY_SRC;
    this.impA = d.createTexture({ size: [S, S, nTrees], format: 'rgba8unorm', mipLevelCount: MIPS, usage, label: 'impA' });
    this.impN = d.createTexture({ size: [S, S, nTrees], format: 'rgba8unorm', mipLevelCount: MIPS, usage, label: 'impN' });
    const depth = d.createTexture({ size: [S, S], format: 'depth32float', usage: TU.RENDER_ATTACHMENT, label: 'impDepth' });
    const mod = this.gpu.shader(wgsl('vegetation'), 'vegetation-bake');
    const l2 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 96 } }] });
    const pipe = await d.createRenderPipelineAsync({
      label: 'impostorBake',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.globals.layout, this.layout1, l2] }),
      vertex: { module: mod, entryPoint: 'vs_bake', buffers: [this.vertexLayout()] },
      fragment: { module: mod, entryPoint: 'fs_bake', targets: [{ format: 'rgba8unorm' }, { format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    // a temporary group-1 bind group (only the leaf atlas is used while baking)
    const dummyArr = d.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: TU.TEXTURE_BINDING });
    const bg1 = d.createBindGroup({ layout: this.layout1, entries: [
      { binding: 0, resource: { buffer: this.instBuf } }, { binding: 1, resource: { buffer: this.modelBuf } },
      { binding: 2, resource: { buffer: this.visBuf } }, { binding: 3, resource: { buffer: this.drawU, size: 16 } },
      { binding: 4, resource: this.leafAtlas.createView({ dimension: '2d-array' }) },
      { binding: 5, resource: dummyArr.createView({ dimension: '2d-array' }) }, { binding: 6, resource: dummyArr.createView({ dimension: '2d-array' }) },
    ] });
    const bg0 = this.bakeGlobals ?? this.globals.makeBindGroup(this.dummyFrame(), this.globals.dummyShadow, this.dummyAtmo(), 'bake-globals');
    const ub = this.gpu.buffer(N * N * 256, BU.UNIFORM | BU.COPY_DST, 'bakeU');
    const bg2 = d.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: ub, size: 96 } }] });
    const vp = mat4(), view = mat4(), proj = mat4();
    const u = new Float32Array((N * N * 256) / 4);
    for (let t = 0; t < nTrees; t++) {
      const m = this.models[t];
      const H = m.height, R = m.radius;
      const size = Math.max(R, H * 0.5) * 1.08;
      const center: Vec3 = [0, H * 0.5, 0];
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const fd = hemiOctDecode((i + 0.5) / N, (j + 0.5) / N);
        let right: Vec3 = norm(cross([0, 1, 0], fd));
        if (Math.abs(fd[1]) > 0.999) right = [1, 0, 0];
        const up = cross(fd, right);
        const eye: Vec3 = [center[0] + fd[0] * size * 3, center[1] + fd[1] * size * 3, center[2] + fd[2] * size * 3];
        viewFromBasis(view, eye, right, up, [-fd[0], -fd[1], -fd[2]]);
        ortho(proj, -size, size, -size, size, size * 0.5, size * 5.5);
        mul4(vp, proj, view);
        const o = ((j * N + i) * 256) / 4;
        u.set(vp, o);
        u.set([fd[0], fd[1], fd[2], 0], o + 16);
        u.set([H, 0, 0, 0], o + 20);
      }
      this.gpu.queue.writeBuffer(ub, 0, u);
      const r = this.rangeCPU(t, 0);
      // 16 frames per submission keeps each GPU job short (no driver/browser watchdog on slow GPUs)
      for (let f0 = 0; f0 < N * N; f0 += 16) {
        const enc = d.createCommandEncoder();
        const load: GPULoadOp = f0 === 0 ? 'clear' : 'load';
        const pass = enc.beginRenderPass({
          colorAttachments: [
            { view: this.impA.createView({ dimension: '2d', baseArrayLayer: t, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }), loadOp: load, storeOp: 'store', clearValue: [0.5, 0.5, 0, 0] },
            { view: this.impN.createView({ dimension: '2d', baseArrayLayer: t, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }), loadOp: load, storeOp: 'store', clearValue: [0.5, 0.5, 0.5, 1] },
          ],
          depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: load, depthStoreOp: 'store' },
        });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg0);
        pass.setBindGroup(1, bg1, [0]);
        pass.setVertexBuffer(0, this.vb);
        pass.setIndexBuffer(this.ib, 'uint32');
        for (let f = f0; f < Math.min(N * N, f0 + 16); f++) {
          const i = f % N, j = Math.floor(f / N);
          pass.setViewport(i * F, j * F, F, F, 0, 1);
          pass.setScissorRect(i * F, j * F, F, F);
          pass.setBindGroup(2, bg2, [f * 256]);
          pass.drawIndexed(r.countA, 1, r.firstA, r.base);
          pass.drawIndexed(r.countB, 1, r.firstB, r.base);
        }
        pass.end();
        this.gpu.queue.submit([enc.finish()]);
        await this.gpu.queue.onSubmittedWorkDone();
      }
    }
    depth.destroy();
    const P = await this.atlasPipelines();
    this.mipChain(this.impA, nTrees, P.mip, MIPS);
    this.mipChain(this.impN, nTrees, P.mipPlain, MIPS);
    await this.gpu.queue.onSubmittedWorkDone();
  }
  bakeGlobals: GPUBindGroup | null = null;
  private dummyFrame() { return this.gpu.buffer(800, BU.UNIFORM, 'dummyFrame'); }
  private dummyAtmo() {
    const d = this.gpu.device;
    const t2 = d.createTexture({ size: [1, 1], format: 'rgba16float', usage: TU.TEXTURE_BINDING });
    const t3 = d.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: TU.TEXTURE_BINDING });
    return { transmit: t2, froxScat: t3, froxTrans: t3, out: this.gpu.buffer(128, BU.STORAGE, 'dummyAtmo'), skyView: t2 };
  }
  private cpuRanges: { firstA: number; countA: number; firstB: number; countB: number; base: number }[] = [];
  private rangeCPU(model: number, lod: number) {
    if (!this.cpuRanges.length) {
      let vo = 0, io = 0;
      for (const m of this.models) for (const l of m.lod) {
        this.cpuRanges.push({ firstA: io, countA: l.ibA.length, firstB: io + l.ibA.length, countB: l.ibB.length, base: vo });
        vo += l.nv; io += l.ibA.length + l.ibB.length;
      }
    }
    return this.cpuRanges[model * 2 + lod];
  }

  private vertexLayout(): GPUVertexBufferLayout {
    return { arrayStride: VSTRIDE, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'snorm8x4' },
      { shaderLocation: 2, offset: 16, format: 'unorm16x2' },
      { shaderLocation: 3, offset: 20, format: 'unorm8x4' },
    ] };
  }

  // ------------------------------------------------------------------ pipelines
  createPipelines(sampleCount: number) {
    if (!this.layout1) { this.pendingSC = sampleCount; return; }
    const d = this.gpu.device;
    const m = this.gpu.shader(wgsl('vegetation'), 'vegetation');
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.globals.layout, this.layout1] });
    const a2c = sampleCount > 1;
    const consts = { ALPHA_CUT: a2c ? 0.02 : 0.5 };
    const mk = (vs: string, fs: string, cull: GPUCullMode, buffers: boolean, alpha: boolean) => d.createRenderPipeline({
      label: fs, layout,
      vertex: { module: m, entryPoint: vs, buffers: buffers ? [this.vertexLayout()] : [], constants: {} },
      fragment: { module: m, entryPoint: fs, targets: [{ format: HDR_FORMAT }], constants: consts },
      primitive: { topology: 'triangle-list', cullMode: cull },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      multisample: { count: sampleCount, alphaToCoverageEnabled: alpha && a2c },
    });
    this.pipes = {
      bark: mk('vs_mesh', 'fs_bark', 'back', true, false),
      leaf: mk('vs_mesh', 'fs_leaf', 'none', true, true),
      imp: mk('vs_impostor', 'fs_impostor', 'none', false, true),
    };
    const mks = (vs: string, fs: string | null, buffers: boolean) => d.createRenderPipeline({
      label: 'shadow-' + vs, layout,
      vertex: { module: m, entryPoint: vs, buffers: buffers ? [this.vertexLayout()] : [] },
      fragment: fs ? { module: m, entryPoint: fs, targets: [] } : undefined,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2.0 },
    });
    this.shadowPipes = { bark: mks('vs_mesh', null, true), leaf: mks('vs_mesh', 'fs_leaf_shadow', true), imp: mks('vs_impostor', 'fs_impostor_shadow', false) };
  }
  private pendingSC = 0;
  finishPipelines() { if (this.pendingSC) { this.createPipelines(this.pendingSC); this.pendingSC = 0; } }

  // ------------------------------------------------------------------ per frame
  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    if (!this.cullPipe || settings.freezeCulling) return;
    const q = settings.q;
    const cam = ctx.cam;
    const dist = settings.renderDistance;
    const nViews = 1 + ctx.shadows.count;
    for (let v = 0; v < nViews; v++) {
      const o = (v * 256) / 4;
      const vpM = v === 0 ? ctx.frame.viewProj : ctx.shadows.mats[v - 1];
      frustumPlanes(this.planes, vpM);
      this.cullData.set(this.planes, o);
      this.cullData.set([cam.pos[0], cam.pos[1], cam.pos[2], v], o + 24);
      this.cullData.set([q.treeLod0 * dist, q.treeLod1 * dist, q.impostorDistance * dist, 0.15], o + 28);
      this.cullData.set([Math.min(1, settings.vegetationDensity), v > 0 ? 1 : 0, this.count, 0], o + 32);
      this.cullData.set([WORLD.detailHalf, WORLD.detailSpacing, WORLD.farHalf, WORLD.farSpacing], o + 36);
      this.cullData.set([WORLD.detailSize, WORLD.farSize, 384, 0], o + 40);
    }
    this.gpu.queue.writeBuffer(this.cullU, 0, this.cullData, 0, (nViews * 256) / 4);
    const p = enc.beginComputePass({ label: 'vegCull', timestampWrites: ctx.timer.pass('cull') as GPUComputePassTimestampWrites | undefined });
    p.setPipeline(this.cullPipe);
    for (let v = 0; v < nViews; v++) {
      // the uniform binding has a fixed offset per view: rebind with a view-specific group
      p.setBindGroup(0, this.cullBGFor(v));
      p.dispatchWorkgroups(Math.ceil(this.count / 64));
    }
    p.setPipeline(this.finPipe);
    p.setBindGroup(0, this.finBG);
    p.dispatchWorkgroups(Math.ceil(this.nBuckets / 64));
    p.end();
    // stats: copy camera-view args (instance counts) for readback
    if (!this.statsBusy[this.statsIdx]) {
      enc.copyBufferToBuffer(this.argsBuf, 0, this.statsRead[this.statsIdx], 0, this.nModels * NLOD * 40);
      this.statsPending = this.statsIdx;
    }
  }
  private statsPending = -1;
  private cullBGs: GPUBindGroup[] = [];
  private cullBGFor(v: number) {
    if (!this.cullBGs[v]) {
      this.cullBGs[v] = this.gpu.device.createBindGroup({ layout: this.cullPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.cullU, offset: v * 256, size: 256 } },
        { binding: 1, resource: { buffer: this.instBuf } },
        { binding: 2, resource: { buffer: this.modelBuf } },
        { binding: 3, resource: { buffer: this.counters } },
        { binding: 4, resource: { buffer: this.visBuf } },
        { binding: 5, resource: { buffer: this.bucketBuf } },
        { binding: 6, resource: this.globals.hDetail.createView() },
        { binding: 7, resource: this.globals.hFar.createView() },
      ] });
    }
    return this.cullBGs[v];
  }

  afterSubmit() {
    const i = this.statsPending;
    if (i < 0) return;
    this.statsPending = -1;
    this.statsBusy[i] = true;
    this.statsIdx = 1 - i;
    const b = this.statsRead[i];
    b.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Uint32Array(b.getMappedRange());
      const lod = [0, 0, 0];
      let props = 0;
      for (let m = 0; m < this.nModels; m++) for (let l = 0; l < NLOD; l++) {
        const c = a[(m * NLOD + l) * 10 + 1];
        if (this.kinds[m] === 0) lod[l] += c; else props += c;
      }
      this.visibleLod = lod;
      this.visibleProps = props;
      b.unmap();
      this.statsBusy[i] = false;
    }).catch(() => { this.statsBusy[i] = false; });
  }

  private bucket(view: number, model: number, lod: number) { return (view * this.nModels + model) * NLOD + lod; }

  private drawView(pass: GPURenderPassEncoder, bg0: GPUBindGroup, view: number, pipes: Record<string, GPURenderPipeline>): number {
    let calls = 0;
    pass.setBindGroup(0, bg0);
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, 'uint32');
    const shadow = view > 0;
    const lods = shadow ? [1] : [0, 1];
    // bark, wood, rocks
    pass.setPipeline(pipes.bark);
    for (let m = 0; m < this.nModels; m++) {
      if (shadow && this.kinds[m] !== 0 && view > 2) continue;
      for (const l of lods) {
        const b = this.bucket(view, m, l);
        pass.setBindGroup(1, this.bg1, [b * DRAW_STRIDE]);
        pass.drawIndexedIndirect(this.argsBuf, b * 40);
        calls++;
      }
    }
    // foliage
    pass.setPipeline(pipes.leaf);
    for (let m = 0; m < this.nModels; m++) {
      if (this.kinds[m] !== 0) continue;
      for (const l of lods) {
        const b = this.bucket(view, m, l);
        pass.setBindGroup(1, this.bg1, [b * DRAW_STRIDE]);
        pass.drawIndexedIndirect(this.argsBuf, b * 40 + 20);
        calls++;
      }
    }
    // impostors
    pass.setPipeline(pipes.imp);
    for (let m = 0; m < this.nModels; m++) {
      if (this.kinds[m] !== 0) continue;
      const b = this.bucket(view, m, 2);
      pass.setBindGroup(1, this.bg1, [b * DRAW_STRIDE]);
      pass.drawIndexedIndirect(this.argsBuf, b * 40);
      calls++;
    }
    return calls;
  }

  draw(pass: GPURenderPassEncoder, ctx: FrameContext): number {
    if (!this.pipes.bark) return 0;
    return this.drawView(pass, ctx.globalsBG, 0, this.pipes);
  }

  drawShadow(pass: GPURenderPassEncoder, cascade: number, bg: GPUBindGroup): number {
    if (!this.shadowPipes.bark) return 0;
    return this.drawView(pass, bg, 1 + cascade, this.shadowPipes);
  }

  stats(): [string, string][] {
    const [a, b, c] = this.visibleLod;
    return [
      ['Trees (total)', `${this.count.toLocaleString()} instances`],
      ['Trees visible', `${a} full · ${b} simple · ${c} impostor`],
      ['Rocks / deadwood', `${this.visibleProps}`],
      ['Species mix', this.bySpecies.map((n, i) => `${SPECIES_NAMES[i]} ${(n / 1000).toFixed(0)}k`).join(', ')],
    ];
  }
}

function hemiOctDecode(u: number, v: number): Vec3 {
  const ex = u * 2 - 1, ey = v * 2 - 1;
  const px = (ex + ey) * 0.5, pz = (ex - ey) * 0.5;
  return norm([px, 1 - Math.abs(px) - Math.abs(pz), pz]);
}
function cross(a: Vec3, b: Vec3): Vec3 { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a: Vec3): Vec3 { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
