// Frame orchestration: uniforms -> horizon shadows (on sun change) -> sky LUT -> culling ->
// cascaded shadows -> froxel volume -> main MSAA pass -> post -> canvas.

import { settings } from '../core/config';
import { frustumPlanes, Vec3 } from '../core/math';
import { DEPTH_FORMAT, Gpu, HDR_FORMAT, TU } from '../gpu/gpu';
import { GpuTimer } from '../gpu/timer';
import { TerrainRenderer } from '../terrain/terrainRenderer';
import { Atmosphere } from './atmosphere';
import { CameraState, FrameUniforms } from './frame';
import { Globals } from './globals';
import { Post } from './post';
import { ShadowCaster, Shadows } from './shadows';

export interface FrameContext {
  cam: CameraState;
  planes: Float32Array;
  frame: FrameUniforms;
  globalsBG: GPUBindGroup;
  shadowBG: GPUBindGroup;
  shadows: Shadows;
  timer: GpuTimer;
}

export interface Drawable extends Partial<ShadowCaster> {
  name: string;
  createPipelines(sampleCount: number): void;
  /** compute work (culling) before the shadow and main passes */
  prepare?(enc: GPUCommandEncoder, ctx: FrameContext): void;
  draw(pass: GPURenderPassEncoder, ctx: FrameContext): number;
  /** optional second phase drawn after opaque geometry (e.g. alpha-blended) */
  drawLate?(pass: GPURenderPassEncoder, ctx: FrameContext): number;
  afterSubmit?(): void;
}

export class Renderer {
  readonly frame: FrameUniforms;
  readonly shadows: Shadows;
  readonly atmosphere: Atmosphere;
  readonly post: Post;
  readonly timer: GpuTimer;
  readonly drawables: Drawable[] = [];
  private msaaColor: GPUTexture | null = null;
  private depth: GPUTexture | null = null;
  hdr: GPUTexture | null = null;
  private sampleCount = 0;
  private globalsBG!: GPUBindGroup;
  private shadowBG!: GPUBindGroup;
  private bgKey = '';
  private planes = new Float32Array(24);
  private lastSun: Vec3 = [0, -2, 0];
  width = 0;
  height = 0;
  drawCalls = 0;
  site: [number, number, number, number] = [0, 0, 0, 0];
  exposureSmoothed = 0;
  frameIndex = 0;

  constructor(private gpu: Gpu, readonly globals: Globals, readonly terrain: TerrainRenderer, private canvas: HTMLCanvasElement) {
    this.frame = new FrameUniforms(gpu);
    this.shadows = new Shadows(gpu);
    this.atmosphere = new Atmosphere(gpu, globals);
    this.post = new Post(gpu);
    this.timer = new GpuTimer(gpu);
  }

  async init() {
    await this.atmosphere.init();
    await this.post.init();
    this.ensurePipelines();
  }

  private ensurePipelines() {
    const sc = settings.q.msaa;
    if (sc === this.sampleCount) return;
    this.sampleCount = sc;
    this.terrain.createPipeline(sc);
    this.atmosphere.createSkyPipeline(sc);
    for (const d of this.drawables) d.createPipelines(sc);
    this.width = 0; // force target rebuild
  }

  addDrawable(d: Drawable) {
    this.drawables.push(d);
    if (this.sampleCount) d.createPipelines(this.sampleCount);
    if (d.drawShadow) this.shadows.casters.push(d as ShadowCaster);
  }

  private resizeTargets() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const scale = settings.q.renderScale;
    const w = Math.max(64, Math.round(this.canvas.clientWidth * dpr * scale));
    const h = Math.max(64, Math.round(this.canvas.clientHeight * dpr * scale));
    if (w === this.width && h === this.height && this.hdr) return;
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.gpu.context.configure({ device: this.gpu.device, format: this.gpu.canvasFormat, alphaMode: 'opaque' });
    this.msaaColor?.destroy(); this.depth?.destroy(); this.hdr?.destroy();
    const sc = this.sampleCount;
    this.hdr = this.gpu.device.createTexture({ size: [w, h], format: HDR_FORMAT, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING, label: 'hdr' });
    this.msaaColor = sc > 1 ? this.gpu.device.createTexture({ size: [w, h], format: HDR_FORMAT, sampleCount: sc, usage: TU.RENDER_ATTACHMENT, label: 'msaa' }) : null;
    this.depth = this.gpu.device.createTexture({ size: [w, h], format: DEPTH_FORMAT, sampleCount: sc, usage: TU.RENDER_ATTACHMENT, label: 'depth' });
    this.post.resize(this.hdr);
  }

  private ensureBindGroups() {
    const a = this.atmosphere;
    const key = `${this.shadows.version}|${a.froxScat.label}|${a.slices}|${a.froxScat.width}`;
    if (key === this.bgKey) return;
    this.bgKey = key;
    const atmo = { transmit: a.transmit, froxScat: a.froxScat, froxTrans: a.froxTrans, out: a.out, skyView: a.skyView };
    this.globalsBG = this.globals.makeBindGroup(this.frame.buffer, this.shadows.tex, atmo, 'globals-main');
    this.shadowBG = this.globals.makeBindGroup(this.frame.buffer, this.globals.dummyShadow, atmo, 'globals-shadow');
  }

  render(cam: CameraState, dt: number) {
    if (this.gpu.lost) return;
    const q = settings.q;
    this.ensurePipelines();
    this.shadows.resize(q.shadowSize, q.cascades);
    this.atmosphere.resizeFroxels(q.froxels);
    this.resizeTargets();
    this.ensureBindGroups();
    this.frame.time += dt;
    this.frameIndex++;

    // exposure from the sun + sky illuminance at the camera (simple photographic metering)
    const a = this.atmosphere;
    // meter for an 18% grey card lying on the ground: L = 0.18/π · E  ->  exposure maps it to 0.18
    const sunY = Math.max(0, this.frame.sun[1]);
    const E = a.sunLuma * Math.max(sunY, 0.06) * 0.85 + a.skyLuma;
    const target = (Math.PI / Math.max(E, 0.02)) * 0.9 * Math.pow(2, settings.exposureBias);
    this.exposureSmoothed = this.exposureSmoothed ? this.exposureSmoothed + (target - this.exposureSmoothed) * Math.min(1, dt * 2.5) : target;
    this.post.exposure = this.exposureSmoothed;

    this.frame.update(1, { near: a.froxNear, far: a.froxFar, slices: a.slices }, this.site);
    this.frame.setCamera(cam, this.width, this.height);
    this.shadows.update(cam, this.frame.sun);
    this.frame.setShadow(this.shadows.mats, this.shadows.splits, this.shadows.count, this.shadows.size);
    this.frame.upload();
    frustumPlanes(this.planes, this.frame.viewProj);
    if (!settings.freezeCulling) this.terrain.select(cam.pos, this.planes);

    const ctx: FrameContext = { cam, planes: this.planes, frame: this.frame, globalsBG: this.globalsBG, shadowBG: this.shadowBG, shadows: this.shadows, timer: this.timer };
    const enc = this.gpu.device.createCommandEncoder();
    this.timer.begin();
    // terrain shadows when the sun moved
    const s = this.frame.sun;
    if (Math.abs(s[0] - this.lastSun[0]) + Math.abs(s[1] - this.lastSun[1]) + Math.abs(s[2] - this.lastSun[2]) > 0.003) {
      this.globals.updateHorizon(enc, s);
      this.lastSun = [s[0], s[1], s[2]];
    }
    this.atmosphere.updateSky(enc, this.frame.buffer);
    for (const d of this.drawables) d.prepare?.(enc, ctx);
    let calls = this.shadows.render(enc, () => this.shadowBG);
    this.atmosphere.updateFroxels(enc, this.frame.buffer, this.shadows.tex);

    const sc = this.sampleCount;
    const pass = enc.beginRenderPass({
      label: 'main',
      colorAttachments: [{
        view: sc > 1 ? this.msaaColor!.createView() : this.hdr!.createView(),
        resolveTarget: sc > 1 ? this.hdr!.createView() : undefined,
        loadOp: 'clear', storeOp: sc > 1 ? 'discard' : 'store', clearValue: [0, 0, 0, 1],
      }],
      depthStencilAttachment: { view: this.depth!.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: this.timer.pass('main'),
    });
    calls += this.terrain.draw(pass, this.globalsBG);
    for (const d of this.drawables) calls += d.draw(pass, ctx);
    this.atmosphere.drawSky(pass, this.globalsBG);
    calls++;
    for (const d of this.drawables) calls += d.drawLate?.(pass, ctx) ?? 0;
    pass.end();

    this.post.render(enc, this.gpu.context.getCurrentTexture().createView(), this.frame.time);
    calls += 12;
    const after = this.timer.end(enc);
    this.gpu.queue.submit([enc.finish()]);
    after?.();
    this.atmosphere.afterSubmit();
    for (const d of this.drawables) d.afterSubmit?.();
    this.drawCalls = calls;
  }
}
