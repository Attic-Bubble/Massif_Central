// Per-frame uniform block (mirrors shaders/frame_struct.wgsl) and solar geometry.

import { settings, WORLD } from '../core/config';
import { DEG, Mat4, invert4, mat4, mul4, perspectiveReverseZInf, viewFromBasis, Vec3 } from '../core/math';
import { BU, Gpu, UniformWriter } from '../gpu/gpu';

export const FRAME_BYTES = 800;

/** Monts du Cantal, ~45.1°N. Early autumn (1 October): solar declination ≈ -3°. */
const LAT = 45.12 * DEG;
const DECL = -3.0 * DEG;

export function sunDirection(hours: number): Vec3 {
  const H = (hours - 12) * 15 * DEG;
  const sinE = Math.sin(LAT) * Math.sin(DECL) + Math.cos(LAT) * Math.cos(DECL) * Math.cos(H);
  const elev = Math.asin(sinE);
  const az = Math.atan2(Math.sin(H), Math.cos(H) * Math.sin(LAT) - Math.tan(DECL) * Math.cos(LAT)) + Math.PI; // from north, clockwise
  const ce = Math.cos(elev);
  return [Math.sin(az) * ce, Math.sin(elev), -Math.cos(az) * ce];
}

export interface CameraState {
  pos: Vec3;
  fwd: Vec3;
  right: Vec3;
  up: Vec3;
  fovY: number;
  near: number;
}

export class FrameUniforms {
  readonly buffer: GPUBuffer;
  readonly w = new UniformWriter(FRAME_BYTES);
  readonly view = mat4();
  readonly proj = mat4();
  readonly viewProj = mat4();
  readonly invViewProj = mat4();
  readonly prevViewProj = mat4();
  sun: Vec3 = [0, 1, 0];
  width = 1;
  height = 1;
  time = 0;

  constructor(private gpu: Gpu) {
    this.buffer = gpu.buffer(FRAME_BYTES, BU.UNIFORM | BU.COPY_DST, 'frame');
  }

  setCamera(c: CameraState, width: number, height: number) {
    this.width = width;
    this.height = height;
    this.prevViewProj.set(this.viewProj);
    viewFromBasis(this.view, c.pos, c.right, c.up, c.fwd);
    perspectiveReverseZInf(this.proj, c.fovY, width / height, c.near);
    mul4(this.viewProj, this.proj, this.view);
    invert4(this.invViewProj, this.viewProj);
    const w = this.w;
    w.mat4(0, this.viewProj);
    w.mat4(64, this.invViewProj);
    w.mat4(128, this.view);
    const tanY = Math.tan(c.fovY / 2), tanX = tanY * (width / height);
    w.vec4(448, c.pos[0], c.pos[1], c.pos[2], this.time);
    w.vec4(464, c.fwd[0], c.fwd[1], c.fwd[2], c.near);
    w.vec4(480, c.right[0], c.right[1], c.right[2], tanX);
    w.vec4(496, c.up[0], c.up[1], c.up[2], tanY);
    w.vec4(544, width, height, 1 / width, 1 / height);
    w.mat4(736, this.prevViewProj);
  }

  setShadow(mats: Mat4[], splits: number[], count: number, size: number) {
    for (let i = 0; i < 4; i++) this.w.mat4(192 + i * 64, mats[Math.min(i, mats.length - 1)]);
    const s = [0, 1, 2, 3].map((i) => splits[Math.min(i, Math.max(0, count - 1))] ?? 0);
    this.w.vec4(608, s[0], s[1], s[2], s[3]);
    this.w.vec4(624, count, size, 1 / size, 1);
  }

  update(exposure: number, froxel: { near: number; far: number; slices: number }, site: [number, number, number, number]) {
    const w = this.w;
    this.sun = sunDirection(settings.timeOfDay);
    const s = this.sun;
    w.vec4(512, s[0], s[1], s[2], Math.cos(0.2667 * DEG * 1.6));
    // solar illuminance above the atmosphere (arbitrary photometric scale; exposure compensates)
    w.vec4(528, 1.0 * 9, 0.982 * 9, 0.952 * 9, exposure);
    // valley fog: dense at dawn, burning off through the late morning
    const t = settings.timeOfDay;
    const morning = t < 7 ? 1 : t > 12.5 ? 0.12 : 1 - 0.88 * smooth((t - 7) / 5.5);
    const fogTop = 1065 + 70 * (1 - morning) - 25 * (1 - Math.min(1, settings.fogDensity));
    w.vec4(560, 0.012 * morning * settings.fogDensity, fogTop, settings.haze * (0.7 + 0.6 * morning), this.time);
    const wa = 0.6;
    w.vec4(576, Math.cos(wa), Math.sin(wa), settings.wind, this.time);
    const q = settings.q;
    w.vec4(592, settings.vegetationDensity, settings.renderDistance, q.groundCoverDistance * settings.renderDistance, this.canopyDist >= 0 ? this.canopyDist : q.impostorDistance * settings.renderDistance);
    w.vec4(640, froxel.near, froxel.far, Math.log(froxel.far / froxel.near), froxel.slices);
    w.vec4(656, site[0], site[1], site[2], site[3]);
    w.vec4(672, settings.showTerrainLod ? 1 : settings.debugView, settings.timeOfDay, (settings as { noMorph?: boolean }).noMorph ? 1 : 0, 0);
    w.vec4(688, WORLD.detailHalf, WORLD.detailSpacing, WORLD.farHalf, WORLD.farSpacing);
    w.vec4(704, WORLD.detailSize, WORLD.farSize, WORLD.ecoSize, (WORLD.detailHalf * 2) / WORLD.ecoSize);
    w.vec4(720, q.treeLod0 * settings.renderDistance, q.treeLod1 * settings.renderDistance, q.terrainLodRange * settings.renderDistance, q.msaa);
  }

  /** distance beyond which forests are drawn as canopy colour on the terrain (default: impostor range) */
  canopyDist = -1;

  upload() {
    this.gpu.queue.writeBuffer(this.buffer, 0, this.w.data);
  }
}

function smooth(x: number) {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
}
