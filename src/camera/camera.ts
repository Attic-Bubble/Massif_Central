// First-person camera: free flight (default) and ground walking with terrain + structure collision.

import { WORLD } from '../core/config';
import { clamp, Vec3 } from '../core/math';
import { CameraState } from '../render/frame';
import { Heightfield } from '../world/heightfield';

export interface Collider {
  /** push a point (x,z at feet height y) out of solid geometry; returns adjusted x,z and an optional floor height */
  resolve(x: number, y: number, z: number, radius: number): { x: number; z: number; floor: number | null };
}

export interface Viewpoint { name: string; pos: Vec3; yaw: number; pitch: number; walk?: boolean }

export class CameraController implements CameraState {
  pos: Vec3 = [0, 1500, 0];
  fwd: Vec3 = [0, 0, -1];
  right: Vec3 = [1, 0, 0];
  up: Vec3 = [0, 1, 0];
  fovY = (55 * Math.PI) / 180;
  near = 0.1;
  yaw = 0;
  pitch = 0;
  walking = false;
  baseSpeed = 18; // m/s in flight
  private vel: Vec3 = [0, 0, 0];
  private keys = new Set<string>();
  private mdx = 0;
  private mdy = 0;
  private vy = 0;
  private onGround = false;
  captured = false;
  colliders: Collider[] = [];
  home: Viewpoint | null = null;
  onToggleMode: (walking: boolean) => void = () => {};

  constructor(private canvas: HTMLCanvasElement, private hf: Heightfield) {
    addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT' || (e.target as HTMLElement)?.tagName === 'SELECT') return;
      this.keys.add(e.code);
      if (e.code === 'KeyG' && !e.repeat) this.setWalking(!this.walking);
      if (e.code === 'KeyR' && !e.repeat && this.home) this.goTo(this.home);
      if (e.code === 'Space' && this.walking && this.onGround) { this.vy = 4.6; this.onGround = false; }
      if (['Space', 'ArrowUp', 'ArrowDown'].includes(e.code) && this.captured) e.preventDefault();
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());
    addEventListener('mousemove', (e) => {
      if (document.pointerLockElement === this.canvas) { this.mdx += e.movementX; this.mdy += e.movementY; }
    });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.baseSpeed = clamp(this.baseSpeed * Math.pow(1.15, -Math.sign(e.deltaY)), 1, 900);
    }, { passive: false });
    document.addEventListener('pointerlockchange', () => {
      this.captured = document.pointerLockElement === this.canvas;
      document.body.classList.toggle('captured', this.captured);
    });
    // drag-to-look fallback when the pointer is not captured
    let drag = false, lx = 0, ly = 0;
    canvas.addEventListener('mousedown', (e) => { if (!this.captured && e.button === 2) { drag = true; lx = e.clientX; ly = e.clientY; } });
    addEventListener('mouseup', () => { drag = false; });
    addEventListener('mousemove', (e) => { if (drag) { this.mdx += e.clientX - lx; this.mdy += e.clientY - ly; lx = e.clientX; ly = e.clientY; } });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    this.updateBasis();
  }

  capture() {
    const r = this.canvas.requestPointerLock() as unknown as Promise<void> | undefined;
    if (r && typeof r.catch === 'function') r.catch(() => {});
  }

  setWalking(w: boolean) {
    this.walking = w;
    this.vy = 0;
    if (w) {
      const g = this.groundAt(this.pos[0], this.pos[2], this.pos[1]);
      this.pos[1] = g + 1.7;
    }
    this.onToggleMode(w);
  }

  goTo(v: Viewpoint) {
    this.pos = [v.pos[0], v.pos[1], v.pos[2]];
    this.yaw = v.yaw;
    this.pitch = v.pitch;
    this.vel = [0, 0, 0];
    if (v.walk !== undefined && v.walk !== this.walking) this.setWalking(v.walk);
    else if (this.walking) this.pos[1] = this.groundAt(this.pos[0], this.pos[2], this.pos[1] + 2) + 1.7;
    this.updateBasis();
  }

  lookAt(target: Vec3) {
    const dx = target[0] - this.pos[0], dy = target[1] - this.pos[1], dz = target[2] - this.pos[2];
    this.yaw = Math.atan2(dx, -dz);
    this.pitch = Math.atan2(dy, Math.hypot(dx, dz));
    this.updateBasis();
  }

  private groundAt(x: number, z: number, y: number): number {
    let g = this.hf.height(x, z);
    for (const c of this.colliders) {
      const r = c.resolve(x, y - 1.7, z, 0.3);
      if (r.floor !== null && r.floor > g && r.floor < y - 1.0) g = r.floor;
    }
    return g;
  }

  private updateBasis() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    this.fwd = [sy * cp, sp, -cy * cp];
    this.right = [cy, 0, sy];
    this.up = [-sy * sp, cp, cy * sp];
  }

  update(dt: number) {
    // mouse look
    const sens = 0.0022 * (this.fovY / 0.96);
    this.yaw += this.mdx * sens;
    this.pitch = clamp(this.pitch - this.mdy * sens, -1.53, 1.53);
    this.mdx = this.mdy = 0;
    this.updateBasis();
    const k = this.keys;
    const f = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
    const s = (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0);
    const u = (k.has('KeyE') || (k.has('Space') && !this.walking) || k.has('PageUp') ? 1 : 0) - (k.has('KeyQ') || k.has('KeyC') || k.has('PageDown') ? 1 : 0);
    const sprint = k.has('ShiftLeft') || k.has('ShiftRight') ? 6 : 1;
    const slow = k.has('AltLeft') || k.has('AltRight') ? 0.2 : 1;
    if (!this.walking) {
      const sp = this.baseSpeed * sprint * slow;
      const tx = (this.fwd[0] * f + this.right[0] * s) * sp, ty = (this.fwd[1] * f + u) * sp, tz = (this.fwd[2] * f + this.right[2] * s) * sp;
      const a = 1 - Math.exp(-dt * 6);
      this.vel[0] += (tx - this.vel[0]) * a; this.vel[1] += (ty - this.vel[1]) * a; this.vel[2] += (tz - this.vel[2]) * a;
      this.pos[0] += this.vel[0] * dt; this.pos[1] += this.vel[1] * dt; this.pos[2] += this.vel[2] * dt;
      const g = this.hf.height(this.pos[0], this.pos[2]);
      if (this.pos[1] < g + 1.2) { this.pos[1] = g + 1.2; this.vel[1] = Math.max(0, this.vel[1]); }
      for (const c of this.colliders) {
        const r = c.resolve(this.pos[0], this.pos[1] - 1.0, this.pos[2], 0.4);
        this.pos[0] = r.x; this.pos[2] = r.z;
      }
      this.pos[1] = clamp(this.pos[1], -100, 9000);
    } else {
      // walking: horizontal movement, gravity, terrain following, slope limit
      const sp = 1.45 * (sprint > 1 ? 3.2 : 1) * slow;
      const hx = Math.sin(this.yaw), hz = -Math.cos(this.yaw);
      const tx = (hx * f + this.right[0] * s) * sp, tz = (hz * f + this.right[2] * s) * sp;
      const a = 1 - Math.exp(-dt * 10);
      this.vel[0] += (tx - this.vel[0]) * a; this.vel[2] += (tz - this.vel[2]) * a;
      let nx = this.pos[0] + this.vel[0] * dt, nz = this.pos[2] + this.vel[2] * dt;
      // very steep ground blocks walking uphill
      const g0 = this.hf.height(this.pos[0], this.pos[2]);
      const g1 = this.hf.height(nx, nz);
      const run = Math.hypot(nx - this.pos[0], nz - this.pos[2]);
      if (run > 1e-4 && (g1 - g0) / run > 1.4) { nx = this.pos[0]; nz = this.pos[2]; }
      for (const c of this.colliders) {
        const r = c.resolve(nx, this.pos[1] - 1.7, nz, 0.3);
        nx = r.x; nz = r.z;
      }
      this.pos[0] = nx; this.pos[2] = nz;
      this.vy -= 9.81 * dt;
      this.pos[1] += this.vy * dt;
      const g = this.groundAt(this.pos[0], this.pos[2], this.pos[1] + 0.5);
      const eye = g + 1.7;
      if (this.pos[1] <= eye) { this.pos[1] = this.onGround ? eye + (this.pos[1] - eye) * 0.0 : eye; this.vy = 0; this.onGround = true; }
      else if (this.pos[1] - eye > 0.05) this.onGround = false;
    }
    const lim = WORLD.cameraHalf;
    this.pos[0] = clamp(this.pos[0], -lim, lim);
    this.pos[2] = clamp(this.pos[2], -lim, lim);
  }

  get speed() { return Math.hypot(this.vel[0], this.vel[1], this.vel[2]); }
}
