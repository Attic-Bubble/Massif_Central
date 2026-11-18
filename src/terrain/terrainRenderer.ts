// CDLOD terrain (Strugar 2010): a quadtree over the whole 32 km world, one 64x64 grid mesh drawn
// instanced per selected node; nodes partially inside a finer range draw only the quadrants needed.
// Selection runs on the CPU each frame with frustum culling against conservative node bounds.

import { settings, WORLD } from '../core/config';
import { aabbInFrustum } from '../core/math';
import { BU, Gpu, HDR_FORMAT } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Heightfield } from '../world/heightfield';
import { Globals } from '../render/globals';

const G = 64;
const LEAF = 128; // finest node size (m) -> 2 m vertex spacing
const ROOT = WORLD.farHalf * 2; // 32768
const LEVELS = Math.round(Math.log2(ROOT / LEAF)); // 8 -> lod 0..8
const MAX_NODES = 4096;

export class TerrainRenderer {
  private vb: GPUBuffer;
  private ib: GPUBuffer;
  private inst: GPUBuffer;
  private instData = new Float32Array(MAX_NODES * 4 * 5);
  private counts = new Int32Array(5); // full + 4 quadrants
  private pipe: GPURenderPipeline | null = null;
  private quadIndexCount = (G / 2) * (G / 2) * 6;
  visibleNodes = 0;
  triangles = 0;
  private ranges = new Float64Array(LEVELS + 1);

  constructor(private gpu: Gpu, private globals: Globals, private hf: Heightfield) {
    // grid vertices (u16 x2)
    const verts = new Uint16Array((G + 1) * (G + 1) * 2);
    for (let j = 0, k = 0; j <= G; j++) for (let i = 0; i <= G; i++) { verts[k++] = i; verts[k++] = j; }
    this.vb = gpu.bufferFrom(verts, BU.VERTEX, 'terrainGrid');
    // indices ordered by quadrant (TL, TR, BL, BR) so each quadrant is a contiguous range
    const idx = new Uint32Array(G * G * 6);
    let n = 0;
    const H = G / 2;
    for (let q = 0; q < 4; q++) {
      const qi = (q & 1) * H, qj = (q >> 1) * H;
      for (let j = qj; j < qj + H; j++) for (let i = qi; i < qi + H; i++) {
        const a = j * (G + 1) + i, b = a + 1, c = a + G + 1, d = c + 1;
        // alternate diagonals for a more isotropic mesh
        if ((i + j) & 1) { idx.set([a, c, b, b, c, d], n); } else { idx.set([a, c, d, a, d, b], n); }
        n += 6;
      }
    }
    this.ib = gpu.bufferFrom(idx, BU.INDEX, 'terrainIdx');
    this.inst = gpu.buffer(this.instData.byteLength, BU.VERTEX | BU.COPY_DST, 'terrainNodes');
  }

  createPipeline(sampleCount: number) {
    const m = this.gpu.shader(wgsl('terrain'), 'terrain');
    this.pipe = this.gpu.device.createRenderPipeline({
      label: 'terrain',
      layout: this.globals.pipelineLayoutBase,
      vertex: {
        module: m, entryPoint: 'vs',
        buffers: [
          { arrayStride: 4, attributes: [{ shaderLocation: 0, offset: 0, format: 'uint16x2' }] },
          { arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      multisample: { count: sampleCount },
    });
  }

  /** CDLOD selection; writes the instance buffer */
  select(cam: [number, number, number], planes: Float32Array) {
    const r0 = settings.q.terrainLodRange * settings.renderDistance;
    for (let l = 0; l <= LEVELS; l++) this.ranges[l] = r0 * Math.pow(2, l);
    this.counts.fill(0);
    this.cam = cam;
    this.planes = planes as Float32Array<ArrayBuffer>;
    this.visit(-ROOT / 2, -ROOT / 2, ROOT, LEVELS);
    // pack: full nodes first then each quadrant list
    let total = 0;
    for (let k = 0; k < 5; k++) total += this.counts[k];
    this.visibleNodes = total;
    this.triangles = this.counts[0] * G * G * 2 + (total - this.counts[0]) * (G / 2) * (G / 2) * 2;
    // compact lists into instData sequentially
    let o = 0;
    for (let k = 0; k < 5; k++) {
      const src = this.lists[k];
      this.instData.set(src.subarray(0, this.counts[k] * 4), o * 4);
      this.offsets[k] = o;
      o += this.counts[k];
    }
    this.gpu.queue.writeBuffer(this.inst, 0, this.instData.buffer, 0, o * 16);
  }
  private lists = [0, 1, 2, 3, 4].map(() => new Float32Array(MAX_NODES * 4));
  private offsets = new Int32Array(5);
  private cam: [number, number, number] = [0, 0, 0];
  private planes: Float32Array<ArrayBuffer> = new Float32Array(24);

  private push(list: number, x: number, z: number, size: number, lod: number) {
    const c = this.counts[list];
    if (c >= MAX_NODES) return;
    const a = this.lists[list];
    a[c * 4] = x; a[c * 4 + 1] = z; a[c * 4 + 2] = size; a[c * 4 + 3] = lod;
    this.counts[list] = c + 1;
  }

  private nodeBounds(x: number, z: number, size: number): [number, number] {
    return this.hf.rangeOver(x, z, x + size, z + size);
  }

  /** distance from camera to the node AABB */
  private boxDist(x: number, z: number, size: number, y0: number, y1: number) {
    const c = this.cam;
    const dx = Math.max(x - c[0], 0, c[0] - (x + size));
    const dz = Math.max(z - c[2], 0, c[2] - (z + size));
    const dy = Math.max(y0 - c[1], 0, c[1] - y1);
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  /** returns false if the node is out of its LOD range (parent must cover it) */
  private visit(x: number, z: number, size: number, lod: number): boolean {
    const [y0, y1] = this.nodeBounds(x, z, size);
    const d = this.boxDist(x, z, size, y0, y1);
    if (d > this.ranges[lod]) return false;
    if (!aabbInFrustum(this.planes, x, y0, z, x + size, y1, z + size, 5)) return true; // culled but handled
    if (lod === 0) { this.push(0, x, z, size, 0); return true; }
    // does the finer range reach into this node?
    if (d > this.ranges[lod - 1]) { this.push(0, x, z, size, lod); return true; }
    const h = size / 2;
    for (let q = 0; q < 4; q++) {
      const cx = x + (q & 1) * h, cz = z + (q >> 1) * h;
      if (!this.visit(cx, cz, h, lod - 1)) {
        // child out of its range: draw that quadrant at this node's resolution
        this.push(1 + q, x, z, size, lod);
      }
    }
    return true;
  }

  draw(pass: GPURenderPassEncoder, bg: GPUBindGroup): number {
    if (!this.pipe) return 0;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, this.vb);
    pass.setVertexBuffer(1, this.inst);
    pass.setIndexBuffer(this.ib, 'uint32');
    let calls = 0;
    if (this.counts[0]) { pass.drawIndexed(G * G * 6, this.counts[0], 0, 0, this.offsets[0]); calls++; }
    for (let q = 0; q < 4; q++) {
      if (!this.counts[1 + q] || (settings as { noQuads?: boolean }).noQuads) continue;
      pass.drawIndexed(this.quadIndexCount, this.counts[1 + q], q * this.quadIndexCount, 0, this.offsets[1 + q]);
      calls++;
    }
    return calls;
  }
}
