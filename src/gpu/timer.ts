// GPU pass timing with timestamp queries (when the adapter supports them).

import { BU, Gpu } from './gpu';

const MAX = 16;

export class GpuTimer {
  private qs: GPUQuerySet | null = null;
  private resolve: GPUBuffer | null = null;
  private ring: { buf: GPUBuffer; busy: boolean; names: string[] }[] = [];
  private names: string[] = [];
  readonly ms = new Map<string, number>();
  total = 0;

  constructor(gpu: Gpu) {
    if (!gpu.hasTimestamps) return;
    this.qs = gpu.device.createQuerySet({ type: 'timestamp', count: MAX * 2 });
    this.resolve = gpu.buffer(MAX * 16, BU.QUERY_RESOLVE | BU.COPY_SRC, 'tsResolve');
    for (let i = 0; i < 4; i++) this.ring.push({ buf: gpu.buffer(MAX * 16, BU.MAP_READ | BU.COPY_DST, 'tsRead'), busy: false, names: [] });
  }

  get enabled() { return !!this.qs; }

  begin() { this.names.length = 0; }

  /** timestampWrites for a pass named `name` (or undefined when unsupported/full) */
  pass(name: string): GPURenderPassTimestampWrites | undefined {
    if (!this.qs || this.names.length >= MAX) return undefined;
    const i = this.names.length;
    this.names.push(name);
    return { querySet: this.qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 };
  }

  end(enc: GPUCommandEncoder): (() => void) | null {
    if (!this.qs || !this.names.length) return null;
    const slot = this.ring.find((r) => !r.busy);
    if (!slot) return null;
    const n = this.names.length;
    enc.resolveQuerySet(this.qs, 0, n * 2, this.resolve!, 0);
    enc.copyBufferToBuffer(this.resolve!, 0, slot.buf, 0, n * 16);
    slot.names = this.names.slice();
    slot.busy = true;
    return () => {
      slot.buf.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(slot.buf.getMappedRange(0, n * 16));
        let tot = 0;
        const acc = new Map<string, number>();
        for (let i = 0; i < n; i++) {
          const d = Number(t[i * 2 + 1] - t[i * 2]) / 1e6;
          if (d >= 0 && d < 1000) { acc.set(slot.names[i], (acc.get(slot.names[i]) ?? 0) + d); tot += d; }
        }
        slot.buf.unmap();
        slot.busy = false;
        for (const [k, v] of acc) this.ms.set(k, (this.ms.get(k) ?? v) * 0.9 + v * 0.1);
        this.total = this.total * 0.9 + tot * 0.1;
      }).catch(() => { slot.busy = false; });
    };
  }
}
