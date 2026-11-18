// Deterministic random numbers and integer hashes.
// The same hash (pcg-style) is implemented in WGSL (shaders/common.wgsl) so CPU and GPU
// placement decisions agree bit-for-bit where both are used.

/** 32-bit integer hash (PCG output permutation). Input/outputs are uint32. */
export function pcg(v: number): number {
  const state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

/** Hash of two integers + seed → uint32. Mirrors `hash2u` in WGSL. */
export function hash2u(x: number, y: number, seed: number): number {
  return pcg((pcg((x | 0) >>> 0) + (Math.imul(y | 0, 0x27d4eb2d) >>> 0) + seed) >>> 0);
}

/** Hash → float in [0,1). */
export function hash2f(x: number, y: number, seed: number): number {
  return (hash2u(x, y, seed) >>> 8) / 16777216; // same as u2f() in WGSL
}

export function hash1f(x: number, seed: number): number {
  return pcg(((x | 0) + Math.imul(seed, 0x9e3779b9)) >>> 0) / 4294967296;
}

/** Small fast seeded PRNG (mulberry32). */
export class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  range(a: number, b: number): number {
    return a + (b - a) * this.next();
  }
  int(a: number, bInclusive: number): number {
    return a + Math.floor(this.next() * (bInclusive - a + 1));
  }
  pick<T>(arr: readonly T[]): T {
    return arr[Math.floor(this.next() * arr.length)];
  }
  /** Approximately normal (sum of uniforms). */
  gauss(): number {
    return (this.next() + this.next() + this.next() + this.next() - 2) * 1.732;
  }
  /** Derive an independent stream. */
  fork(salt: number): Rng {
    return new Rng(pcg((this.s ^ Math.imul(salt, 0x85ebca6b)) >>> 0));
  }
}

/** Gradient-free value noise for CPU use (2D), seeded. Range ≈ [0,1]. */
export function vnoise2(x: number, y: number, seed: number): number {
  const ix = Math.floor(x), iy = Math.floor(y);
  let fx = x - ix, fy = y - iy;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  const a = hash2f(ix, iy, seed), b = hash2f(ix + 1, iy, seed);
  const c = hash2f(ix, iy + 1, seed), d = hash2f(ix + 1, iy + 1, seed);
  return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}

export function fbm2(x: number, y: number, seed: number, octaves = 4): number {
  let s = 0, a = 0.5, n = 0;
  for (let i = 0; i < octaves; i++) {
    s += a * vnoise2(x, y, seed + i * 1013);
    n += a;
    x = x * 2.03 + 17.13;
    y = y * 2.03 + 3.71;
    a *= 0.5;
  }
  return s / n;
}
