// GPU generation of the heightmaps (macro shape -> erosion detail), read back to the CPU.

import { WORLD } from '../core/config';
import { BU, Gpu } from '../gpu/gpu';
import { wgsl } from '../shaders';
import { Grid } from './heightfield';
import { ValleyNet } from './valleys';

export interface GeneratedHeights {
  detail: Grid;
  far: Grid;
}

export async function generateHeights(gpu: Gpu, net: ValleyNet, seed: number, onProgress: (f: number) => void): Promise<GeneratedHeights> {
  const dev = gpu.device;
  const mod = gpu.shader(wgsl('terrain_gen'), 'terrain_gen');
  const pMacro = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'macro_main' } });
  const pDetail = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'detail_main' } });
  const pBlur = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'blur_main' } });

  // valley bounding boxes (expanded by floor + wall width)
  const nV = net.valleys.length / 4;
  const box = new Float32Array(nV * 4);
  for (let v = 0; v < nV; v++) {
    const first = net.valleys[v * 4], count = net.valleys[v * 4 + 1];
    let x0 = 1e9, z0 = 1e9, x1 = -1e9, z1 = -1e9;
    for (let k = 0; k < count; k++) {
      const o = (first + k) * 12;
      const pad = Math.max(net.segments[o + 6] + net.segments[o + 8], net.segments[o + 7] + net.segments[o + 9]) * 1.25 + 300;
      x0 = Math.min(x0, net.segments[o] - pad, net.segments[o + 2] - pad);
      z0 = Math.min(z0, net.segments[o + 1] - pad, net.segments[o + 3] - pad);
      x1 = Math.max(x1, net.segments[o] + pad, net.segments[o + 2] + pad);
      z1 = Math.max(z1, net.segments[o + 1] + pad, net.segments[o + 3] + pad);
    }
    box.set([x0, z0, x1, z1], v * 4);
  }
  const sum = new Float32Array(Math.max(1, net.summits.length) * 4);
  net.summits.forEach((s, i) => sum.set([s.x, s.z, s.h, s.main ? Math.max(0.81, s.slope) : Math.min(0.79, s.slope)], i * 4));

  const bSegs = gpu.bufferFrom(net.segments, BU.STORAGE, 'segs');
  const bVal = gpu.bufferFrom(net.valleys, BU.STORAGE, 'valleys');
  const bBox = gpu.bufferFrom(box, BU.STORAGE, 'vbox');
  const bSum = gpu.bufferFrom(sum, BU.STORAGE, 'summits');

  const uniBuf = gpu.buffer(80, BU.UNIFORM | BU.COPY_DST, 'genU');
  const uniData = (o: { outOrigin: number; outSpacing: number; outSize: number; macroOrigin: number; macroSpacing: number; macroSize: number; maxOct: number; detail: number }, rowOffset: number, rows: number) => {
    const ab = new ArrayBuffer(80), f = new Float32Array(ab), u = new Uint32Array(ab);
    f[0] = net.center[0]; f[1] = net.center[1]; u[2] = nV; u[3] = net.summits.length;
    f[4] = o.outOrigin; f[5] = o.outOrigin; f[6] = o.outSpacing; u[7] = o.outSize;
    f[8] = o.macroOrigin; f[9] = o.macroOrigin; f[10] = o.macroSpacing; u[11] = o.macroSize;
    u[12] = seed; u[13] = o.maxOct; f[14] = o.detail; u[15] = 1;
    u[16] = rowOffset; u[17] = rows; u[18] = Number(new URLSearchParams(location.search).get('genmask') ?? 0);
    return ab;
  };
  type GenOpts = Parameters<typeof uniData>[0];

  // Work is split into short submissions (bounded rows per dispatch) so no single submit runs long enough to
  // trip a driver/browser GPU watchdog on slow hardware.
  const run = async (pipe: GPUComputePipeline, o: GenOpts, out: GPUBuffer, macroIn: GPUBuffer | null, samplesPerChunk: number, smoothIn: GPUBuffer | null = null, blurAxis = 0) => {
    const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 5, resource: { buffer: out } }];
    if (smoothIn) entries.push({ binding: 7, resource: { buffer: smoothIn } });
    if (macroIn) entries.push({ binding: 6, resource: { buffer: macroIn } });
    else entries.push({ binding: 1, resource: { buffer: bSegs } }, { binding: 2, resource: { buffer: bVal } }, { binding: 3, resource: { buffer: bBox } }, { binding: 4, resource: { buffer: bSum } });
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    const size = o.outSize;
    const rows = Math.min(size, Math.max(8, Math.floor(samplesPerChunk / size / 8) * 8));
    for (let r0 = 0; r0 < size; r0 += rows) {
      const ud = uniData(o, r0, rows);
      new Uint32Array(ud)[19] = blurAxis;
      gpu.queue.writeBuffer(uniBuf, 0, ud);
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(rows / 8));
      pass.end();
      gpu.queue.submit([enc.finish()]);
      await gpu.queue.onSubmittedWorkDone();
    }
  };

  const M = WORLD.macroSize;
  const macroDetail = gpu.buffer(M * M * 4, BU.STORAGE, 'macroDetail');
  const macroFar = gpu.buffer(WORLD.farSize * WORLD.farSize * 4, BU.STORAGE, 'macroFar');
  const mSpacing = (WORLD.detailHalf * 2) / M;
  await run(pMacro, { outOrigin: -WORLD.detailHalf, outSpacing: mSpacing, outSize: M, macroOrigin: 0, macroSpacing: 1, macroSize: 1, maxOct: 0, detail: 1 }, macroDetail, null, 65536);
  onProgress(0.3);
  await run(pMacro, { outOrigin: -WORLD.farHalf, outSpacing: WORLD.farSpacing, outSize: WORLD.farSize, macroOrigin: 0, macroSpacing: 1, macroSize: 1, maxOct: 0, detail: 1 }, macroFar, null, 65536);
  onProgress(0.5);

  // blurred copies of the macro grids for the gully direction field (radius 9 texels: ~72 m / ~290 m)
  const blur = async (src: GPUBuffer, size: number, spacing: number, origin: number) => {
    const tmp = gpu.buffer(size * size * 4, BU.STORAGE, 'blurTmp');
    const dst = gpu.buffer(size * size * 4, BU.STORAGE, 'macroSmooth');
    const o = { outOrigin: origin, outSpacing: spacing, outSize: size, macroOrigin: origin, macroSpacing: spacing, macroSize: size, maxOct: 9, detail: 1 };
    await run(pBlur, o, tmp, src, size * size, null, 0);
    await run(pBlur, o, dst, tmp, size * size, null, 1);
    tmp.destroy();
    return dst;
  };
  const smoothDetail = await blur(macroDetail, M, mSpacing, -WORLD.detailHalf);
  const smoothFar = await blur(macroFar, WORLD.farSize, WORLD.farSpacing, -WORLD.farHalf);

  const N = WORLD.detailSize;
  const outDetail = gpu.buffer(N * N * 4, BU.STORAGE | BU.COPY_SRC, 'hDetailGen');
  await run(pDetail, { outOrigin: -WORLD.detailHalf, outSpacing: WORLD.detailSpacing, outSize: N, macroOrigin: -WORLD.detailHalf, macroSpacing: mSpacing, macroSize: M, maxOct: 6, detail: 1 }, outDetail, macroDetail, 262144, smoothDetail);
  onProgress(0.8);
  const outFar = gpu.buffer(WORLD.farSize * WORLD.farSize * 4, BU.STORAGE | BU.COPY_SRC, 'hFarGen');
  await run(pDetail, { outOrigin: -WORLD.farHalf, outSpacing: WORLD.farSpacing, outSize: WORLD.farSize, macroOrigin: -WORLD.farHalf, macroSpacing: WORLD.farSpacing, macroSize: WORLD.farSize, maxOct: 6, detail: 0 }, outFar, macroFar, 262144, smoothFar);

  const dData = new Float32Array(await gpu.readBuffer(outDetail, N * N * 4));
  const fData = new Float32Array(await gpu.readBuffer(outFar, WORLD.farSize * WORLD.farSize * 4));
  onProgress(1);
  for (const b of [bSegs, bVal, bBox, bSum, macroDetail, macroFar, outDetail, outFar, uniBuf, smoothDetail, smoothFar]) b.destroy();

  return {
    detail: new Grid(dData, N, WORLD.detailSpacing, -WORLD.detailHalf),
    far: new Grid(fData, WORLD.farSize, WORLD.farSpacing, -WORLD.farHalf),
  };
}
