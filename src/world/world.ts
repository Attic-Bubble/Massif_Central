// World generation pipeline: valley network -> GPU heightmaps -> drainage + carving -> eco maps.
// Everything derives from the seed; the same seed gives the same world.

import { settings, urlParams, WORLD } from '../core/config';
import { Gpu } from '../gpu/gpu';
import { buildValleyNet, ValleyNet } from './valleys';
import { generateHeights } from './terrainGen';
import { Grid, Heightfield } from './heightfield';
import { analyseDrainage, carveStreams, Hydrology } from './hydrology';
import { buildEco, EcoMaps } from './ecology';
import { loadExternalHeightmap } from './externalHeightmap';

export interface World {
  seed: number;
  net: ValleyNet;
  hf: Heightfield;
  hy: Hydrology;
  eco: EcoMaps;
  source: string;
}

export type Progress = (msg: string, frac: number) => Promise<void>;

export async function buildWorld(gpu: Gpu, progress: Progress): Promise<World> {
  const seed = settings.seed;
  await progress('Laying out the volcanic massif…', 0.03);
  const net = buildValleyNet(seed);
  await progress('Sculpting ridges and glacial valleys on the GPU…', 0.06);
  const t0 = performance.now();
  let { detail, far } = await generateHeights(gpu, net, seed, () => {});
  let source = 'procedural (Cantal-inspired, not real topography)';
  const ext = urlParams.get('heightmap');
  if (ext) {
    try {
      const g = await loadExternalHeightmap(ext);
      if (g) { detail = g; source = `external heightmap “${ext}” (detail region), procedural surroundings`; }
    } catch (e) {
      console.warn('external heightmap failed, using procedural terrain', e);
    }
  }
  console.log(`[world] heights ${(performance.now() - t0).toFixed(0)} ms`);
  await progress('Tracing drainage and carving streams…', 0.32);
  const hy = analyseDrainage(detail);
  const E = WORLD.ecoSize;
  const stream = { size: E, spacing: (WORLD.detailHalf * 2) / E, origin: -WORLD.detailHalf, dist: new Float32Array(E * E), width: new Float32Array(E * E) };
  if (!urlParams.has('nocarve')) carveStreams(detail, hy, stream);
  const hf = new Heightfield(new Grid(detail.data, detail.size, detail.spacing, detail.origin), far);
  await progress('Mapping soils, moisture and land use…', 0.4);
  const eco = buildEco(hf.detail, hy, stream, seed);
  return { seed, net, hf, hy, eco, source };
}
