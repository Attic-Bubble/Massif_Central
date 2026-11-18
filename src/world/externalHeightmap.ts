// Optional real elevation data for the detailed region.
//
// `?heightmap=NAME` loads `heightmaps/NAME.json` + `heightmaps/NAME.f32` (served from /public), produced by
// tools/ign-to-heightmap.mjs from IGN RGE ALTI® / BD ALTI® ASCII grid tiles. The raw file must be a
// little-endian float32 grid of WORLD.detailSize² samples at WORLD.detailSpacing metres, row-major,
// north (−Z) first. Anything else is rejected and the procedural terrain is used.

import { WORLD } from '../core/config';
import { Grid } from './heightfield';

interface Meta { size: number; spacing: number; source?: string; minHeight?: number; maxHeight?: number }

export async function loadExternalHeightmap(name: string): Promise<Grid | null> {
  if (!/^[\w.-]+$/.test(name)) throw new Error('invalid heightmap name');
  const base = `./heightmaps/${name}`;
  const meta = (await (await fetch(`${base}.json`)).json()) as Meta;
  if (meta.size !== WORLD.detailSize || Math.abs(meta.spacing - WORLD.detailSpacing) > 1e-6) {
    throw new Error(`heightmap must be ${WORLD.detailSize}² at ${WORLD.detailSpacing} m (got ${meta.size}² at ${meta.spacing} m)`);
  }
  const buf = await (await fetch(`${base}.f32`)).arrayBuffer();
  if (buf.byteLength !== meta.size * meta.size * 4) throw new Error('heightmap size mismatch');
  const data = new Float32Array(buf);
  console.log(`[world] loaded external heightmap ${name} (${meta.source ?? 'unknown source'})`);
  return new Grid(data, meta.size, meta.spacing, -WORLD.detailHalf);
}
