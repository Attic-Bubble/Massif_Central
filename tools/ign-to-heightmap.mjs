#!/usr/bin/env node
// Convert IGN RGE ALTI® / BD ALTI® tiles (ESRI ASCII grid, Lambert-93) into the app's detail heightmap.
//
//   node tools/ign-to-heightmap.mjs --center 663500,6447500 --name puymary [--size 4096] [--spacing 2] tiles/*.asc
//
// Writes public/heightmaps/<name>.f32 (little-endian float32, size² samples, row 0 = north) and <name>.json.
// Then open the app with ?heightmap=<name>. The surroundings beyond the 8 km detail square stay procedural.
// RGE ALTI® and BD ALTI® are distributed by IGN under the Etalab Open Licence 2.0 (geoservices.ign.fr);
// keep the attribution "© IGN" when you publish derived data.

import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const opt = { size: 4096, spacing: 2, name: 'ign', center: null, files: [] };
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--size') opt.size = Number(args[++i]);
  else if (a === '--spacing') opt.spacing = Number(args[++i]);
  else if (a === '--name') opt.name = args[++i];
  else if (a === '--center') opt.center = args[++i].split(',').map(Number);
  else if (a === '--help' || a === '-h') { usage(); process.exit(0); }
  else opt.files.push(a);
}
function usage() {
  console.log('usage: node tools/ign-to-heightmap.mjs --center X,Y --name NAME [--size 4096] [--spacing 2] tile1.asc [tile2.asc ...]');
  console.log('  X,Y: Lambert-93 (EPSG:2154) coordinates of the centre of the 8 km square, in metres');
}
if (!opt.center || !opt.files.length) { usage(); process.exit(1); }
if (!/^[\w.-]+$/.test(opt.name)) { console.error('invalid --name'); process.exit(1); }

function readAsc(file) {
  const txt = fs.readFileSync(file, 'utf8');
  const lines = txt.split(/\r?\n/);
  const h = {};
  let k = 0;
  for (; k < lines.length; k++) {
    const m = lines[k].trim().match(/^([a-zA-Z_]+)\s+(-?[\d.eE+-]+)$/);
    if (!m) break;
    h[m[1].toLowerCase()] = Number(m[2]);
  }
  const ncols = h.ncols, nrows = h.nrows, cs = h.cellsize;
  if (!ncols || !nrows || !cs) throw new Error(`${file}: not an ESRI ASCII grid`);
  const nodata = h.nodata_value ?? -99999;
  // cell centres
  const x0 = h.xllcenter ?? h.xllcorner + cs / 2;
  const y0 = h.yllcenter ?? h.yllcorner + cs / 2;
  const data = new Float32Array(ncols * nrows);
  let n = 0;
  for (; k < lines.length && n < data.length; k++) {
    const parts = lines[k].trim().split(/\s+/);
    for (const p of parts) if (p !== '') data[n++] = Number(p);
  }
  if (n !== data.length) throw new Error(`${file}: expected ${data.length} values, found ${n}`);
  // row 0 of the file is the northernmost row
  const yTop = y0 + (nrows - 1) * cs;
  return { ncols, nrows, cs, x0, yTop, nodata, data, file };
}

const tiles = opt.files.map(readAsc);
console.log(`read ${tiles.length} tile(s): ${tiles.map((t) => `${path.basename(t.file)} ${t.ncols}x${t.nrows}@${t.cs}m`).join(', ')}`);

function sample(X, Y) {
  for (const t of tiles) {
    const gx = (X - t.x0) / t.cs, gy = (t.yTop - Y) / t.cs;
    if (gx < 0 || gy < 0 || gx > t.ncols - 1 || gy > t.nrows - 1) continue;
    const i = Math.min(t.ncols - 2, Math.floor(gx)), j = Math.min(t.nrows - 2, Math.floor(gy));
    const fx = gx - i, fy = gy - j;
    const a = t.data[j * t.ncols + i], b = t.data[j * t.ncols + i + 1], c = t.data[(j + 1) * t.ncols + i], d = t.data[(j + 1) * t.ncols + i + 1];
    if ([a, b, c, d].some((v) => v === t.nodata)) continue;
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
  }
  return NaN;
}

const N = opt.size, sp = opt.spacing, half = (N * sp) / 2;
const [cx, cy] = opt.center;
const out = new Float32Array(N * N);
let missing = 0, mn = Infinity, mx = -Infinity;
for (let j = 0; j < N; j++) {
  const z = -half + j * sp; // world z grows to the south
  for (let i = 0; i < N; i++) {
    const x = -half + i * sp;
    const v = sample(cx + x, cy - z);
    if (Number.isNaN(v)) { missing++; out[j * N + i] = NaN; continue; }
    out[j * N + i] = v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
}
// fill gaps outside the tiles with the nearest valid value along the row/column (keeps the file usable)
if (missing) {
  console.warn(`warning: ${missing} samples (${((missing / (N * N)) * 100).toFixed(1)}%) not covered by the tiles; filling`);
  for (let pass = 0; pass < 2; pass++) for (let j = 0; j < N; j++) {
    let last = NaN;
    for (let i = 0; i < N; i++) { const k = pass ? i * N + j : j * N + i; if (Number.isNaN(out[k])) { if (!Number.isNaN(last)) out[k] = last; } else last = out[k]; }
    last = NaN;
    for (let i = N - 1; i >= 0; i--) { const k = pass ? i * N + j : j * N + i; if (Number.isNaN(out[k])) { if (!Number.isNaN(last)) out[k] = last; } else last = out[k]; }
  }
  for (let k = 0; k < out.length; k++) if (Number.isNaN(out[k])) out[k] = Number.isFinite(mn) ? mn : 0;
}
const dir = path.join('public', 'heightmaps');
fs.mkdirSync(dir, { recursive: true });
fs.writeFileSync(path.join(dir, `${opt.name}.f32`), Buffer.from(out.buffer));
fs.writeFileSync(path.join(dir, `${opt.name}.json`), JSON.stringify({
  size: N, spacing: sp, crs: 'EPSG:2154', center: [cx, cy], minHeight: mn, maxHeight: mx,
  source: `© IGN — ${tiles.map((t) => path.basename(t.file)).join(', ')} (Licence Ouverte Etalab 2.0)`,
}, null, 2));
console.log(`wrote ${dir}/${opt.name}.f32 (${N}x${N} @ ${sp} m, ${mn.toFixed(1)}–${mx.toFixed(1)} m). Open the app with ?heightmap=${opt.name}`);
