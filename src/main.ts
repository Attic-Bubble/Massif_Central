// Massif Central — entry point: loading, world generation, systems, frame loop.

import { FAST, settings, urlParams, WORLD } from './core/config';
import { Gpu } from './gpu/gpu';
import { buildWorld, World } from './world/world';
import { packEco } from './world/ecology';
import { hillshade } from './world/preview';
import { Globals } from './render/globals';
import { TerrainRenderer } from './terrain/terrainRenderer';
import { Renderer } from './render/renderer';
import { CameraController, Viewpoint } from './camera/camera';
import { DebugPanel } from './ui/debugPanel';
import { findViewpoints } from './world/viewpoints';
import { VegetationManager } from './vegetation/vegetationManager';
import { placeVegetation } from './vegetation/placement';
import { GroundCover } from './vegetation/groundCover';
import { buildBuron, buildDryWalls, buildPath, findSite, flattenSite, rasterizePaths } from './structures/buron';
import { StructureRenderer } from './structures/structureRenderer';

declare global { interface Window { __massif: Record<string, unknown> } }
const api: Record<string, unknown> = { ready: false };
window.__massif = api;

const $ = (id: string) => document.getElementById(id)!;
let loadT0 = performance.now();
async function progress(msg: string, frac: number) {
  $('loader-msg').textContent = msg;
  ($('loader-bar') as HTMLElement).style.width = `${Math.round(frac * 100)}%`;
  console.log(`[load ${((performance.now() - loadT0) / 1000).toFixed(1)}s] ${msg}`);
  // yield so the page can repaint
  await new Promise((r) => setTimeout(r, 0));
}

function showError(e: unknown) {
  console.error(e);
  api.error = String((e as Error)?.message ?? e);
  const el = $('error');
  el.hidden = false;
  el.innerHTML = '<div></div>';
  (el.firstChild as HTMLElement).textContent = String((e as Error)?.message ?? e);
  $('loader').hidden = true;
}

async function main() {
  loadT0 = performance.now();
  const canvas = $('gfx') as HTMLCanvasElement;
  await progress('Starting WebGPU…', 0.01);
  const gpu = await Gpu.create(canvas);
  const world: World = await buildWorld(gpu, progress);

  if (urlParams.get('preview') === 'map') return previewMap(world);

  // ---------------------------------------------------------------- the buron, walls and footpath
  await progress('Building the buron, stone by stone…', 0.46);
  const site = findSite(world.eco, world.hf, world.seed);
  flattenSite(world.hf, site);
  world.hf.recomputeBlocks();
  const buron = buildBuron(site, world.hf, world.seed);
  const wallLines = buildDryWalls(buron.mesh, site, world.hf, world.seed, buron.colliders);
  const path = buildPath(world.hy, world.hf, buron.door, world.seed);
  rasterizePaths(world.eco, [path, [[buron.doorIn[0], buron.doorIn[1]], buron.door]]);
  console.log(`[buron] site ${site.x.toFixed(0)},${site.z.toFixed(0)} floor ${site.floor.toFixed(0)} m, path ${path.length} pts, walls ${wallLines.length}`);

  await progress('Uploading terrain and baking surface textures…', 0.5);
  const globals = new Globals(gpu);
  await globals.init();
  await globals.uploadTerrain(world.hf);
  const packed = packEco(world.eco);
  globals.uploadEco(packed.a, packed.b);

  await progress('Compiling the renderer…', 0.6);
  const terrain = new TerrainRenderer(gpu, globals, world.hf);
  const renderer = new Renderer(gpu, globals, terrain, canvas);
  await renderer.init();

  // ---------------------------------------------------------------- vegetation
  await progress('Growing beech, fir, spruce, pine, birch and alder…', 0.66);
  const veg = new VegetationManager(gpu, globals);
  veg.buildModels(world.seed);
  await progress('Placing the forest (species suitability and crown competition)…', 0.74);
  const tp = performance.now();
  const ecoIdx = (x: number, z: number) => {
    const e = world.eco, i = Math.round((x + WORLD.detailHalf) / e.spacing), j = Math.round((z + WORLD.detailHalf) / e.spacing);
    return Math.max(0, Math.min(e.size - 1, j)) * e.size + Math.max(0, Math.min(e.size - 1, i));
  };
  const parc: [number, number] = [site.x - site.vx[0] * 17, site.z - site.vx[1] * 17];
  const place = placeVegetation(world.eco, world.seed, {
    radii: veg.radii,
    exclusions: [{ x: site.x, z: site.z, r: 13 }, { x: parc[0], z: parc[1], r: 16 }],
    paths: (x, z) => world.eco.pathDist[ecoIdx(x, z)],
  });
  console.log(`[veg] placement ${place.count} in ${(performance.now() - tp).toFixed(0)} ms`, place.bySpecies);
  await progress('Drawing leaves and baking tree impostors…', 0.84);
  await veg.init(place);
  renderer.addDrawable(veg);
  const ground = new GroundCover(gpu, globals, veg.leafAtlas);
  renderer.addDrawable(ground);
  const structures = new StructureRenderer(gpu, globals, buron.mesh, buron.colliders);
  structures.center = [site.x, site.z];
  renderer.addDrawable(structures);
  renderer.site = [site.x, site.z, 24, site.angle];

  // ---------------------------------------------------------------- camera + viewpoints
  const cam = new CameraController(canvas, world.hf);
  const vps: Viewpoint[] = findViewpoints(world);
  {
    // the buron, seen from below the door at an angle
    const [dx, dz] = buron.door;
    const ex = dx - site.vx[0] * 14 + site.ux[0] * 9, ez = dz - site.vx[1] * 14 + site.ux[1] * 9;
    const ey = world.hf.height(ex, ez) + 1.7;
    const yaw = Math.atan2(site.x - ex, -(site.z - ez));
    vps.splice(2, 0, { name: 'Buron', pos: [ex, ey, ez], yaw, pitch: 0.08, walk: true });
  }
  cam.colliders.push(structures);
  // the full-resolution eco maps (~250 MB) were only needed for placement, packing and viewpoints
  for (const k of ['slope', 'north', 'east', 'convex', 'moisture', 'forest', 'grassType', 'rock', 'parcelEdge', 'streamDist', 'streamWidth', 'pathDist', 'treeline', 'height'] as const) {
    (world.eco as unknown as Record<string, Float32Array>)[k] = new Float32Array(0);
  }
  world.eco.parcelId = new Uint32Array(0);
  world.eco.plantation = new Uint8Array(0);
  cam.home = vps[4] ?? vps[0];
  cam.goTo(cam.home);
  addEventListener('keydown', (e) => {
    if (e.code.startsWith('Digit') && !e.repeat) {
      const i = Number(e.code.slice(5)) - 1;
      if (vps[i]) cam.goTo(vps[i]);
    }
  });

  // ---------------------------------------------------------------- debug panel
  const panel = new DebugPanel({
    stats: () => {
      const t = renderer.timer;
      const rows: [string, string][] = [
        ['FPS', `${panel.fps.toFixed(0)}  (${panel.frameMs.toFixed(1)} ms)`],
        ['CPU frame', `${cpuMs.toFixed(2)} ms`],
        ['GPU', t.enabled ? `${t.total.toFixed(2)} ms (main ${(t.ms.get('main') ?? 0).toFixed(2)})` : 'n/a (no timestamp-query)'],
        ['Resolution', `${renderer.width}×${renderer.height} · MSAA ${settings.q.msaa}×`],
        ['Draw calls', `${renderer.drawCalls}`],
        ['Terrain chunks', `${terrain.visibleNodes}  (${(terrain.triangles / 1e6).toFixed(2)} M tris)`],
        ['Camera', `${cam.pos[0].toFixed(0)}, ${cam.pos[2].toFixed(0)}`],
        ['Altitude', `${cam.pos[1].toFixed(0)} m  (ground ${world.hf.height(cam.pos[0], cam.pos[2]).toFixed(0)} m)`],
        ['Mode / speed', `${cam.walking ? 'walking' : 'flight'} · ${cam.speed.toFixed(1)} m/s · base ${cam.baseSpeed.toFixed(0)}`],
        ['Seed', `${world.seed}${FAST ? ' (fast)' : ''}`],
        ['Terrain', world.source],
      ];
      for (const extra of statHooks) rows.push(...extra());
      if (gpu.shaderErrors.length) rows.push(['GPU errors', `<span class="warn">${gpu.shaderErrors.length}</span>`]);
      return rows;
    },
    viewpoints: vps.map((v) => ({ name: v.name, go: () => cam.goTo(v) })),
    resetCamera: () => cam.home && cam.goTo(cam.home),
    toggleWalk: () => cam.setWalking(!cam.walking),
    regenerate: (seed) => { const u = new URL(location.href); u.searchParams.set('seed', String(seed)); location.href = u.toString(); },
  });
  const statHooks: (() => [string, string][])[] = [];
  statHooks.push(() => [...veg.stats(), ['Ground cover', `${(ground.instances / 1000).toFixed(0)}k cells`], ['Buron + walls', `${(structures.triangles / 1000).toFixed(0)}k tris`]]);

  // ---------------------------------------------------------------- frame loop
  let last = performance.now();
  let cpuMs = 0;
  let frameWaiters: { n: number; r: () => void }[] = [];
  const manual = urlParams.has('manual'); // test mode: frames are rendered only on request
  const frame = (now: number) => {
    if (!manual) requestAnimationFrame(frame);
    const dtMs = Math.min(250, now - last);
    last = now;
    const dt = dtMs / 1000;
    const t0 = performance.now();
    if (settings.timeFlow > 0) { settings.timeOfDay = Math.min(19.5, settings.timeOfDay + settings.timeFlow * dt); panel.refresh(); }
    cam.update(Math.min(dt, 0.1));
    renderer.render(cam, Math.min(dt, 0.1));
    cpuMs = cpuMs * 0.9 + (performance.now() - t0) * 0.1;
    panel.tick(dtMs, now);
    if (frameWaiters.length) {
      for (const w of frameWaiters) w.n--;
      const done = frameWaiters.filter((w) => w.n <= 0);
      frameWaiters = frameWaiters.filter((w) => w.n > 0);
      done.forEach((w) => w.r());
    }
  };

  // first frame, then reveal
  await progress('Lighting the morning…', 0.98);
  renderer.render(cam, 0.016);
  await gpu.queue.onSubmittedWorkDone();
  console.log(`[load] ready in ${((performance.now() - loadT0) / 1000).toFixed(1)} s`);
  $('loader').hidden = true;
  const start = $('start');
  start.hidden = false;
  $('start-note').textContent = `Seed ${world.seed} · ${gpu.adapterInfo} · quality “${settings.qualityName}” (debug panel: F1)`;
  const go = () => { start.hidden = true; cam.capture(); };
  $('start-btn').onclick = go;
  canvas.addEventListener('click', () => { if (start.hidden && !cam.captured) cam.capture(); });
  document.addEventListener('pointerlockchange', () => { if (!document.pointerLockElement && !start.hidden) return; });
  if (!manual) requestAnimationFrame((t) => { last = t; requestAnimationFrame(frame); });

  // ---------------------------------------------------------------- test / automation API
  Object.assign(api, {
    ready: true,
    world, renderer, cam, settings, vps,
    setCamera: (x: number, y: number, z: number, yaw: number, pitch: number) => { cam.goTo({ name: 'api', pos: [x, y, z], yaw, pitch, walk: false }); },
    viewpoint: (i: number) => { cam.goTo(vps[i]); },
    setTime: (h: number) => { settings.timeOfDay = h; panel.refresh(); },
    hideUI: () => { $('start').hidden = true; $('debug').classList.add('hidden'); },
    showPanel: () => { $('debug').classList.remove('hidden'); },
    waitFrames: async (n: number) => {
      if (!manual) return new Promise<void>((r) => frameWaiters.push({ n, r }));
      for (let i = 0; i < n; i++) { frame(performance.now()); await gpu.queue.onSubmittedWorkDone(); }
    },
    stats: () => panel.fps,
    addStats: (f: () => [string, string][]) => statHooks.push(f),
    /** dev: read back an rgba8 texture-array layer into an overlay canvas */
    showTexture: async (name: 'leaf' | 'impA' | 'impN', layer: number, mip = 0) => {
      const tex = name === 'leaf' ? veg.leafAtlas : name === 'impA' ? veg.impA : veg.impN;
      const w = Math.max(1, tex.width >> mip), h = Math.max(1, tex.height >> mip);
      const bpr = Math.ceil((w * 4) / 256) * 256;
      const buf = gpu.device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = gpu.device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex, mipLevel: mip, origin: [0, 0, layer] }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: h }, [w, h, 1]);
      gpu.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange());
      const c = document.createElement('canvas');
      c.width = w * 2; c.height = h;
      c.style.cssText = 'position:fixed;left:0;top:0;z-index:99;background:#468;width:' + Math.min(w * 2, 1200) + 'px';
      const g = c.getContext('2d')!;
      const img = g.createImageData(w * 2, h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const s0 = y * bpr + x * 4, d0 = (y * w * 2 + x) * 4, d1 = d0 + w * 4;
        img.data[d0] = src[s0]; img.data[d0 + 1] = src[s0 + 1]; img.data[d0 + 2] = src[s0 + 2]; img.data[d0 + 3] = 255;
        img.data[d1] = src[s0 + 3]; img.data[d1 + 1] = src[s0 + 3]; img.data[d1 + 2] = src[s0 + 3]; img.data[d1 + 3] = 255;
      }
      g.putImageData(img, 0, 0);
      document.querySelectorAll('canvas.dbgtex').forEach((e) => e.remove());
      c.className = 'dbgtex';
      document.body.append(c);
      buf.unmap();
    },
  });
}

function previewMap(world: World) {
  const c = document.createElement('canvas');
  c.style.cssText = 'position:fixed;left:0;top:0;z-index:100';
  document.body.appendChild(c);
  const size = Number(urlParams.get('size') ?? 8192);
  const cx = Number(urlParams.get('cx') ?? 0), cz = Number(urlParams.get('cz') ?? 0);
  const e = world.eco, E = e.size;
  const layer = urlParams.get('layer');
  hillshade(world.hf.detail, c, {
    x0: cx - size / 2, z0: cz - size / 2, size, px: Number(urlParams.get('px') ?? 1024),
    overlay: (x, z) => {
      const border = (Math.abs(Math.abs(x) - WORLD.playHalf) < size / 600 && Math.abs(z) < WORLD.playHalf) || (Math.abs(Math.abs(z) - WORLD.playHalf) < size / 600 && Math.abs(x) < WORLD.playHalf);
      if (border) return [255, 40, 40];
      const i = Math.round((x + WORLD.detailHalf) / e.spacing), j = Math.round((z + WORLD.detailHalf) / e.spacing);
      if (i < 0 || j < 0 || i >= E || j >= E) return null;
      const k = j * E + i;
      if (e.streamDist[k] < Math.max(e.streamWidth[k], size / 1400)) return [40, 90, 230];
      if (layer === 'landuse') {
        if (e.plantation[k]) return [20, 60, 35];
        if (e.forest[k] > 0.5) return [50, 110, 40];
        if (e.grassType[k] > 0.7) return [150, 200, 90];
        if (e.grassType[k] < 0.3) return [190, 160, 110];
        return null;
      }
      return null;
    },
  });
  Object.assign(window.__massif, { world, ready: true });
}

main().catch(showError);
