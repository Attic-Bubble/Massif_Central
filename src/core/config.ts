// World constants, quality presets and the live, user-adjustable settings.

const params = new URLSearchParams(location.search);

/** Dev switch: `?fast` halves heightmap resolution (same world layout, coarser detail). Used for software-GPU testing. */
export const FAST = params.has('fast');

export const WORLD = (() => {
  const detailSize = FAST ? 2048 : 4096; // heightmap texels per side for the detailed region
  const detailExtent = 8192; // metres covered by the detailed heightmap
  return {
    detailSize,
    detailSpacing: detailExtent / detailSize,
    detailHalf: detailExtent / 2,
    /** blend band (m) between detailed and far heightmaps at the edge of the detailed region */
    detailBlend: 384,
    macroSize: 1024, // coarse macro-shape grid over the detailed region (8 m)
    farSize: 1024,
    farSpacing: 32,
    farHalf: 16384,
    /** eco/vegetation mask grid over the detailed region */
    ecoSize: detailSize / 2,
    /** nominal explorable square (half side, m) */
    playHalf: 2500,
    /** hard limit for the camera (half side, m) */
    cameraHalf: 12000,
  };
})();

export type QualityName = 'low' | 'medium' | 'high' | 'ultra';

export interface Quality {
  renderScale: number;
  msaa: 1 | 4;
  shadowSize: number;
  cascades: number;
  shadowDistance: number;
  groundCover: number; // multiplier on ground-cover density
  groundCoverDistance: number;
  treeLod0: number; // full mesh distance
  treeLod1: number; // simplified mesh distance
  impostorDistance: number;
  terrainLodRange: number; // CDLOD base range (m) of the finest level
  froxels: [number, number, number];
}

export const PRESETS: Record<QualityName, Quality> = {
  low: { renderScale: 0.7, msaa: 1, shadowSize: 1024, cascades: 2, shadowDistance: 140, groundCover: 0.45, groundCoverDistance: 45, treeLod0: 18, treeLod1: 110, impostorDistance: 1800, terrainLodRange: 220, froxels: [96, 54, 48] },
  medium: { renderScale: 0.85, msaa: 4, shadowSize: 2048, cascades: 3, shadowDistance: 260, groundCover: 0.7, groundCoverDistance: 65, treeLod0: 28, treeLod1: 160, impostorDistance: 3000, terrainLodRange: 320, froxels: [128, 72, 64] },
  high: { renderScale: 1, msaa: 4, shadowSize: 2048, cascades: 4, shadowDistance: 480, groundCover: 1, groundCoverDistance: 85, treeLod0: 38, treeLod1: 220, impostorDistance: 4500, terrainLodRange: 420, froxels: [160, 90, 64] },
  ultra: { renderScale: 1, msaa: 4, shadowSize: 4096, cascades: 4, shadowDistance: 650, groundCover: 1.35, groundCoverDistance: 115, treeLod0: 60, treeLod1: 320, impostorDistance: 7000, terrainLodRange: 560, froxels: [192, 108, 96] },
};

const storedQuality = (() => {
  try { return localStorage.getItem('massif.quality') as QualityName | null; } catch { return null; }
})();

export const initialQuality: QualityName = (params.get('quality') as QualityName) || storedQuality || 'high';

/** Live settings. The debug panel edits these; systems read them every frame. */
export const settings = {
  seed: Number(params.get('seed') ?? 1783) >>> 0,
  qualityName: (PRESETS[initialQuality] ? initialQuality : 'high') as QualityName,
  q: { ...PRESETS[PRESETS[initialQuality] ? initialQuality : 'high'] } as Quality,
  /** 0..1.5 multiplier: trees are thinned deterministically below 1; ground cover scales above 1 too */
  vegetationDensity: 1,
  /** multiplier on vegetation and terrain LOD distances */
  renderDistance: 1,
  /** local solar time, hours */
  timeOfDay: Number(params.get('time') ?? 8.4),
  timeFlow: 0, // hours per real second (0 = frozen)
  /** valley fog density multiplier (1 = default morning fog) */
  fogDensity: 1,
  haze: 1,
  wind: 0.55,
  exposureBias: 0,
  showTerrainLod: false,
  /** 0 shaded, 1 terrain LOD, 2 sun visibility, 3 normals, 4 albedo, 5 sun, 6 ambient */
  debugView: Number(params.get('view') ?? 0),
  freezeCulling: false,
};

/** dev overrides for preset fields, e.g. ?q_shadowSize=1024&q_cascades=2 */
function applyOverrides() {
  for (const k of Object.keys(settings.q) as (keyof Quality)[]) {
    const v = params.get('q_' + k);
    if (v !== null && typeof settings.q[k] === 'number') (settings.q as unknown as Record<string, number>)[k] = Number(v);
  }
}
applyOverrides();

export function applyPreset(name: QualityName) {
  settings.qualityName = name;
  settings.q = { ...PRESETS[name] };
  applyOverrides();
  try { localStorage.setItem('massif.quality', name); } catch { /* ignore */ }
}

export const urlParams = params;
