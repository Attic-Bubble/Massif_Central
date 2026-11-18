// Per-frame uniform block. Layout mirrored in src/render/frame.ts (byte offsets in comments).
struct Frame {
  viewProj: mat4x4f,              // 0
  invViewProj: mat4x4f,           // 64
  view: mat4x4f,                  // 128
  shadowVP: array<mat4x4f, 4>,    // 192
  camPos: vec4f,                  // 448  xyz, time (s)
  camFwd: vec4f,                  // 464  xyz, near
  camRight: vec4f,                // 480  xyz, tan(halfFovX)
  camUp: vec4f,                   // 496  xyz, tan(halfFovY)
  sunDir: vec4f,                  // 512  xyz (towards the sun), cos(sun angular radius)
  sunColor: vec4f,                // 528  rgb solar illuminance at top of atmosphere, w = exposure
  screen: vec4f,                  // 544  w, h, 1/w, 1/h
  fog: vec4f,                     // 560  valley fog density (1/m), fog top (m), haze scale, fog anim time
  wind: vec4f,                    // 576  dir.x, dir.z, strength, gust time
  veg: vec4f,                     // 592  density, distance scale, ground cover dist, canopy-on-terrain distance
  splits: vec4f,                  // 608  cascade far distances
  shadowInfo: vec4f,              // 624  cascades, map size, 1/size, horizon strength
  froxel: vec4f,                  // 640  near depth, far depth, log(far/near), slices
  site: vec4f,                    // 656  buron x, z, radius, rotation
  debug: vec4f,                   // 672  show terrain LOD, time of day (h), wetness, unused
  world: vec4f,                   // 688  detailHalf, detailSpacing, farHalf, farSpacing
  world2: vec4f,                  // 704  detailSize, farSize, ecoSize, ecoSpacing
  lod: vec4f,                     // 720  tree lod0, lod1, terrain lod range, msaa
  prevViewProj: mat4x4f,          // 736
};                                // 800 bytes
