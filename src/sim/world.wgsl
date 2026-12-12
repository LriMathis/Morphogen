// Paramètres du monde : un seul uniform partagé par toutes les passes. Miroir exact de `WorldParams`
// (src/sim/world.rs) : un champ de 4 octets par ligne, dans le même ordre.
struct World {
  // milieu
  f: f32,
  k: f32,
  da: f32,
  db: f32,
  dt: f32,
  brush_x: f32,
  brush_y: f32,
  brush_radius: f32,
  brush_active: u32,
  brush_mode: u32,
  seed: u32,
  init_mode: u32,
  // Physarum
  sensor_angle: f32,
  sensor_dist: f32,
  turn_angle: f32,
  step_len: f32,
  deposit: f32,
  decay: f32,
  coupling: f32,
  trail_feed: f32,
  agent_count: u32,
  seed_offset: u32,
  seed_count: u32,
  substeps: u32,
  // microscope
  aspect_x: f32,
  aspect_y: f32,
  trail_weight: f32,
  mode: u32,
  fluo_mask: u32,
  exposure: f32,
  bloom_threshold: f32,
  bloom_knee: f32,
  bloom_intensity: f32,
  vignette: f32,
  screen_w: f32,
  screen_h: f32,
  // bactéries
  bact_seed_count: u32,
  bact_seed_salt: u32,
  bact_mutation: f32,
  bact_move_cost: f32,
  // vue
  view_x: f32,
  view_y: f32,
  view_zoom: f32,
  bacilli_zoom: f32,
};

@group(0) @binding(0) var<uniform> world: World;
