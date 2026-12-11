// Milieu de Gray-Scott : reproduit exactement src/sim/medium/gray_scott.rs (référence CPU).
// Canaux (CLAUDE.md) : r = nutriment, g = oxygène (constants à l'étape 1), b = morphogène A, a = morphogène B. Grille torique, laplacien 3x3 (centre -1, côtés 0.2, diagonales 0.05).

struct Params {
  f: f32, k: f32, da: f32, db: f32,
  dt: f32, brush_radius: f32, brush_x: f32, brush_y: f32,
  brush_active: f32, seed: f32, init_mode: f32, _pad: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn load(c: vec2i, size: vec2i) -> vec2f {
  return textureLoad(src, (c + size) % size, 0).zw;
}

@compute @workgroup_size(8, 8)
fn step_main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2i(textureDimensions(src));
  let c = vec2i(gid.xy);
  if (c.x >= size.x || c.y >= size.y) { return; }

  let center = load(c, size);
  let sides = load(c + vec2i(-1, 0), size) + load(c + vec2i(1, 0), size)
            + load(c + vec2i(0, -1), size) + load(c + vec2i(0, 1), size);
  let diagonals = load(c + vec2i(-1, -1), size) + load(c + vec2i(1, -1), size)
                + load(c + vec2i(-1, 1), size) + load(c + vec2i(1, 1), size);
  let lap = -center + 0.2 * sides + 0.05 * diagonals;

  let a = center.x;
  let b = center.y;
  let reaction = a * b * b;
  var na = a + p.dt * (p.da * lap.x - reaction + p.f * (1.0 - a));
  var nb = b + p.dt * (p.db * lap.y + reaction - (p.k + p.f) * b);

  if (p.brush_active > 0.5 && distance(vec2f(c), vec2f(p.brush_x, p.brush_y)) < p.brush_radius) {
    na = 0.5;
    nb = 0.25;
  }
  textureStore(dst, c, vec4f(1.0, 1.0, na, nb));
}

fn hash(q: vec2u) -> f32 {
  var h = q.x * 1664525u + q.y * 1013904223u + u32(p.seed) * 374761393u;
  h = h ^ (h >> 16u);
  h = h * 2246822519u;
  h = h ^ (h >> 13u);
  return f32(h & 0xffffffu) / 16777216.0;
}

const SEED_HALF = 6; // = SEED_HALF de patterns.rs

// init_mode 0 : carré central de demi-côté SEED_HALF (motif du self-test, identique au CPU).
// init_mode 1 : graines carrées réparties au hasard sur une grille de blocs de 64 px.
@compute @workgroup_size(8, 8)
fn init_main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2i(textureDimensions(dst));
  let c = vec2i(gid.xy);
  if (c.x >= size.x || c.y >= size.y) { return; }

  var seeded = false;
  if (p.init_mode < 0.5) {
    let d = abs(c - size / 2);
    seeded = d.x < SEED_HALF && d.y < SEED_HALF;
  } else {
    let block = c / 64;
    let local = abs(c % 64 - vec2i(32));
    seeded = hash(vec2u(block)) < 0.2 && local.x < 6 && local.y < 6;
  }
  textureStore(dst, c, select(vec4f(1.0, 1.0, 1.0, 0.0), vec4f(1.0, 1.0, 0.5, 0.25), seeded));
}
