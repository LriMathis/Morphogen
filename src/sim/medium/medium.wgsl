// Milieu de Gray-Scott : reproduit exactement src/sim/medium/gray_scott.rs (référence CPU).
// Canaux (CLAUDE.md) : r = nutriment, g = oxygène (constants à l'étape 1), b = morphogène A, a = morphogène B. Grille torique, laplacien 3x3 (centre -1, côtés 0.2, diagonales 0.05).

// `world` (binding 0) vient de world.wgsl, préfixé à cette source.
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<storage, read> trail: array<f32>;
@group(0) @binding(4) var<storage, read> consumed: array<u32>; // nutriment mangé par les bactéries
@group(0) @binding(5) var<storage, read> secreted: array<u32>; // B sécrété par les tissus
const CONSUME_SCALE = 4096.0; // = CONSUME_SCALE de bacteria.rs
const SECRETE_SCALE = 65536.0; // = SECRETE_SCALE de tissue/model.rs
const NUTRIENT_DECAY_TICK = 0.003; // = NUTRIENT_DECAY_TICK de gray_scott.rs

// Canaux : r = nutriment, g = toxine, b = morphogène A, a = morphogène B.
fn load(c: vec2i, size: vec2i) -> vec4f {
  return textureLoad(src, (c + size) % size, 0);
}

// Chimie de gray_scott.rs (step_full).
const NUTRIENT_DIFFUSION = 0.2;
const TOXIN_DIFFUSION = 0.1;
const TOXIN_DECAY = 0.002;
const TOX_KILL = 0.03;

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

  let r = center.x;
  let g = center.y;
  let a = center.z;
  let b = center.w;
  // Feed et élimination locaux (r : excédent de nutriment) : avec r = 0 et G = 0, ce sont exactement f et k.
  let f = world.f * (1.0 + r);
  let k = world.k + g * TOX_KILL;
  let reaction = a * b * b;
  var na = a + world.dt * (world.da * lap.z - reaction + f * (1.0 - a));
  var nb = b + world.dt * (world.db * lap.w + reaction - (k + f) * b);
  var nr = r + world.dt * (NUTRIENT_DIFFUSION * lap.x);
  var ng = g + world.dt * (TOXIN_DIFFUSION * lap.y - TOXIN_DECAY * g);

  // Couplage inverse : les traces nourrissent B. Avec trail_feed = 0, nb est inchangé à l'identique.
  nb += world.dt * world.trail_feed * trail[c.y * size.x + c.x];

  // Pinceaux (= BrushMode, et `apply_brush` de gray_scott.rs) : 0 morphogène B, 2 nutriment, 3 toxine,
  // 4 gomme ; 1 ensemence les agents (agents.wgsl).
  let brush = vec2f(world.brush_x, world.brush_y);
  if (world.brush_active != 0u && distance(vec2f(c), brush) < world.brush_radius) {
    switch world.brush_mode {
      case 0u: { na = 0.5; nb = 0.25; }
      case 2u: { nr = 1.0; }
      case 3u: { ng = 1.0; }
      case 4u: { na = 1.0; nb = 0.0; nr = 0.0; ng = 0.0; }
      default: {}
    }
  }
  textureStore(dst, c, vec4f(nr, ng, na, nb));
}

fn hash(q: vec2u) -> f32 {
  var h = q.x * 1664525u + q.y * 1013904223u + world.seed * 374761393u;
  h = h ^ (h >> 16u);
  h = h * 2246822519u;
  h = h ^ (h >> 13u);
  return f32(h & 0xffffffu) / 16777216.0;
}

const SEED_HALF = 6; // = SEED_HALF de patterns.rs
const TOXIN_OFFSET = 10; // = TOXIN_OFFSET de patterns.rs
const TOXIN_HALF = 8; // = TOXIN_HALF de patterns.rs

// init_mode 0 : carré central de demi-côté SEED_HALF (motif du self-test, identique au CPU).
// init_mode 1 : graines carrées réparties au hasard sur une grille de blocs de 64 px.
// init_mode 2 : carré central, nutriment en gradient horizontal et carré de toxine (test de la chimie).
// Partout ailleurs : excédent de nutriment R = 0, toxine G = 0.
@compute @workgroup_size(8, 8)
fn init_main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2i(textureDimensions(dst));
  let c = vec2i(gid.xy);
  if (c.x >= size.x || c.y >= size.y) { return; }

  var seeded = false;
  if (world.init_mode == 0u || world.init_mode == 2u) {
    let d = abs(c - size / 2);
    seeded = d.x < SEED_HALF && d.y < SEED_HALF;
  } else {
    let block = c / 64;
    let local = abs(c % 64 - vec2i(32));
    seeded = hash(vec2u(block)) < 0.2 && local.x < 6 && local.y < 6;
  }
  var state = select(vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.5, 0.25), seeded);
  if (world.init_mode == 2u) {
    state.x = f32(c.x) / 256.0;
    let t = abs(c - size / 2 - vec2i(TOXIN_OFFSET, 0));
    state.y = select(0.0, 1.0, t.x < TOXIN_HALF && t.y < TOXIN_HALF);
  }
  textureStore(dst, c, state);
}

// Passe nutriment, une fois par tick avant les sous-pas (`nutrient_tick` puis `secrete_tick` de gray_scott.rs) :
// tout ce que les bactéries ont mangé est retiré d'un coup, puis l'excédent décroît relativement ; le B sécrété
// par les tissus pendant le tick est ajouté. Une soustraction répartie
// sur les sous-pas, ou un retour vers une valeur de base, serait perdue dans l'arrondi du f16.
@compute @workgroup_size(8, 8)
fn nutrient_main(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2i(textureDimensions(src));
  let c = vec2i(gid.xy);
  if (c.x >= size.x || c.y >= size.y) { return; }
  var v = textureLoad(src, c, 0);
  let eaten = f32(consumed[c.y * size.x + c.x]) / CONSUME_SCALE;
  v.x = max(v.x - eaten, 0.0) * (1.0 - NUTRIENT_DECAY_TICK);
  v.w = v.w + f32(secreted[c.y * size.x + c.x]) / SECRETE_SCALE;
  textureStore(dst, c, v);
}
