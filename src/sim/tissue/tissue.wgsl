// Tissus : reproduit src/sim/tissue/model.rs (même ordre des tirages aléatoires). Population variable comme
// les bactéries : liste libre en pile (les mortes empilent dans `tissue_update`, les naissances dépilent dans
// `tissue_birth`), dispatch indirect sur le plus haut emplacement utilisé. Par tick : clés, grille (grid.wgsl),
// mouvements (forces et compression, dans un tampon à part), mise à jour, arguments, naissances, arguments.
// Trois layouts (simulation, forces, arguments) pour rester sous 8 storage buffers par passe : les numéros de
// liaison sont uniques dans ce module. `world` (binding 0) vient de world.wgsl.

struct Counters {
  alive: atomic<u32>,
  free_top: atomic<i32>,
  divide: atomic<u32>,
  high_water: atomic<u32>,
  // Cellules souches à poser par les naissances de ce tick, et dernier organisme posé : la demande
  // (`world.tissue_seed`) vaut pour toute la frame, mais une seule souche est posée par organisme.
  seed_now: u32,
  last_organism: u32,
};

@group(0) @binding(1) var<storage, read_write> body: array<vec4f>;   // position, rayon, énergie
@group(0) @binding(2) var<storage, read_write> info: array<vec4u>;   // type (FREE : place libre), organisme, aléa, signal (bits)
@group(0) @binding(3) var<storage, read_write> counters: Counters;
@group(0) @binding(4) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(5) var<storage, read_write> divide_list: array<u32>;
@group(0) @binding(6) var<storage, read_write> motion: array<vec4f>; // vitesse, compression
@group(0) @binding(7) var<storage, read_write> secreted: array<atomic<u32>>;
@group(0) @binding(8) var medium: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> keys: array<u32>;
@group(0) @binding(10) var<storage, read_write> start: array<u32>;
@group(0) @binding(11) var<storage, read_write> sorted: array<u32>;
// [0..3] : mise à jour (groupes de 256) ; [3..6] : naissances (groupes de 64).
@group(0) @binding(12) var<storage, read_write> args: array<u32>;
// Dessin indirect des disques (4 sommets, une instance par emplacement jusqu'au plus haut).
@group(0) @binding(13) var<storage, read_write> draw_args: array<u32>;

// Côté de la boîte en cellules (passes sans la texture du milieu) et cases par côté, fixés à la création.
override SIM_SIZE: f32 = 1024.0;
override GRID_SIDE: u32 = 128u;

const TAU: f32 = 6.28318530717958647;
const INVALID: u32 = 0xFFFFFFFFu;
const FREE: u32 = 255u;
// Constantes de model.rs.
const CAPACITY: u32 = 32768u;
const STEM: u32 = 0u;
const EPITHELIUM: u32 = 1u;
const STALK: u32 = 2u;
const CORE: u32 = 3u;
const STEM_RADIUS: f32 = 2.5;
const DIVIDE_RADIUS: f32 = 3.0;
const ADHESION_RANGE: f32 = 1.25;
const MOBILITY: f32 = 0.5;
const MAX_STEP: f32 = 0.5;
const EAT: f32 = 0.01;
const ENERGY_MAX: f32 = 1.0;
const GROW_ENERGY: f32 = 0.3;
const TOXIN_KILL: f32 = 0.05;
const SECRETE_SCALE: f32 = 65536.0;
const SIGNAL_RATE: f32 = 0.05;
const CONTACT_PRESSURE: f32 = 0.3;
const GRADIENT_MIN: f32 = 1e-5;
const DAUGHTER_OFFSET: f32 = 0.5;
const SENSE_RADIUS: i32 = 6;
const CHILD_RNG_MIX: u32 = 0x9E3779B9u;
const GROWTH_RATE = array<f32, 4>(1.0, 1.2, 1.0, 0.8);
const ADHESION = array<f32, 16>(
  1.0, 0.6, 0.6, 0.6,
  0.6, 1.0, 0.5, 0.3,
  0.6, 0.5, 1.0, 0.5,
  0.6, 0.3, 0.5, 1.0,
);

fn wrapf(v: f32, size: f32) -> f32 {
  let r = v - size * floor(v / size);
  return select(r, 0.0, r >= size);
}

fn sim_size() -> u32 {
  return textureDimensions(medium).x;
}

// PCG, identique à `rand01` de physarum.rs.
fn rand01(s: ptr<function, u32>) -> f32 {
  *s = *s * 747796405u + 2891336453u;
  let word = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u;
  let out = (word >> 22u) ^ word;
  return f32(out >> 8u) / 16777216.0;
}

fn cell_of(p: vec2f, size: u32) -> vec2u {
  let s = f32(size);
  return min(vec2u(u32(wrapf(p.x, s)), u32(wrapf(p.y, s))), vec2u(size - 1u));
}

// = kind_for.
fn kind_for(b: f32) -> u32 {
  if (b > world.tissue_high) {
    return CORE;
  }
  if (b >= world.tissue_low) {
    return STALK;
  }
  return EPITHELIUM;
}

struct Sample {
  a: f32,
  b: f32,
  toxin: f32,
  grad_a: vec2f,
};

fn medium_at(c: vec2u, dx: i32, dy: i32, size: u32) -> vec4f {
  let s = i32(size);
  let q = vec2i((i32(c.x) + dx + s) % s, (i32(c.y) + dy + s) % s);
  return textureLoad(medium, q, 0);
}

// = sample : canaux du milieu r = nutriment, g = toxine, b = A, a = B.
fn sample(pos: vec2f) -> Sample {
  let size = sim_size();
  let c = cell_of(pos, size);
  let center = medium_at(c, 0, 0, size);
  var sum = 0.0;
  var count = 0.0;
  for (var dy = -SENSE_RADIUS; dy <= SENSE_RADIUS; dy++) {
    for (var dx = -SENSE_RADIUS; dx <= SENSE_RADIUS; dx++) {
      if (dx * dx + dy * dy <= SENSE_RADIUS * SENSE_RADIUS) {
        sum += medium_at(c, dx, dy, size).w;
        count += 1.0;
      }
    }
  }
  var out: Sample;
  out.a = center.z;
  out.b = sum / count;
  out.toxin = center.y;
  out.grad_a = vec2f(
    (medium_at(c, 1, 0, size).z - medium_at(c, -1, 0, size).z) * 0.5,
    (medium_at(c, 0, 1, size).z - medium_at(c, 0, -1, size).z) * 0.5,
  );
  return out;
}

// --- Layout des forces : clés et mouvements -------------------------------------------------------------

// = Spec::key de grid.rs.
fn case_of(p: vec2f) -> u32 {
  let s = SIM_SIZE;
  let len = s / f32(GRID_SIDE);
  let cx = min(u32(wrapf(p.x, s) / len), GRID_SIDE - 1u);
  let cy = min(u32(wrapf(p.y, s) / len), GRID_SIDE - 1u);
  return cy * GRID_SIDE + cx;
}

@compute @workgroup_size(256)
fn tissue_keys(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&keys)) { return; }
  var k = INVALID;
  if (i < atomicLoad(&counters.high_water) && info[i].x != FREE) {
    k = case_of(body[i].xy);
  }
  keys[i] = k;
}

@compute @workgroup_size(256)
fn tissue_motion(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= atomicLoad(&counters.high_water)) { return; }
  let k = keys[i];
  if (k == INVALID) {
    motion[i] = vec4f(0.0);
    return;
  }
  let me = body[i];
  let mi = info[i];
  let s = SIM_SIZE;
  let kx = k % GRID_SIDE;
  let ky = k / GRID_SIDE;
  var f = vec2f(0.0);
  var pressure = 0.0;
  for (var n = 0u; n < 9u; n++) {
    let cx = (kx + GRID_SIDE + n % 3u - 1u) % GRID_SIDE;
    let cy = (ky + GRID_SIDE + n / 3u - 1u) % GRID_SIDE;
    let c = cy * GRID_SIDE + cx;
    for (var q = start[c]; q < start[c + 1u]; q++) {
      let j = sorted[q];
      if (j == i) { continue; }
      // = pair_force_and_push.
      let other = body[j];
      let oi = info[j];
      var d = other.xy - me.xy;
      d = d - s * round(d / s);
      let dist = length(d);
      let rest = me.z + other.z;
      var nrm = vec2f(select(-1.0, 1.0, i < j), 0.0);
      if (dist > 1e-6) {
        nrm = d / dist;
      }
      var kf = 0.0;
      if (dist < rest) {
        let push = world.tissue_stiffness * (rest - dist);
        pressure += push;
        kf = -push;
      } else if (mi.y == oi.y && dist < ADHESION_RANGE * rest) {
        kf = world.tissue_adhesion * ADHESION[mi.x * 4u + oi.x] * (dist - rest);
      }
      f += nrm * kf;
    }
  }
  var v = MOBILITY * f;
  let len = length(v);
  if (len > MAX_STEP) {
    v = v * (MAX_STEP / len);
  }
  motion[i] = vec4f(v, pressure, 0.0);
}

// --- Layout de simulation : mise à jour, naissances, réinitialisation ------------------------------------

@compute @workgroup_size(256)
fn tissue_update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= atomicLoad(&counters.high_water)) { return; }
  let inf = info[i];
  if (inf.x == FREE) { return; }
  let me = body[i];
  let m = motion[i];
  let size = sim_size();
  let s = sample(me.xy); // au centre avant le déplacement (= step_cell)
  let sz = f32(size);
  let pos = vec2f(wrapf(me.x + m.x, sz), wrapf(me.y + m.y, sz));
  let old_signal = bitcast<f32>(inf.w);
  let signal = old_signal + SIGNAL_RATE * (s.b - old_signal);
  var kind = inf.x;
  if (kind != STEM) {
    kind = kind_for(signal);
  }
  let energy = min(me.w + EAT * s.a - world.tissue_upkeep, ENERGY_MAX);
  var radius = me.z;
  if (energy > GROW_ENERGY) {
    let inhibition = clamp(1.0 - m.z / CONTACT_PRESSURE, 0.0, 1.0);
    radius = min(radius + world.tissue_growth * GROWTH_RATE[kind] * inhibition, DIVIDE_RADIUS);
  }
  var rng = inf.z;
  let roll_toxin = rand01(&rng);
  // Gomme (scalpel) : découpe les cellules sous le pinceau (hors de la référence CPU, sans pinceau).
  let cut = world.brush_active != 0u && world.brush_mode == 4u
    && distance(me.xy, vec2f(world.brush_x, world.brush_y)) < world.brush_radius;
  if (energy <= 0.0 || roll_toxin < s.toxin * TOXIN_KILL || cut) {
    info[i] = vec4u(FREE, inf.y, rng, bitcast<u32>(signal));
    atomicSub(&counters.alive, 1u);
    let t = atomicAdd(&counters.free_top, 1);
    free_list[u32(t)] = i;
    return;
  }
  body[i] = vec4f(pos, radius, energy);
  info[i] = vec4u(kind, inf.y, rng, bitcast<u32>(signal));
  let c = cell_of(pos, size);
  atomicAdd(&secreted[c.y * size + c.x], u32(world.tissue_secretion * f32(world.substeps) * SECRETE_SCALE + 0.5));
  if (radius >= DIVIDE_RADIUS) {
    let k = atomicAdd(&counters.divide, 1u);
    divide_list[k] = i;
  }
}

// Pile : un emplacement, ou CAPACITY si elle est vide (la naissance est alors annulée).
fn pop_free() -> u32 {
  let t = atomicSub(&counters.free_top, 1);
  if (t <= 0) {
    atomicAdd(&counters.free_top, 1);
    return CAPACITY;
  }
  return free_list[u32(t - 1)];
}

// = division_axis.
fn division_axis(grad: vec2f, roll: f32) -> vec2f {
  let len = length(grad);
  if (len > GRADIENT_MIN) {
    return vec2f(-grad.y, grad.x) / len;
  }
  let t = TAU * roll;
  return vec2f(cos(t), sin(t));
}

@compute @workgroup_size(64)
fn tissue_birth(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  let divisions = atomicLoad(&counters.divide);
  let sz = f32(sim_size());
  if (j < divisions) {
    let slot = pop_free();
    if (slot == CAPACITY) { return; } // liste pleine : la mère réessaiera au tick suivant
    // = divide.
    let parent = divide_list[j];
    let pb = body[parent];
    let pi = info[parent];
    let s = sample(pb.xy);
    var rng = pi.z;
    let axis = division_axis(s.grad_a, rand01(&rng));
    let radius = pb.z * 0.70710678118654752;
    let o = DAUGHTER_OFFSET * radius * axis;
    let signal = bitcast<f32>(pi.w);
    var kind = pi.x;
    if (kind == STEM) {
      kind = kind_for(signal);
    }
    let energy = pb.w * 0.5;
    body[parent] = vec4f(wrapf(pb.x + o.x, sz), wrapf(pb.y + o.y, sz), radius, energy);
    info[parent] = vec4u(kind, pi.y, rng, pi.w);
    body[slot] = vec4f(wrapf(pb.x - o.x, sz), wrapf(pb.y - o.y, sz), radius, energy);
    info[slot] = vec4u(kind, pi.y, rng ^ CHILD_RNG_MIX, pi.w);
    atomicAdd(&counters.alive, 1u);
    atomicMax(&counters.high_water, slot + 1u);
    return;
  }
  if (j - divisions >= counters.seed_now) { return; }
  let slot = pop_free();
  if (slot == CAPACITY) { return; }
  // = stem : cellule souche au point cliqué.
  let pos = vec2f(wrapf(world.stem_x, sz), wrapf(world.stem_y, sz));
  body[slot] = vec4f(pos, STEM_RADIUS, ENERGY_MAX);
  info[slot] = vec4u(STEM, world.tissue_organism, (world.tissue_organism * 2654435761u) ^ (slot * 374761393u), 0u);
  atomicAdd(&counters.alive, 1u);
  atomicMax(&counters.high_water, slot + 1u);
}

// Réinitialisation : toutes les places libres (pile décroissante : les plus basses sortent d'abord).
@compute @workgroup_size(256)
fn tissue_reset(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= CAPACITY) { return; }
  free_list[i] = CAPACITY - 1u - i;
  info[i] = vec4u(FREE, 0u, 0u, 0u);
  if (i == 0u) {
    atomicStore(&counters.alive, 0u);
    atomicStore(&counters.free_top, i32(CAPACITY));
    atomicStore(&counters.divide, 0u);
    atomicStore(&counters.high_water, 0u);
    counters.seed_now = 0u;
    counters.last_organism = 0u;
  }
}

// --- Layout des arguments ---------------------------------------------------------------------------------

@compute @workgroup_size(1)
fn tissue_args_birth() {
  var seed = 0u;
  if (world.tissue_seed != 0u && world.tissue_organism != counters.last_organism) {
    seed = world.tissue_seed;
    counters.last_organism = world.tissue_organism;
  }
  counters.seed_now = seed;
  let n = atomicLoad(&counters.divide) + seed;
  args[3] = (n + 63u) / 64u;
  args[4] = 1u;
  args[5] = 1u;
}

@compute @workgroup_size(1)
fn tissue_args_update() {
  let hw = atomicLoad(&counters.high_water);
  args[0] = (hw + 255u) / 256u;
  args[1] = 1u;
  args[2] = 1u;
  draw_args[0] = 4u;
  draw_args[1] = hw;
  draw_args[2] = 0u;
  draw_args[3] = 0u;
  atomicStore(&counters.divide, 0u);
}
