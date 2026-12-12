// Bactéries : reproduit src/sim/microbes/bacteria.rs. `world` (binding 0) vient de world.wgsl.
// Population variable : liste libre en pile. Les morts empilent (passe `update`), les naissances
// dépilent (passe `birth`) : jamais les deux dans la même passe, donc pas de course sur la pile.

struct Counters {
  alive: atomic<u32>,
  free_top: atomic<i32>,
  divide: atomic<u32>,
  high_water: atomic<u32>,
};

@group(0) @binding(1) var<storage, read_write> state: array<vec4f>;   // position, angle, énergie
@group(0) @binding(2) var<storage, read_write> genes: array<vec4u>;   // génome, mémoire (bits), aléa, vivante
@group(0) @binding(3) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(4) var<storage, read_write> divide_list: array<u32>;
@group(0) @binding(5) var<storage, read_write> counters: Counters;
@group(0) @binding(6) var<storage, read_write> consumed: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> color: array<atomic<u32>>; // 3 par cellule
@group(0) @binding(8) var medium: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> push: array<vec2f>; // répulsion (bacteria_push.wgsl)

const TAU: f32 = 6.28318530717958647;
const PI: f32 = 3.14159265358979324;
const CAPACITY: u32 = 1048576u;     // = CAPACITY de bacteria.rs
const SEED_ENERGY: f32 = 0.5;       // = SEED_ENERGY
const CHEMO_GAIN: f32 = 50.0;       // = CHEMO_GAIN
const CONSUME_SCALE: f32 = 4096.0;  // = CONSUME_SCALE
const DEFAULT_GENOME: u32 = 0x88888888u;
const COLOR_SCALE: f32 = 256.0;     // = optics::COLOR_SCALE
const RADIUS: f32 = 0.5;            // = RADIUS, HALF_LEN_MIN, HALF_LEN_GROWTH, GROWTH_START
const HALF_LEN_MIN: f32 = 0.5;
const HALF_LEN_GROWTH: f32 = 1.0;
const GROWTH_START: f32 = 0.4;

fn wrapf(v: f32, size: f32) -> f32 {
  let r = v - size * floor(v / size);
  return select(r, 0.0, r >= size);
}

fn cell_of(p: vec2f, size: u32) -> vec2u {
  let s = f32(size);
  return min(vec2u(u32(wrapf(p.x, s)), u32(wrapf(p.y, s))), vec2u(size - 1u));
}

// PCG, identique à `rand01` de physarum.rs.
fn rand01(s: ptr<function, u32>) -> f32 {
  *s = *s * 747796405u + 2891336453u;
  let word = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u;
  let out = (word >> 22u) ^ word;
  return f32(out >> 8u) / 16777216.0;
}

fn gene(g: u32, i: u32) -> u32 { return (g >> (4u * i)) & 0xFu; }
fn unit(g: u32, i: u32) -> f32 { return f32(gene(g, i)) / 15.0; }
fn with_gene(g: u32, i: u32, v: u32) -> u32 {
  let shift = 4u * i;
  return (g & ~(0xFu << shift)) | ((v & 0xFu) << shift);
}

fn mutate(genome: u32, rate: f32, s: ptr<function, u32>) -> u32 {
  var out = genome;
  for (var i = 0u; i < 8u; i++) {
    let roll = rand01(s);
    let direction = rand01(s);
    if (roll < rate) {
      let g = gene(out, i);
      let next = select(min(g + 1u, 15u), select(g - 1u, 0u, g == 0u), direction < 0.5);
      out = with_gene(out, i, next);
    }
  }
  return out;
}

fn hue_rgb(h: f32) -> vec3f {
  // Teinte saturée à 90 % : rouge, jaune, vert, cyan, bleu, magenta (affichage seulement, hors référence CPU).
  let k = (vec3f(5.0, 3.0, 1.0) + h * 6.0) % 6.0;
  return 1.0 - 0.9 * clamp(min(k, 4.0 - k), vec3f(0.0), vec3f(1.0));
}

fn deposit_color(p: vec2f, size: u32, genome: u32) {
  let c = cell_of(p, size);
  let base = (c.y * size + c.x) * 3u;
  let rgb = hue_rgb(unit(genome, 5u));
  atomicAdd(&color[base], u32(rgb.r * COLOR_SCALE + 0.5));
  atomicAdd(&color[base + 1u], u32(rgb.g * COLOR_SCALE + 0.5));
  atomicAdd(&color[base + 2u], u32(rgb.b * COLOR_SCALE + 0.5));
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

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= atomicLoad(&counters.high_water)) { return; }
  let g = genes[i];
  if (g.w == 0u) { return; }
  let size = textureDimensions(medium).x;
  let s = f32(size);
  let st = state[i];
  let c = cell_of(st.xy, size);
  let m = textureLoad(medium, vec2i(c), 0);
  let r = max(m.x, 0.0);
  let toxin = m.y;
  let memory = bitcast<f32>(g.y);

  // Traits (= `traits` de bacteria.rs).
  let speed = 0.2 + 1.3 * unit(g.x, 0u);
  let tumble = 0.02 + 0.3 * unit(g.x, 1u);
  let affinity = unit(g.x, 2u);
  let division = 0.6 + 1.2 * unit(g.x, 3u);
  let resistance = unit(g.x, 4u);
  let efficiency = 0.05 + 0.15 * unit(g.x, 7u);

  let p_tumble = clamp(tumble * (1.0 - affinity * clamp((r - memory) * CHEMO_GAIN, 0.0, 1.0)), 0.0, 1.0);
  var rng = g.z;
  let roll_tumble = rand01(&rng);
  let roll_angle = rand01(&rng);
  let roll_toxin = rand01(&rng);
  let angle = select(st.z, TAU * roll_angle, roll_tumble < p_tumble);
  let pushed = st.xy + push[i]; // poussée de la répulsion, calculée avant cette passe
  let pos = vec2f(wrapf(pushed.x + speed * cos(angle), s), wrapf(pushed.y + speed * sin(angle), s));
  let eaten = efficiency * r; // r : excédent de nutriment (canal R), lui seul nourrit
  let energy = st.w + eaten - world.bact_move_cost * speed;
  atomicAdd(&consumed[c.y * size + c.x], u32(eaten * CONSUME_SCALE + 0.5));

  if (roll_toxin < toxin * (1.0 - resistance) || energy <= 0.0) {
    genes[i] = vec4u(g.x, bitcast<u32>(r), rng, 0u);
    atomicSub(&counters.alive, 1u);
    let t = atomicAdd(&counters.free_top, 1);
    free_list[u32(t)] = i;
    return;
  }
  state[i] = vec4f(pos, angle, energy);
  genes[i] = vec4u(g.x, bitcast<u32>(r), rng, 1u);
  deposit_color(pos, size, g.x);
  if (energy > division) {
    let k = atomicAdd(&counters.divide, 1u);
    divide_list[k] = i;
  }
}

@compute @workgroup_size(64)
fn birth(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  let divisions = atomicLoad(&counters.divide);
  let size = textureDimensions(medium).x;
  let s = f32(size);
  if (j < divisions) {
    let slot = pop_free();
    if (slot == CAPACITY) { return; } // liste pleine : le parent garde son énergie
    let parent = divide_list[j];
    let ps = state[parent];
    let pg = genes[parent];
    let energy = ps.w * 0.5;
    var rng = pg.z;
    let child = mutate(pg.x, world.bact_mutation, &rng);
    // = division_offset : chaque fille naît sur une moitié du bâtonnet (forme du parent avant division).
    let division = 0.6 + 1.2 * unit(pg.x, 3u);
    let progress = clamp(ps.w / max(division, 1e-6), 0.0, 1.0);
    let growth = clamp((progress - GROWTH_START) / (1.0 - GROWTH_START), 0.0, 1.0);
    let o = 0.5 * (HALF_LEN_MIN + HALF_LEN_GROWTH * growth + RADIUS);
    let d = vec2f(cos(ps.z), sin(ps.z)) * o;
    state[parent] = vec4f(wrapf(ps.x + d.x, s), wrapf(ps.y + d.y, s), ps.z, energy);
    genes[parent].z = rng;
    state[slot] = vec4f(wrapf(ps.x - d.x, s), wrapf(ps.y - d.y, s), wrapf(ps.z + PI, TAU), energy);
    genes[slot] = vec4u(child, pg.y, rng ^ 0x9E3779B9u, 1u); // = CHILD_RNG_MIX
    atomicAdd(&counters.alive, 1u);
    atomicMax(&counters.high_water, slot + 1u);
    return;
  }
  let k = j - divisions;
  if (k >= world.bact_seed_count) { return; }
  let slot = pop_free();
  if (slot == CAPACITY) { return; }
  // `slot` change à chaque tick : deux ticks d'une même frame (même sel) ne sèment pas les mêmes bactéries.
  var rng = ((k + 1u) * 2654435761u) ^ (world.bact_seed_salt * 2246822519u) ^ (slot * 374761393u);
  let radius = world.brush_radius * sqrt(rand01(&rng));
  let t = TAU * rand01(&rng);
  let pos = vec2f(wrapf(world.brush_x + radius * cos(t), s), wrapf(world.brush_y + radius * sin(t), s));
  let genome = with_gene(DEFAULT_GENOME, 5u, min(u32(rand01(&rng) * 16.0), 15u));
  state[slot] = vec4f(pos, TAU * rand01(&rng), SEED_ENERGY);
  genes[slot] = vec4u(genome, 0u, rng, 1u);
  atomicAdd(&counters.alive, 1u);
  atomicMax(&counters.high_water, slot + 1u);
}

// Réinitialisation : toutes les places libres (pile décroissante : les plus basses sortent d'abord).
@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= CAPACITY) { return; }
  free_list[i] = CAPACITY - 1u - i;
  genes[i] = vec4u(0u, 0u, 0u, 0u);
  if (i == 0u) {
    atomicStore(&counters.alive, 0u);
    atomicStore(&counters.free_top, i32(CAPACITY));
    atomicStore(&counters.divide, 0u);
    atomicStore(&counters.high_water, 0u);
  }
}
