// Physarum (Jones 2010) : reproduit src/sim/microbes/physarum.rs (référence CPU).
// `world` (binding 0) vient de world.wgsl, préfixé à cette source. Agents en SoA, monde torique de la taille du milieu.

@group(0) @binding(1) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> angle: array<f32>;
@group(0) @binding(3) var<storage, read_write> rng: array<u32>;
@group(0) @binding(4) var<storage, read_write> deposit: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> trail: array<f32>;
@group(0) @binding(6) var medium: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> trail_tmp: array<f32>;

const TAU: f32 = 6.28318530717958647;
const FIXED_SCALE: f32 = 4096.0; // = FIXED_SCALE de physarum.rs

fn wrapf(v: f32, size: f32) -> f32 {
  let r = v - size * floor(v / size);
  return select(r, 0.0, r >= size);
}

fn cell_of(p: vec2f, size: u32) -> vec2u {
  let s = f32(size);
  return min(vec2u(u32(wrapf(p.x, s)), u32(wrapf(p.y, s))), vec2u(size - 1u));
}

const TOX_REPEL: f32 = 50.0; // = TOX_REPEL de physarum.rs

// Champ perçu (`perceived` de physarum.rs) : traces + couplage x B − TOX_REPEL x toxine.
fn sense(p: vec2f, a: f32, size: u32) -> f32 {
  let c = cell_of(p + world.sensor_dist * vec2f(cos(a), sin(a)), size);
  let m = textureLoad(medium, vec2i(c), 0);
  return trail[c.y * size + c.x] + world.coupling * m.w - TOX_REPEL * m.y;
}

// PCG, identique à `rand01` de physarum.rs.
fn rand01(i: u32) -> f32 {
  let s = rng[i] * 747796405u + 2891336453u;
  rng[i] = s;
  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  let out = (word >> 22u) ^ word;
  return f32(out >> 8u) / 16777216.0;
}

@compute @workgroup_size(256)
fn update_agents(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let n = world.agent_count;
  if (i >= n) { return; }
  let size = textureDimensions(medium).x;
  let s = f32(size);

  // Pinceau d'ensemencement : tampon circulaire de `seed_count` agents replacés dans le disque du pinceau.
  if (world.seed_count > 0u && (i + n - world.seed_offset) % n < world.seed_count) {
    let r = world.brush_radius * sqrt(rand01(i));
    let t = TAU * rand01(i);
    pos[i] = vec2f(wrapf(world.brush_x + r * cos(t), s), wrapf(world.brush_y + r * sin(t), s));
    angle[i] = TAU * rand01(i);
    return;
  }

  let p = pos[i];
  var a = angle[i];
  let front = sense(p, a, size);
  let left = sense(p, a + world.sensor_angle, size);
  let right = sense(p, a - world.sensor_angle, size);
  let rnd = rand01(i); // tiré à chaque pas, comme la référence CPU

  if (front > left && front > right) {
    // tout droit
  } else if (front < left && front < right) {
    a += select(-world.turn_angle, world.turn_angle, rnd < 0.5);
  } else if (left > right) {
    a += world.turn_angle;
  } else if (right > left) {
    a -= world.turn_angle;
  }
  a = wrapf(a, TAU);
  let np = vec2f(wrapf(p.x + world.step_len * cos(a), s), wrapf(p.y + world.step_len * sin(a), s));
  pos[i] = np;
  angle[i] = a;

  let c = cell_of(np, size);
  atomicAdd(&deposit[c.y * size + c.x], u32(world.deposit * FIXED_SCALE + 0.5));
}

// Départ : disque central de rayon size/4, chaque agent orienté vers l'extérieur.
@compute @workgroup_size(256)
fn init_agents(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= world.agent_count) { return; }
  let s = f32(textureDimensions(medium).x);
  rng[i] = i * 1664525u + world.seed * 1013904223u + 1u;
  let r = 0.25 * s * sqrt(rand01(i));
  let t = TAU * rand01(i);
  pos[i] = vec2f(0.5 * s) + r * vec2f(cos(t), sin(t));
  angle[i] = t;
}

// Traces, passe 1 : moyenne 3x3 torique, décroissance, dépôt de la cellule. Lit `trail`, écrit `trail_tmp`.
@compute @workgroup_size(8, 8)
fn trail_blur(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(medium).x;
  if (gid.x >= size || gid.y >= size) { return; }
  var sum = 0.0;
  for (var dy = 0u; dy < 3u; dy++) {
    let row = ((gid.y + size + dy - 1u) % size) * size;
    for (var dx = 0u; dx < 3u; dx++) {
      sum += trail[row + (gid.x + size + dx - 1u) % size];
    }
  }
  let i = gid.y * size + gid.x;
  trail_tmp[i] = sum / 9.0 * (1.0 - world.decay) + f32(atomicLoad(&deposit[i])) / FIXED_SCALE;
}

// Traces, passe 2 : recopie ponctuelle et remise à zéro du dépôt (aucune lecture de voisin, donc sans course).
@compute @workgroup_size(8, 8)
fn trail_commit(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(medium).x;
  if (gid.x >= size || gid.y >= size) { return; }
  let i = gid.y * size + gid.x;
  // Gomme (pinceau 4) : les traces du disque sont effacées.
  let erased = world.brush_active != 0u && world.brush_mode == 4u
    && distance(vec2f(gid.xy), vec2f(world.brush_x, world.brush_y)) < world.brush_radius;
  trail[i] = select(trail_tmp[i], 0.0, erased);
  atomicStore(&deposit[i], 0u);
}
