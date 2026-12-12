// Répulsion des bactéries : reproduit `capsule`, `closest_points`, `pair_push` et `total_push` de
// src/sim/microbes/bacteria.rs. Deux passes avant la mise à jour : `bact_keys` écrit la case de chaque
// emplacement (grid.wgsl reconstruit ensuite la grille), `bact_push` somme les poussées des voisins dans un
// tampon à part, que la mise à jour applique : aucune bactérie n'écrit une position qu'une voisine lit.
// `world` (binding 0) vient de world.wgsl.

struct Counters {
  alive: atomic<u32>,
  free_top: atomic<i32>,
  divide: atomic<u32>,
  high_water: atomic<u32>,
};

@group(0) @binding(1) var<storage, read> state: array<vec4f>; // position, angle, énergie
@group(0) @binding(2) var<storage, read> genes: array<vec4u>; // génome, mémoire, aléa, vivante
@group(0) @binding(3) var<storage, read_write> counters: Counters;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read> start: array<u32>;
@group(0) @binding(6) var<storage, read> sorted: array<u32>;
@group(0) @binding(7) var<storage, read_write> push: array<vec2f>;

// Côté de la boîte en cellules et cases par côté, fixés à la création du pipeline.
override SIM_SIZE: f32 = 1024.0;
override GRID_SIDE: u32 = 256u;
const INVALID: u32 = 0xFFFFFFFFu;

// Constantes de bacteria.rs.
const RADIUS: f32 = 0.5;
const HALF_LEN_MIN: f32 = 0.5;
const HALF_LEN_GROWTH: f32 = 1.0;
const GROWTH_START: f32 = 0.4;
const MAX_PUSH: f32 = 0.5;
const CROSSING: f32 = 0.05;

fn wrapf(v: f32, size: f32) -> f32 {
  let r = v - size * floor(v / size);
  return select(r, 0.0, r >= size);
}

// = Spec::key de grid.rs.
fn case_of(p: vec2f) -> u32 {
  let len = SIM_SIZE / f32(GRID_SIDE);
  let cx = min(u32(wrapf(p.x, SIM_SIZE) / len), GRID_SIDE - 1u);
  let cy = min(u32(wrapf(p.y, SIM_SIZE) / len), GRID_SIDE - 1u);
  return cy * GRID_SIDE + cx;
}

fn min_image(d: vec2f) -> vec2f {
  return d - SIM_SIZE * round(d / SIM_SIZE);
}

// = shape(energie, traits().division).half_len.
fn half_len(st: vec4f, g: vec4u) -> f32 {
  let division = 0.6 + 1.2 * f32((g.x >> 12u) & 0xFu) / 15.0;
  let progress = clamp(st.w / max(division, 1e-6), 0.0, 1.0);
  let growth = clamp((progress - GROWTH_START) / (1.0 - GROWTH_START), 0.0, 1.0);
  return HALF_LEN_MIN + HALF_LEN_GROWTH * growth;
}

@compute @workgroup_size(256)
fn bact_keys(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&keys)) { return; }
  var k = INVALID;
  if (i < atomicLoad(&counters.high_water) && genes[i].w != 0u) {
    k = case_of(state[i].xy);
  }
  keys[i] = k;
}

// = closest_points (Ericson 5.1.9) : renvoie p - q.
fn closest_delta(a0: vec2f, a1: vec2f, b0: vec2f, b1: vec2f) -> vec2f {
  let eps = 1e-8;
  let d1 = a1 - a0;
  let d2 = b1 - b0;
  let r = a0 - b0;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  var s = 0.0;
  var t = 0.0;
  if (a <= eps && e <= eps) {
    s = 0.0;
    t = 0.0;
  } else if (a <= eps) {
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= eps) {
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let denom = a * e - b * b;
      if (denom > eps) {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
      }
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  return (a0 + d1 * s) - (b0 + d2 * t);
}

@compute @workgroup_size(256)
fn bact_push(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= atomicLoad(&counters.high_water)) { return; }
  let k = keys[i];
  let stiffness = world.bact_stiffness;
  if (k == INVALID || stiffness <= 0.0) {
    push[i] = vec2f(0.0);
    return;
  }
  let st = state[i];
  let dir = vec2f(cos(st.z), sin(st.z));
  let h = half_len(st, genes[i]);
  let a0 = st.xy - dir * h;
  let a1 = st.xy + dir * h;
  let kx = k % GRID_SIDE;
  let ky = k / GRID_SIDE;
  var sum = vec2f(0.0);
  for (var n = 0u; n < 9u; n++) {
    let cx = (kx + GRID_SIDE + n % 3u - 1u) % GRID_SIDE;
    let cy = (ky + GRID_SIDE + n / 3u - 1u) % GRID_SIDE;
    let c = cy * GRID_SIDE + cx;
    for (var s = start[c]; s < start[c + 1u]; s++) {
      let j = sorted[s];
      if (j == i) { continue; }
      let sj = state[j];
      let dj = vec2f(cos(sj.z), sin(sj.z));
      let hj = half_len(sj, genes[j]);
      let bc = st.xy + min_image(sj.xy - st.xy);
      let d = closest_delta(a0, a1, bc - dj * hj, bc + dj * hj);
      let dist = length(d);
      let rest = 2.0 * RADIUS;
      if (dist >= rest) { continue; }
      // = pair_push : segments qui se croisent, droite des centres ; centres confondus, normale.
      let centers = st.xy - bc;
      let center_dist = length(centers);
      var nrm: vec2f;
      if (dist > CROSSING) {
        nrm = d / dist;
      } else if (center_dist > 1e-6) {
        nrm = centers / center_dist;
      } else if (i < j) {
        nrm = vec2f(-dir.y, dir.x);
      } else {
        nrm = vec2f(dj.y, -dj.x);
      }
      sum += nrm * (stiffness * (rest - dist) * 0.5);
    }
  }
  let len = length(sum);
  if (len > MAX_PUSH) {
    sum = sum * (MAX_PUSH / len);
  }
  push[i] = sum;
}
