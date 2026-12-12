// Bactéries en bâtonnets au fort zoom : reproduit src/render/bacillus.rs. Un quad orienté (bande de 4
// sommets) par bactérie de la liste triée par bacilli_cull.wgsl ; nombre d'instances écrit par le GPU
// (`draw_indirect`). Mélange additif dans une texture
// rgba16float à la taille de l'écran : rgb = couleur de lignée x intensité, a = intensité.
// `world` (binding 0) vient de world.wgsl.

@group(0) @binding(1) var<storage, read> state: array<vec4f>; // position, angle, énergie
@group(0) @binding(2) var<storage, read> genes: array<vec4u>; // génome, mémoire, aléa, vivante
@group(0) @binding(3) var<storage, read> visible: array<u32>;  // emplacements vivants dans le champ

// Côté de la boîte en cellules (= taille du milieu), fixé à la création du pipeline.
override SIM_SIZE: f32 = 1024.0;

// Constantes de bacillus.rs.
const RADIUS: f32 = 0.5;
const HALF_LEN_MIN: f32 = 0.5;
const HALF_LEN_GROWTH: f32 = 1.0;
const GROWTH_START: f32 = 0.4;
const PINCH_START: f32 = 0.8;
const PINCH_DEPTH: f32 = 0.9;
const PINCH_WIDTH: f32 = 0.35;
const MEMBRANE: f32 = 0.12;
const CYTOPLASM: f32 = 0.7;
const RIM_GAIN: f32 = 0.6;

struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) local: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
  // demi-longueur, rayon, étranglement
  @location(2) @interpolate(flat) shape: vec3f,
};

fn gene_unit(g: u32, i: u32) -> f32 {
  return f32((g >> (4u * i)) & 0xFu) / 15.0;
}

// = hue_rgb de bacteria.wgsl et de bacillus.rs.
fn hue_rgb(h: f32) -> vec3f {
  let k = (vec3f(5.0, 3.0, 1.0) + h * 6.0) % 6.0;
  return 1.0 - 0.9 * clamp(min(k, 4.0 - k), vec3f(0.0), vec3f(1.0));
}

// = bacillus::shape.
fn bacillus_shape(energy: f32, division: f32) -> vec3f {
  let progress = clamp(energy / max(division, 1e-6), 0.0, 1.0);
  let growth = clamp((progress - GROWTH_START) / (1.0 - GROWTH_START), 0.0, 1.0);
  let pinch = clamp((progress - PINCH_START) / (1.0 - PINCH_START), 0.0, 1.0);
  return vec3f(HALF_LEN_MIN + HALF_LEN_GROWTH * growth, RADIUS, pinch);
}

// = bacillus::sdf.
fn bacillus_sdf(local: vec2f, s: vec3f) -> f32 {
  let along = max(abs(local.x) - s.x, 0.0);
  let capsule = sqrt(along * along + local.y * local.y) - s.y;
  let w = local.x / PINCH_WIDTH;
  return capsule + s.z * PINCH_DEPTH * s.y * exp(-(w * w));
}

// = bacillus::intensity.
fn bacillus_intensity(d: f32, pixel: f32) -> f32 {
  let coverage = clamp(0.5 - d / max(pixel, 1e-6), 0.0, 1.0);
  if (coverage <= 0.0) {
    return 0.0;
  }
  let rim = 1.0 - smoothstep(0.0, MEMBRANE, -d);
  return coverage * (CYTOPLASM + RIM_GAIN * rim);
}

// Taille d'un pixel en cellules : le petit côté de l'écran couvre la boîte divisée par le zoom.
fn pixel_cells() -> f32 {
  return SIM_SIZE / (min(world.screen_w, world.screen_h) * world.view_zoom);
}

@vertex
fn vs_bacilli(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> VsOut {
  var out: VsOut;
  let i = visible[k];
  let st = state[i];
  let g = genes[i];
  let division = 0.6 + 1.2 * gene_unit(g.x, 3u); // = traits().division de bacteria.rs
  let s = bacillus_shape(st.w, division);
  let px = pixel_cells();
  let ext = vec2f(s.x + s.y + px, s.y + px); // = bacillus::extent
  // Bande de deux triangles : 4 sommets par quad (la passe est limitée par les sommets).
  var corners = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let local = corners[v % 4u] * ext;
  let dir = vec2f(cos(st.z), sin(st.z));
  // Inverse de bacillus::to_local.
  let p = st.xy + dir * local.x + vec2f(-dir.y, dir.x) * local.y;
  let view = (p / SIM_SIZE - vec2f(world.view_x, world.view_y)) * world.view_zoom
    / vec2f(world.aspect_x, world.aspect_y) + 0.5;
  out.clip = vec4f(view.x * 2.0 - 1.0, 1.0 - view.y * 2.0, 0.0, 1.0);
  out.local = local;
  out.color = hue_rgb(gene_unit(g.x, 5u));
  out.shape = s;
  return out;
}

@fragment
fn fs_bacilli(in: VsOut) -> @location(0) vec4f {
  let k = bacillus_intensity(bacillus_sdf(in.local, in.shape), pixel_cells());
  if (k <= 0.0) {
    discard;
  }
  return vec4f(in.color * k, k);
}
