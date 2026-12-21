// Cellules de tissu en disques SDF avec membrane et noyau : reproduit src/render/cell_disk.rs. Un quad (bande
// de 4 sommets) par emplacement jusqu'au plus haut utilisé, nombre d'instances écrit par le GPU
// (`tissue_args_update` de tissue.wgsl) ; une place libre donne un quad dégénéré. Mélange additif dans une
// texture rgba16float à la taille de l'écran : r = corps, g = corps x noyau, b = corps x type / 3.
// `world` (binding 0) vient de world.wgsl.

@group(0) @binding(1) var<storage, read> body: array<vec4f>; // position, rayon, énergie
@group(0) @binding(2) var<storage, read> info: array<vec4u>; // type (FREE : place libre), organisme, aléa, signal

override SIM_SIZE: f32 = 1024.0;

const FREE: u32 = 255u;
// Constantes de cell_disk.rs.
const MEMBRANE: f32 = 0.35;
const CYTOPLASM: f32 = 0.55;
const RIM_GAIN: f32 = 0.6;
const NUCLEUS: f32 = 0.4;

struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) local: vec2f,
  // rayon, type
  @location(1) @interpolate(flat) cell: vec2f,
};

fn pixel_cells() -> f32 {
  return SIM_SIZE / (min(world.screen_w, world.screen_h) * world.view_zoom);
}

// = cell_disk::intensity.
fn disk_intensity(d: f32, pixel: f32) -> f32 {
  let coverage = clamp(0.5 - d / max(pixel, 1e-6), 0.0, 1.0);
  if (coverage <= 0.0) {
    return 0.0;
  }
  let rim = 1.0 - smoothstep(0.0, MEMBRANE, -d);
  return coverage * (CYTOPLASM + RIM_GAIN * rim);
}

@vertex
fn vs_tissue(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VsOut {
  var out: VsOut;
  let inf = info[i];
  if (inf.x == FREE) {
    out.clip = vec4f(2.0, 2.0, 0.0, 1.0); // hors de l'écran : rien n'est tramé
    return out;
  }
  let b = body[i];
  let ext = b.z + pixel_cells(); // = cell_disk::extent
  var corners = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let local = corners[v % 4u] * ext;
  let p = b.xy + local;
  let view = (p / SIM_SIZE - vec2f(world.view_x, world.view_y)) * world.view_zoom
    / vec2f(world.aspect_x, world.aspect_y) + 0.5;
  out.clip = vec4f(view.x * 2.0 - 1.0, 1.0 - view.y * 2.0, 0.0, 1.0);
  out.local = local;
  out.cell = vec2f(b.z, f32(inf.x));
  return out;
}

@fragment
fn fs_tissue(in: VsOut) -> @location(0) vec4f {
  let px = pixel_cells();
  let k = disk_intensity(length(in.local) - in.cell.x, px);
  if (k <= 0.0) {
    discard;
  }
  // = cell_disk::nucleus.
  let nucleus = clamp(0.5 - (length(in.local) - NUCLEUS * in.cell.x) / max(px, 1e-6), 0.0, 1.0);
  return vec4f(k, k * nucleus, k * in.cell.y / 3.0, k);
}
