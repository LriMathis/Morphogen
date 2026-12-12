// Tri des bâtonnets : la liste des bactéries vivantes dans le champ, et le nombre d'instances du dessin
// indirect, écrits par le GPU (règle 5). Dispatch indirect sur `high_water` (arguments de la mise à jour
// des bactéries). Sans ce tri, le dessin lançait 4 sommets par emplacement, visibles ou non.
// `world` (binding 0) vient de world.wgsl.

struct Counters {
  alive: u32,
  free_top: i32,
  divide: u32,
  high_water: u32,
};

struct DrawArgs {
  vertex_count: u32,
  instance_count: atomic<u32>,
  first_vertex: u32,
  first_instance: u32,
};

@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var<storage, read> genes: array<vec4u>;
@group(0) @binding(3) var<storage, read> counters: Counters;
@group(0) @binding(4) var<storage, read_write> visible: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw: DrawArgs;

override SIM_SIZE: f32 = 1024.0;
// Marge du champ = demi-étendue maximale d'un quad (bacillus::extent) : demi-segment maximal, rayon et
// marge d'un pixel (HALF_LEN_MIN + HALF_LEN_GROWTH + RADIUS de bacillus.rs).
const MAX_HALF_EXTENT: f32 = 2.0;

@compute @workgroup_size(1)
fn cull_reset() {
  draw.vertex_count = 4u;
  atomicStore(&draw.instance_count, 0u);
  draw.first_vertex = 0u;
  draw.first_instance = 0u;
}

@compute @workgroup_size(256)
fn cull(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= counters.high_water || genes[i].w == 0u) {
    return;
  }
  let p = state[i].xy / SIM_SIZE;
  let half = 0.5 * vec2f(world.aspect_x, world.aspect_y) / world.view_zoom;
  let pixel = SIM_SIZE / (min(world.screen_w, world.screen_h) * world.view_zoom); // = pixel_cells
  if (any(abs(p - vec2f(world.view_x, world.view_y)) > half + (MAX_HALF_EXTENT + pixel) / SIM_SIZE)) {
    return;
  }
  visible[atomicAdd(&draw.instance_count, 1u)] = i;
}
