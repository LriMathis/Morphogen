// Densité observée par cellule, une fois par frame, pour les voisinages du contraste de phase et du fond
// noir : r = densité complète (`optics::density`, même ordre d'opérations), g = densité sans les
// bactéries (base des bâtonnets). Texture rgba32float (exacte, comme la référence CPU), lue par `textureGather`.
// `world` (binding 0) vient de world.wgsl.

@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> trail: array<f32>;
@group(0) @binding(3) var<storage, read> bact_color: array<u32>; // 3 par cellule, virgule fixe
@group(0) @binding(4) var density: texture_storage_2d<rgba32float, write>;

const COLOR_SCALE: f32 = 256.0; // = optics::COLOR_SCALE
const BACT_DENSITY: f32 = 0.3;  // = optics::BACT_DENSITY

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(state).x;
  if (gid.x >= size || gid.y >= size) {
    return;
  }
  let i = gid.y * size + gid.x;
  let b = textureLoad(state, vec2i(gid.xy), 0).w;
  let c = vec3f(f32(bact_color[i * 3u]), f32(bact_color[i * 3u + 1u]), f32(bact_color[i * 3u + 2u])) / COLOR_SCALE;
  let amount = max(c.r, max(c.g, c.b)); // = optics::bact_amount
  let base = b + trail[i] * world.trail_weight;
  textureStore(density, vec2i(gid.xy), vec4f(base + amount * BACT_DENSITY, base, 0.0, 0.0));
}
