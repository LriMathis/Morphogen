// Composition HDR : reproduit `compose` de src/render/post/optics.rs. Écrit une texture rgba16float.

@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> trail: array<f32>;
@group(0) @binding(4) var<storage, read> bact_color: array<u32>; // 3 par cellule, virgule fixe

// Constantes d'optics.rs.
const LIGHT = vec3f(1.0, 0.97, 0.92);
const EPS_H = vec3f(0.65, 0.70, 0.29);
const EPS_E = vec3f(0.07, 0.99, 0.11);
const H_SCALE = 6.0;
const PHASE_GRAY = vec3f(0.52, 0.53, 0.52);
const PHASE_K = 3.0;
const DARK_COLOR = vec3f(0.75, 0.85, 1.0);
const DARK_K = 8.0;
const DAPI_COLOR = vec3f(0.25, 0.45, 1.0);
const GFP_COLOR = vec3f(0.3, 1.0, 0.35);
const RFP_COLOR = vec3f(1.0, 0.25, 0.2);
const FLUO_B = 4.0;
const FLUO_A = 2.0;
const BACT_OD = 1.5;
const BACT_DENSITY = 0.3;
const FLUO_BACT = 0.6;
const COLOR_SCALE = 256.0;

// Traces : plus proche cellule, repli torique comme l'adressage Repeat de l'échantillonneur.
fn trail_at(uv: vec2f) -> f32 {
  let size = i32(textureDimensions(state).x);
  let c = ((vec2i(floor(uv * f32(size))) % size) + size) % size;
  return trail[u32(c.y * size + c.x)];
}

// Couleur cumulée des bactéries de la cellule, en unités de bactérie (`Sample::bact`).
fn bact_at(uv: vec2f) -> vec3f {
  let size = i32(textureDimensions(state).x);
  let c = ((vec2i(floor(uv * f32(size))) % size) + size) % size;
  let base = u32(c.y * size + c.x) * 3u;
  return vec3f(f32(bact_color[base]), f32(bact_color[base + 1u]), f32(bact_color[base + 2u])) / COLOR_SCALE;
}

fn amount(c: vec3f) -> f32 {
  return max(c.r, max(c.g, c.b));
}

fn density_at(uv: vec2f) -> f32 {
  return textureSampleLevel(state, samp, uv, 0.0).w + trail_at(uv) * world.trail_weight
    + amount(bact_at(uv)) * BACT_DENSITY;
}

fn palette(t: f32) -> vec3f {
  let deep = vec3f(0.02, 0.03, 0.06);
  let teal = vec3f(0.05, 0.45, 0.50);
  let pale = vec3f(0.95, 0.92, 0.70);
  return mix(mix(deep, teal, smooth_step(0.0, 0.5, t)), pale, smooth_step(0.5, 1.0, t));
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / vec2f(world.screen_w, world.screen_h);
  let suv = (uv - 0.5) * vec2f(world.aspect_x, world.aspect_y) + 0.5;
  if (any(suv < vec2f(0.0)) || any(suv > vec2f(1.0))) {
    return vec4f(0.0, 0.0, 0.0, 1.0); // hors de la boîte : noir de l'oculaire
  }
  let texel = 1.0 / f32(textureDimensions(state).x);
  let s = textureSampleLevel(state, samp, suv, 0.0);
  let a = s.z;
  let b = s.w;
  let t = trail_at(suv);
  let w = world.trail_weight;
  let bact = bact_at(suv);
  var color: vec3f;
  switch world.mode {
    case 0u: { // fond clair
      let bact_od = BACT_OD * (1.3 * amount(bact) - bact);
      color = LIGHT * exp(-((EPS_H * (b * H_SCALE) + EPS_E * (t * w)) + bact_od));
    }
    case 1u: { // contraste de phase
      var sum = 0.0;
      for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
          sum += density_at(suv + vec2f(f32(dx), f32(dy)) * texel);
        }
      }
      let shift = PHASE_K * (sum / 25.0 - (b + t * w + amount(bact) * BACT_DENSITY));
      color = max(PHASE_GRAY + shift, vec3f(0.0));
    }
    case 2u: { // fond noir
      let gx = (density_at(suv + vec2f(texel, 0.0)) - density_at(suv - vec2f(texel, 0.0))) * 0.5;
      let gy = (density_at(suv + vec2f(0.0, texel)) - density_at(suv - vec2f(0.0, texel))) * 0.5;
      color = DARK_COLOR * (sqrt(gx * gx + gy * gy) * DARK_K);
    }
    case 3u: { // fluorescence
      let m = world.fluo_mask;
      let dapi = DAPI_COLOR * (b * FLUO_B * select(0.0, 1.0, (m & 1u) != 0u));
      let gfp = GFP_COLOR * (t * w * select(0.0, 1.0, (m & 2u) != 0u));
      let rfp = RFP_COLOR * (max(1.0 - a, 0.0) * FLUO_A * select(0.0, 1.0, (m & 4u) != 0u));
      let fluo_bact = bact * (FLUO_BACT * select(0.0, 1.0, (m & 8u) != 0u));
      color = ((dapi + gfp) + rfp) + fluo_bact;
    }
    default: { // brut
      let glow = 1.0 - exp(-w * t);
      color = (palette(clamp(b * 3.0, 0.0, 1.0)) + vec3f(1.0, 0.62, 0.22) * glow) + bact;
    }
  }
  return vec4f(min(color, vec3f(60000.0)), 1.0); // = HDR_MAX d'optics.rs
}
