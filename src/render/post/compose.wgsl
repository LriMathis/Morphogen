// Composition HDR : reproduit `compose` de src/render/post/optics.rs. Écrit une texture rgba16float.

@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> trail: array<f32>;
@group(0) @binding(4) var<storage, read> bact_color: array<u32>; // 3 par cellule, virgule fixe
@group(0) @binding(5) var bacilli: texture_2d<f32>; // bactéries en bâtonnets (bacilli.wgsl), à l'écran
@group(0) @binding(6) var clamp_samp: sampler;
@group(0) @binding(7) var density_map: texture_2d<f32>; // density.wgsl : r = B + traces, g = bactéries
@group(0) @binding(8) var nearest_samp: sampler; // non filtrant, Repeat : pour textureGather
@group(0) @binding(9) var tissue: texture_2d<f32>; // cellules de tissu (tissue_draw.wgsl), à l'écran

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
const TISSUE_EOSIN = array<f32, 4>(0.8, 1.4, 1.0, 2.0);
const TISSUE_HEMA = 3.0;
const TISSUE_DENSITY = 0.18;
const TISSUE_NUCLEUS_DENSITY = 0.09;
const TISSUE_COLOR = array<vec3f, 4>(
  vec3f(0.85, 0.85, 0.85),
  vec3f(0.25, 1.0, 0.45),
  vec3f(1.0, 0.75, 0.2),
  vec3f(1.0, 0.25, 0.65),
);
const FLUO_TISSUE = 0.5;
const FLUO_NUCLEUS = 0.8;

// Texel des tissus sous un point de la boîte (`Sample::tissue`).
fn tissue_at(suv: vec2f) -> vec3f {
  return textureSampleLevel(tissue, clamp_samp, box_to_view(suv), 0.0).rgb;
}

// = optics::tissue_kind.
fn tissue_kind(t: vec3f) -> u32 {
  return u32(clamp(round(t.z * 3.0 / max(t.x, 1e-6)), 0.0, 3.0));
}

// = optics::tissue_density.
fn tissue_density(t: vec3f) -> f32 {
  return t.x * TISSUE_DENSITY + t.y * TISSUE_NUCLEUS_DENSITY;
}

fn cell_index(c: vec2i, size: i32) -> u32 {
  let w = ((c % size) + size) % size; // repli torique, comme l'adressage Repeat de l'échantillonneur
  return u32(w.y * size + w.x);
}

fn trail_cell(c: vec2i, size: i32) -> f32 {
  return trail[cell_index(c, size)];
}

fn bact_cell(c: vec2i, size: i32) -> vec3f {
  let base = cell_index(c, size) * 3u;
  return vec3f(f32(bact_color[base]), f32(bact_color[base + 1u]), f32(bact_color[base + 2u])) / COLOR_SCALE;
}

// Interpolation bilinéaire, comme l'échantillonnage du milieu : grossie, une cellule couvre plusieurs
// pixels et ne fait pas de gros carrés. Au centre d'une cellule (self-test), la valeur est exacte.
fn trail_at(uv: vec2f) -> f32 {
  let size = i32(textureDimensions(state).x);
  let p = uv * f32(size) - 0.5;
  let c = vec2i(floor(p));
  let f = p - floor(p);
  let top = mix(trail_cell(c, size), trail_cell(c + vec2i(1, 0), size), f.x);
  let bottom = mix(trail_cell(c + vec2i(0, 1), size), trail_cell(c + vec2i(1, 1), size), f.x);
  return mix(top, bottom, f.y);
}

// Carte de couleur des bactéries par cellule, en unités de bactérie (`Sample::bact`).
fn bact_map(uv: vec2f) -> vec3f {
  let size = i32(textureDimensions(state).x);
  let p = uv * f32(size) - 0.5;
  let c = vec2i(floor(p));
  let f = p - floor(p);
  let top = mix(bact_cell(c, size), bact_cell(c + vec2i(1, 0), size), f.x);
  let bottom = mix(bact_cell(c + vec2i(0, 1), size), bact_cell(c + vec2i(1, 1), size), f.x);
  return mix(top, bottom, f.y);
}

// Part des bâtonnets dans le rendu des bactéries : 0 jusqu'à la moitié de `bacilli_zoom`, 1 au-delà.
fn bacilli_fade() -> f32 {
  return smooth_step(0.5 * world.bacilli_zoom, world.bacilli_zoom, world.view_zoom);
}

// Position dans la boîte vers coordonnées d'écran (0 à 1) : inverse de la vue (`ui::view`).
fn box_to_view(suv: vec2f) -> vec2f {
  return (suv - vec2f(world.view_x, world.view_y)) * world.view_zoom / vec2f(world.aspect_x, world.aspect_y) + 0.5;
}

// Bactéries sous `uv` : carte par cellule, bâtonnets, ou fondu des deux.
fn bact_at(uv: vec2f) -> vec3f {
  let fade = bacilli_fade();
  var c = vec3f(0.0);
  if (fade < 1.0) {
    c = bact_map(uv) * (1.0 - fade);
  }
  if (fade > 0.0) {
    c += textureSampleLevel(bacilli, clamp_samp, box_to_view(uv), 0.0).rgb * fade;
  }
  return c;
}

fn amount(c: vec3f) -> f32 {
  return max(c.r, max(c.g, c.b));
}

// Carte de densité en bilinéaire, canal `channel` : un `textureGather` donne les 4 texels voisins. Le point
// de lecture est le coin commun des 4 texels, loin de toute ambiguïté d'arrondi ; les poids sont calculés
// ici, exacts au centre d'une cellule (poids 0 ou 1, comme la référence CPU).
fn density_map_at(uv: vec2f, full: bool) -> f32 {
  let size = f32(textureDimensions(density_map).x);
  let p = uv * size - 0.5;
  let i = floor(p);
  let f = p - i;
  let corner = (i + 1.0) / size;
  // Composantes de textureGather : w = (i, j), z = (i + 1, j), x = (i, j + 1), y = (i + 1, j + 1).
  var t: vec4f;
  if (full) {
    t = textureGather(0, density_map, nearest_samp, corner);
  } else {
    t = textureGather(1, density_map, nearest_samp, corner);
  }
  return mix(mix(t.w, t.z, f.x), mix(t.x, t.y, f.x), f.y);
}

// Fond noir : densité de la carte (pas d'une cellule) et des bâtonnets (pas fin), séparément.
fn map_density_at(uv: vec2f, fade: f32) -> f32 {
  if (fade <= 0.0) {
    return density_map_at(uv, true);
  }
  if (fade >= 1.0) {
    return density_map_at(uv, false);
  }
  return mix(density_map_at(uv, true), density_map_at(uv, false), fade);
}

fn rods_density_at(uv: vec2f) -> f32 {
  return amount(textureSampleLevel(bacilli, clamp_samp, box_to_view(uv), 0.0).rgb) * BACT_DENSITY;
}

// Pas du gradient des bâtonnets, en unités de boîte : 0,15 cellule (l'épaisseur d'une membrane), au moins
// un pixel. Au pas d'une cellule, un bâtonnet large d'une cellule donnerait deux silhouettes décalées.
const ROD_EDGE_CELLS: f32 = 0.15;
fn rod_step() -> f32 {
  let pixel = world.aspect_x / (world.view_zoom * world.screen_w);
  return max(pixel, ROD_EDGE_CELLS / f32(textureDimensions(state).x));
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
  // Vue (`ui::view::screen_to_box`) : à la vue entière, (uv - 0.5) x aspect + 0.5 comme optics.rs.
  let suv = (uv - 0.5) * vec2f(world.aspect_x, world.aspect_y) / world.view_zoom
    + vec2f(world.view_x, world.view_y);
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
  let tis = tissue_at(suv);
  let kind = tissue_kind(tis);
  var color: vec3f;
  switch world.mode {
    case 0u: { // fond clair
      let bact_od = BACT_OD * (1.3 * amount(bact) - bact);
      let od = (EPS_H * (b * H_SCALE) + EPS_E * (t * w)) + bact_od;
      color = LIGHT * exp(-(od + (EPS_E * (tis.x * TISSUE_EOSIN[kind]) + EPS_H * (tis.y * TISSUE_HEMA))));
    }
    case 1u: { // contraste de phase
      var sum = 0.0;
      for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
          // Voisins : bactéries de la carte par cellule, même au fort zoom. Le halo de phase est un effet
          // basse fréquence ; le centre garde les bâtonnets nets. Une seule lecture par voisin.
          sum += density_map_at(suv + vec2f(f32(dx), f32(dy)) * texel, true);
        }
      }
      let shift = PHASE_K * (sum / 25.0 - ((b + t * w + amount(bact) * BACT_DENSITY) + tissue_density(tis)));
      color = max(PHASE_GRAY + shift, vec3f(0.0));
    }
    case 2u: { // fond noir
      // Même formule que optics.rs ; les bâtonnets, s'ils sont visibles, au pas fin (`rod_step`).
      let fade = bacilli_fade();
      var gx = (map_density_at(suv + vec2f(texel, 0.0), fade) - map_density_at(suv - vec2f(texel, 0.0), fade)) * 0.5;
      var gy = (map_density_at(suv + vec2f(0.0, texel), fade) - map_density_at(suv - vec2f(0.0, texel), fade)) * 0.5;
      let h = rod_step();
      if (fade > 0.0) {
        gx += fade * (rods_density_at(suv + vec2f(h, 0.0)) - rods_density_at(suv - vec2f(h, 0.0))) * 0.5;
        gy += fade * (rods_density_at(suv + vec2f(0.0, h)) - rods_density_at(suv - vec2f(0.0, h))) * 0.5;
      }
      // Tissus au même pas fin que les bâtonnets (`Sample::tissue_grad`).
      gx += (tissue_density(tissue_at(suv + vec2f(h, 0.0))) - tissue_density(tissue_at(suv - vec2f(h, 0.0)))) * 0.5;
      gy += (tissue_density(tissue_at(suv + vec2f(0.0, h))) - tissue_density(tissue_at(suv - vec2f(0.0, h)))) * 0.5;
      color = DARK_COLOR * (sqrt(gx * gx + gy * gy) * DARK_K);
    }
    case 3u: { // fluorescence
      let m = world.fluo_mask;
      let dapi = DAPI_COLOR * (b * FLUO_B * select(0.0, 1.0, (m & 1u) != 0u));
      let gfp = GFP_COLOR * (t * w * select(0.0, 1.0, (m & 2u) != 0u));
      let rfp = RFP_COLOR * (max(1.0 - a, 0.0) * FLUO_A * select(0.0, 1.0, (m & 4u) != 0u));
      let fluo_bact = bact * (FLUO_BACT * select(0.0, 1.0, (m & 8u) != 0u));
      let nuclei = DAPI_COLOR * (tis.y * FLUO_NUCLEUS * select(0.0, 1.0, (m & 1u) != 0u));
      let cells = TISSUE_COLOR[kind] * (tis.x * FLUO_TISSUE * select(0.0, 1.0, (m & 16u) != 0u));
      color = (((dapi + gfp) + rfp) + fluo_bact) + (nuclei + cells);
    }
    default: { // brut
      let glow = 1.0 - exp(-w * t);
      color = (palette(clamp(b * 3.0, 0.0, 1.0)) + vec3f(1.0, 0.62, 0.22) * glow)
        + (bact + TISSUE_COLOR[kind] * (tis.x * FLUO_TISSUE));
    }
  }
  return vec4f(min(color, vec3f(60000.0)), 1.0); // = HDR_MAX d'optics.rs
}
