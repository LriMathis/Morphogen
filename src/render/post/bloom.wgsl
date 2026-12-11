// Bloom : descente 13 taps (seuil doux à la première), remontée en tente 3x3 additive (mélange One + One).
// `info` : taille de la cible (xy) et taille d'un texel de la source (zw), écrite au redimensionnement.

@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> info: vec4f;

fn tap(uv: vec2f, dx: f32, dy: f32) -> vec3f {
  return textureSampleLevel(src, samp, uv + vec2f(dx, dy) * info.zw, 0.0).rgb;
}

// Poids = DOWN13_WEIGHTS d'optics.rs (centre, coins, côtés, internes).
fn down13(uv: vec2f) -> vec3f {
  let a = tap(uv, -2.0, -2.0); let b = tap(uv, 0.0, -2.0); let c = tap(uv, 2.0, -2.0);
  let d = tap(uv, -2.0, 0.0);  let e = tap(uv, 0.0, 0.0);  let f = tap(uv, 2.0, 0.0);
  let g = tap(uv, -2.0, 2.0);  let h = tap(uv, 0.0, 2.0);  let i = tap(uv, 2.0, 2.0);
  let j = tap(uv, -1.0, -1.0); let k = tap(uv, 1.0, -1.0);
  let l = tap(uv, -1.0, 1.0);  let m = tap(uv, 1.0, 1.0);
  return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

// = threshold_factor d'optics.rs
fn threshold_factor(x: f32) -> f32 {
  let knee = min(world.bloom_knee, world.bloom_threshold);
  var soft = clamp(x - world.bloom_threshold + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-5);
  return max(soft, x - world.bloom_threshold) / max(x, 1e-5);
}

@fragment
fn fs_prefilter(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = down13(pos.xy / info.xy);
  let bright = max(c.r, max(c.g, c.b));
  return vec4f(c * threshold_factor(bright), 1.0);
}

@fragment
fn fs_down(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(down13(pos.xy / info.xy), 1.0);
}

// Poids = TENT_WEIGHTS d'optics.rs (centre 4, côtés 2, coins 1, sur 16).
@fragment
fn fs_up(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / info.xy;
  var c = tap(uv, 0.0, 0.0) * 4.0;
  c += (tap(uv, -1.0, 0.0) + tap(uv, 1.0, 0.0) + tap(uv, 0.0, -1.0) + tap(uv, 0.0, 1.0)) * 2.0;
  c += tap(uv, -1.0, -1.0) + tap(uv, 1.0, -1.0) + tap(uv, -1.0, 1.0) + tap(uv, 1.0, 1.0);
  return vec4f(c / 16.0, 1.0);
}
