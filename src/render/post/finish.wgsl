// Finition : reproduit `finish` et `vignette` d'optics.rs. Écrit la surface (8 bits, encodage sRGB manuel).

@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

fn srgb_encode(v: vec3f) -> vec3f {
  let x = clamp(v, vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3f(0.0031308));
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = textureLoad(scene, vec2i(pos.xy), 0).rgb;
  if (world.mode == 4u) {
    return vec4f(srgb_encode(c), 1.0); // brut : ni bloom, ni tonemapping, ni oculaire
  }
  let screen = vec2f(world.screen_w, world.screen_h);
  let glow = textureSampleLevel(bloom, samp, pos.xy / screen, 0.0).rgb;
  let radius = 0.5 * min(screen.x, screen.y);
  let r = length(pos.xy - 0.5 * screen) / radius;
  let vig = 1.0 - smooth_step(1.0 - max(world.vignette, 1e-3), 1.0, r);
  let mapped = aces((c + glow * world.bloom_intensity) * world.exposure) * vig;
  return vec4f(srgb_encode(mapped), 1.0);
}
