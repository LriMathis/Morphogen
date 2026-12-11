// Affichage : triangle plein écran, carré de simulation centré (mode « contain »), palette sur B,
// traces de Physarum en lueur additive. `world` (binding 0) vient de world.wgsl.

@group(0) @binding(1) var state: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> trail: array<f32>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); // (0,0) (2,0) (0,2)
  var out: VsOut;
  out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
  out.uv = vec2f(xy.x, 1.0 - xy.y); // origine en haut à gauche, comme le pointeur
  return out;
}

fn palette(t: f32) -> vec3f {
  let deep = vec3f(0.02, 0.03, 0.06);
  let teal = vec3f(0.05, 0.45, 0.50);
  let pale = vec3f(0.95, 0.92, 0.70);
  return mix(mix(deep, teal, smoothstep(0.0, 0.5, t)), pale, smoothstep(0.5, 1.0, t));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
  let suv = (in.uv - 0.5) * vec2f(world.aspect_x, world.aspect_y) + 0.5;
  let inside = all(suv >= vec2f(0.0)) && all(suv <= vec2f(1.0));
  let s = textureSampleLevel(state, samp, suv, 0.0).zw; // morphogènes A, B
  var color = palette(clamp(s.y * 3.0, 0.0, 1.0));

  let size = textureDimensions(state).x;
  let c = min(vec2u(clamp(suv, vec2f(0.0), vec2f(1.0)) * f32(size)), vec2u(size - 1u));
  let t = trail[c.y * size + c.x];
  color += vec3f(1.0, 0.62, 0.22) * (1.0 - exp(-world.trail_gain * t));

  return vec4f(select(vec3f(0.01, 0.012, 0.016), color, inside), 1.0);
}
