// Affichage du milieu : triangle plein écran, carré de simulation centré (mode « contain »), palette sur B.

struct View {
  aspect: vec2f, // facteur qui ramène les UV écran dans le carré de simulation
  _pad: vec2f,
};

@group(0) @binding(0) var state: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> view: View;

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
  let suv = (in.uv - 0.5) * view.aspect + 0.5;
  let s = textureSampleLevel(state, samp, suv, 0.0).zw; // morphogènes A, B
  let inside = all(suv >= vec2f(0.0)) && all(suv <= vec2f(1.0));
  let color = palette(clamp(s.y * 3.0, 0.0, 1.0));
  return vec4f(select(vec3f(0.01, 0.012, 0.016), color, inside), 1.0);
}
