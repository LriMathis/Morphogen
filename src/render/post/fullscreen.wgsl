// Triangle plein écran commun aux passes du microscope. Les fragments utilisent @builtin(position)
// (centre exact du pixel) plutôt qu'une coordonnée interpolée.

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); // (0,0) (2,0) (0,2)
  return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn smooth_step(e0: f32, e1: f32, x: f32) -> f32 {
  let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
