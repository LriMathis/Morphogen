//! `WorldParams` : le seul uniform de la simulation (règle du CLAUDE.md), réécrit au plus une fois par frame.
//! Toutes les passes l'incluent par `world.wgsl`, préfixé à leur source au démarrage.

/// Source WGSL de la structure, à préfixer aux shaders qui lisent `world`.
pub const WORLD_WGSL: &str = include_str!("world.wgsl");

/// Pinceau : dépose du morphogène B ou ensemence des agents.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BrushMode {
    #[default]
    Morphogen = 0,
    Agents = 1,
}

/// Miroir de `struct World` (world.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldParams {
    // milieu
    pub f: f32,
    pub k: f32,
    pub da: f32,
    pub db: f32,
    pub dt: f32,
    pub brush_x: f32,
    pub brush_y: f32,
    pub brush_radius: f32,
    pub brush_active: u32,
    pub brush_mode: u32,
    pub seed: u32,
    pub init_mode: u32,
    // Physarum
    pub sensor_angle: f32,
    pub sensor_dist: f32,
    pub turn_angle: f32,
    pub step_len: f32,
    pub deposit: f32,
    pub decay: f32,
    /// Poids du morphogène B dans le champ perçu par les agents.
    pub coupling: f32,
    /// Apport des traces au morphogène B (couplage inverse, 0 par défaut).
    pub trail_feed: f32,
    pub agent_count: u32,
    pub seed_offset: u32,
    pub seed_count: u32,
    pub agents_on: u32,
    // affichage
    pub aspect_x: f32,
    pub aspect_y: f32,
    pub trail_gain: f32,
    pub _pad: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_structure_rust_a_la_taille_de_la_structure_wgsl() {
        // Un champ de 4 octets par ligne « nom: type, » dans le bloc `struct World`.
        let body = WORLD_WGSL
            .split("struct World {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("struct World introuvable");
        let fields = body
            .lines()
            .map(str::trim)
            .filter(|l| l.ends_with("f32,") || l.ends_with("u32,"))
            .count();
        assert_eq!(fields * 4, std::mem::size_of::<WorldParams>());
    }

    #[test]
    fn taille_multiple_de_16_octets() {
        let size = std::mem::size_of::<WorldParams>();
        assert!(size >= 16 && size.is_multiple_of(16), "{size}");
    }
}
