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
    pub _todo: f32,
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
