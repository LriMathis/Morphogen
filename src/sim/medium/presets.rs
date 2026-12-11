//! Paramètres de référence de Gray-Scott (valeurs du CLAUDE.md, à ne pas modifier sans décision).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub f: f32,
    pub k: f32,
}

pub const MITOSIS: Preset = Preset {
    name: "mitose",
    f: 0.0367,
    k: 0.0649,
};
pub const CORAL: Preset = Preset {
    name: "corail",
    f: 0.0545,
    k: 0.062,
};
pub const SOLITONS: Preset = Preset {
    name: "solitons",
    f: 0.03,
    k: 0.062,
};
pub const PRESETS: [Preset; 3] = [MITOSIS, CORAL, SOLITONS];

pub const DA: f32 = 1.0;
pub const DB: f32 = 0.5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valeurs_exactes_du_cadrage() {
        assert_eq!((MITOSIS.f, MITOSIS.k), (0.0367, 0.0649));
        assert_eq!((CORAL.f, CORAL.k), (0.0545, 0.062));
        assert_eq!((SOLITONS.f, SOLITONS.k), (0.03, 0.062));
        assert_eq!((DA, DB), (1.0, 0.5));
    }
}
