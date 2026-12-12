//! Forme d'une cellule de tissu : disque avec membrane et noyau. Référence CPU de `tissue.wgsl` (dessin) ;
//! unités : cellules de simulation.

/// Épaisseur de la membrane, intensité du cytoplasme et surcroît de la membrane.
pub const MEMBRANE: f32 = 0.35;
pub const CYTOPLASM: f32 = 0.55;
pub const RIM_GAIN: f32 = 0.6;
/// Rayon du noyau, en fraction du rayon de la cellule.
pub const NUCLEUS: f32 = 0.4;

/// Distance signée (négative dedans) au disque de rayon `radius`, `local` relatif au centre.
pub fn sdf(local: [f32; 2], radius: f32) -> f32 {
    let _ = (local, radius);
    0.0
}

/// Intensité du corps de la cellule à la distance `d` : couverture lissée sur un pixel, cytoplasme, membrane
/// plus dense (comme `bacillus::intensity`, avec une membrane plus épaisse).
pub fn intensity(d: f32, pixel: f32) -> f32 {
    let _ = (d, pixel);
    0.0
}

/// Couverture du noyau (0 à 1), lissée sur un pixel.
pub fn nucleus(local: [f32; 2], radius: f32, pixel: f32) -> f32 {
    let _ = (local, radius, pixel);
    0.0
}

// Reproduit dans `vs_tissue` ; ici, vérifié par `cargo test` seulement.
#[cfg_attr(not(test), allow(dead_code))]
/// Demi-côté du quad qui couvre la cellule avec une marge d'un pixel.
pub fn extent(radius: f32, pixel: f32) -> f32 {
    let _ = (radius, pixel);
    0.0
}

/// Texel écrit dans la texture des tissus (mélange additif) : r = intensité du corps, g = intensité x noyau,
/// b = intensité x code du type (type / 3), que la composition redivise par r.
pub fn texel(local: [f32; 2], radius: f32, kind: u32, pixel: f32) -> [f32; 3] {
    let _ = (local, radius, kind, pixel);
    [0.0; 3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disque_distance_signee() {
        assert!((sdf([0.0, 0.0], 2.0) + 2.0).abs() < 1e-6);
        assert!(sdf([2.0, 0.0], 2.0).abs() < 1e-6);
        assert!((sdf([3.0, 4.0], 2.0) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn corps_nul_dehors_membrane_plus_dense() {
        let px = 0.2;
        assert_eq!(intensity(1.0, px), 0.0);
        assert!((intensity(-1.5, px) - CYTOPLASM).abs() < 1e-6);
        assert!(intensity(-0.1, px) > intensity(-1.5, px));
        assert!(intensity(0.0, px) > 0.0 && intensity(0.0, px) < CYTOPLASM + RIM_GAIN);
        for i in -40..=40 {
            let v = intensity(i as f32 * 0.05, px);
            assert!((0.0..=CYTOPLASM + RIM_GAIN).contains(&v));
        }
    }

    #[test]
    fn noyau_au_centre_seulement() {
        let px = 0.1;
        assert!((nucleus([0.0, 0.0], 2.5, px) - 1.0).abs() < 1e-6);
        assert_eq!(nucleus([2.0, 0.0], 2.5, px), 0.0);
        let edge = nucleus([NUCLEUS * 2.5, 0.0], 2.5, px);
        assert!(edge > 0.0 && edge < 1.0, "{edge}");
    }

    #[test]
    fn texel_porte_le_type_et_le_quad_couvre_la_cellule() {
        let px = 0.15;
        let t = texel([0.3, 0.2], 2.5, 3, px);
        let k = intensity(sdf([0.3, 0.2], 2.5), px);
        assert!((t[0] - k).abs() < 1e-6 && (t[2] / t[0] - 1.0).abs() < 1e-6);
        assert!((texel([0.3, 0.2], 2.5, 0, px)[2]).abs() < 1e-6);
        let e = extent(2.5, px);
        for i in -50..=50 {
            for j in -50..=50 {
                let p = [i as f32 * 0.06, j as f32 * 0.06];
                if texel(p, 2.5, 1, px)[0] > 0.0 {
                    assert!(p[0].abs() <= e && p[1].abs() <= e, "{p:?}");
                }
            }
        }
    }
}
