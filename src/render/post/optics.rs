//! Référence CPU du microscope : `compose.wgsl`, `bloom.wgsl` et `finish.wgsl` reproduisent ces calculs.
//! Couleurs en RGB linéaire, HDR (valeurs > 1 permises) jusqu'au tonemapping.

pub type Rgb = [f32; 3];

/// Modes d'observation : touches 1 à 4 ; `RAW` contourne le post-traitement (débogage).
pub const BRIGHTFIELD: u32 = 0;
pub const PHASE: u32 = 1;
pub const DARKFIELD: u32 = 2;
pub const FLUORESCENCE: u32 = 3;
pub const RAW: u32 = 4;

/// Canaux de fluorescence (bits de `fluo_mask`).
pub const DAPI: u32 = 1;
pub const GFP: u32 = 2;
pub const RFP: u32 = 4;

/// Valeurs d'une cellule de simulation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub a: f32,
    pub b: f32,
    pub trail: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub mode: u32,
    pub fluo_mask: u32,
    /// Poids des traces dans la densité et la fluorescence GFP.
    pub trail_weight: f32,
}

/// Tonemapping ACES, approximation de Narkowicz (2015), borné dans [0, 1].
pub fn aces(_x: f32) -> f32 {
    0.0
}

/// Courbe sRGB exacte (linéaire vers affichage).
pub fn srgb_encode(_x: f32) -> f32 {
    0.0
}

/// Seuil doux du bloom (Karis) sur une luminance : 0 sous `threshold − knee`, `x − threshold` au-dessus
/// de `threshold + knee`, raccord quadratique entre les deux.
pub fn soft_threshold(_x: f32, _threshold: f32, _knee: f32) -> f32 {
    -1.0
}

/// Transmission de Beer-Lambert pour une densité optique par canal.
pub fn beer_lambert(_od: Rgb) -> Rgb {
    [0.0; 3]
}

/// Vignettage de l'oculaire : `r` = distance au centre rapportée au rayon de l'oculaire, `soft` = largeur du bord.
pub fn vignette(_r: f32, _soft: f32) -> f32 {
    0.0
}

pub fn density(s: Sample, trail_weight: f32) -> f32 {
    s.b + s.trail * trail_weight
}

/// Couleur HDR d'un point du carré de simulation. `d_at(dx, dy)` donne la densité de la cellule voisine.
pub fn compose(_look: &Look, _center: Sample, _d_at: impl Fn(i32, i32) -> f32) -> Rgb {
    [0.0; 3]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(mode: u32) -> Look {
        Look {
            mode,
            fluo_mask: DAPI | GFP | RFP,
            trail_weight: 0.02,
        }
    }

    const EMPTY: Sample = Sample {
        a: 1.0,
        b: 0.0,
        trail: 0.0,
    };

    #[test]
    fn aces_nul_monotone_borne_et_valeur_de_reference() {
        assert_eq!(aces(0.0), 0.0);
        assert!((aces(1.0) - 2.54 / 3.16).abs() < 1e-5, "{}", aces(1.0));
        let mut prev = 0.0;
        for i in 1..2000 {
            let y = aces(i as f32 * 0.01);
            assert!(y >= prev && y <= 1.0, "{i} {y}");
            prev = y;
        }
        assert_eq!(aces(1e6), 1.0);
    }

    #[test]
    fn srgb_extremites_et_jonction() {
        assert_eq!(srgb_encode(0.0), 0.0);
        assert!((srgb_encode(1.0) - 1.0).abs() < 1e-6);
        let j = 0.003_130_8;
        let linear = 12.92 * j;
        assert!((srgb_encode(j) - linear).abs() < 1e-5);
        assert!((srgb_encode(j * 1.0001) - linear).abs() < 1e-4); // continu à la jonction
        assert!((srgb_encode(0.5) - 0.735_357).abs() < 1e-4);
    }

    #[test]
    fn seuil_doux_zero_lineaire_et_continu() {
        let (t, k) = (1.0, 0.5);
        assert_eq!(soft_threshold(0.4, t, k), 0.0);
        assert!((soft_threshold(3.0, t, k) - 2.0).abs() < 1e-5);
        let below = soft_threshold(t + k - 1e-4, t, k);
        let above = soft_threshold(t + k + 1e-4, t, k);
        assert!((below - above).abs() < 1e-3, "{below} {above}");
        assert!(soft_threshold(t, t, k) > 0.0);
    }

    #[test]
    fn beer_lambert_transparent_decroissant_et_multiplicatif() {
        assert_eq!(beer_lambert([0.0; 3]), [1.0; 3]);
        assert!(beer_lambert([2.0; 3])[0] < beer_lambert([1.0; 3])[0]);
        let two = beer_lambert([0.3, 0.5, 0.7]);
        let one = beer_lambert([0.1, 0.2, 0.3]);
        let other = beer_lambert([0.2, 0.3, 0.4]);
        for c in 0..3 {
            assert!((two[c] - one[c] * other[c]).abs() < 1e-6);
        }
    }

    #[test]
    fn fond_clair_vide_est_blanc_et_absorbe_la_matiere() {
        let empty = compose(&look(BRIGHTFIELD), EMPTY, |_, _| 0.0);
        assert!(empty.iter().all(|c| *c > 0.85), "{empty:?}");
        let stained = compose(
            &look(BRIGHTFIELD),
            Sample { b: 0.3, ..EMPTY },
            |_, _| 0.3,
        );
        assert!(stained.iter().zip(&empty).all(|(s, e)| s < e), "{stained:?}");
    }

    #[test]
    fn contraste_de_phase_uniforme_donne_le_gris_de_fond() {
        let flat = compose(&look(PHASE), Sample { b: 0.3, ..EMPTY }, |_, _| 0.3);
        let empty = compose(&look(PHASE), EMPTY, |_, _| 0.0);
        assert_eq!(flat, empty);
        assert!(flat.iter().all(|c| *c > 0.3 && *c < 0.7), "{flat:?}");
        // Objet dense au centre : sombre ; bord extérieur (voisins denses) : halo clair.
        let center = compose(&look(PHASE), Sample { b: 0.4, ..EMPTY }, |dx, dy| {
            if dx == 0 && dy == 0 { 0.4 } else { 0.0 }
        });
        let halo = compose(&look(PHASE), EMPTY, |dx, _| if dx > 0 { 0.4 } else { 0.0 });
        assert!(center[1] < flat[1] && halo[1] > flat[1], "{center:?} {halo:?}");
    }

    #[test]
    fn fond_noir_uniforme_est_noir_et_les_bords_eclairent() {
        let flat = compose(&look(DARKFIELD), Sample { b: 0.3, ..EMPTY }, |_, _| 0.3);
        assert_eq!(flat, [0.0; 3]);
        let edge = compose(&look(DARKFIELD), EMPTY, |dx, _| if dx > 0 { 0.4 } else { 0.0 });
        assert!(edge.iter().all(|c| *c > 0.0), "{edge:?}");
    }

    #[test]
    fn fluorescence_additive_et_canaux_desactivables() {
        let s = Sample {
            a: 0.5,
            b: 0.3,
            trail: 40.0,
        };
        let with = |mask| {
            compose(
                &Look {
                    fluo_mask: mask,
                    ..look(FLUORESCENCE)
                },
                s,
                |_, _| 0.0,
            )
        };
        assert_eq!(with(0), [0.0; 3]);
        let sum = with(DAPI | GFP | RFP);
        let parts = [with(DAPI), with(GFP), with(RFP)];
        for c in 0..3 {
            let added: f32 = parts.iter().map(|p| p[c]).sum();
            assert!((sum[c] - added).abs() < 1e-5);
        }
        assert!(with(DAPI)[2] > with(DAPI)[0]); // DAPI bleu
        assert!(with(GFP)[1] > with(GFP)[0]); // GFP vert
        assert!(with(RFP)[0] > with(RFP)[2]); // RFP rouge
    }

    #[test]
    fn vignette_centre_bord_et_monotone() {
        assert_eq!(vignette(0.0, 0.1), 1.0);
        assert_eq!(vignette(1.0, 0.1), 0.0);
        assert_eq!(vignette(1.5, 0.1), 0.0);
        let mut prev = 1.0;
        for i in 0..=100 {
            let v = vignette(i as f32 * 0.01, 0.3);
            assert!(v <= prev, "{i}");
            prev = v;
        }
        assert_eq!(vignette(1.0, 0.0), 0.0); // bord dur sans division par zéro
    }
}
