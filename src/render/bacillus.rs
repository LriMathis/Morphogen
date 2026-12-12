//! Forme d'une bactérie au fort zoom : un bacille (capsule orientée selon son cap) qui s'allonge vers la
//! division et s'étrangle juste avant. Référence CPU de `bacilli.wgsl` ; unités : cellules de simulation.

pub type Rgb = [f32; 3];

// La forme (rayon, allongement, étranglement) est celle de la physique des bactéries : la répulsion
// (étape 6) utilise exactement la capsule dessinée.
pub use crate::sim::microbes::bacteria::{HALF_LEN_GROWTH, HALF_LEN_MIN, RADIUS, Shape, shape};

// Recopiée dans bacilli_cull.wgsl ; ici, vérifiée par `cargo test` seulement.
#[cfg_attr(not(test), allow(dead_code))]
/// Demi-étendue maximale d'un quad hors marge d'un pixel (marge du tri, `MAX_HALF_EXTENT` de bacilli_cull.wgsl).
pub const MAX_HALF_EXTENT: f32 = HALF_LEN_MIN + HALF_LEN_GROWTH + RADIUS;
/// Rayon restant au milieu à l'étranglement maximal, en fraction du rayon.
pub const PINCH_DEPTH: f32 = 0.9;
/// Largeur de l'étranglement le long de l'axe.
pub const PINCH_WIDTH: f32 = 0.35;
/// Épaisseur de la membrane, intensité du cytoplasme et surcroît de la membrane.
pub const MEMBRANE: f32 = 0.12;
pub const CYTOPLASM: f32 = 0.7;
pub const RIM_GAIN: f32 = 0.6;

/// Point `p` dans le repère du bacille : x le long de l'axe (cap `angle`), y en travers.
pub fn to_local(p: [f32; 2], center: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    let d = [p[0] - center[0], p[1] - center[1]];
    [d[0] * c + d[1] * s, -d[0] * s + d[1] * c]
}

/// Distance signée (négative dedans) au bacille, dans son repère.
/// L'étranglement n'est pas une distance exacte (il épaissit la distance près du milieu), ce qui suffit à
/// la couverture d'un pixel.
pub fn sdf(local: [f32; 2], s: &Shape) -> f32 {
    let x = local[0].abs() - s.half_len;
    let along = x.max(0.0);
    let capsule = (along * along + local[1] * local[1]).sqrt() - s.radius;
    let w = local[0] / PINCH_WIDTH;
    capsule + s.pinch * PINCH_DEPTH * s.radius * (-w * w).exp()
}

// Reproduit dans `vs_bacilli` ; ici, vérifié par `cargo test` seulement.
#[cfg_attr(not(test), allow(dead_code))]
/// Demi-étendue du quad qui couvre le bacille avec une marge d'un pixel (`pixel` en cellules).
pub fn extent(s: &Shape, pixel: f32) -> [f32; 2] {
    [s.half_len + s.radius + pixel, s.radius + pixel]
}

/// Intensité d'un pixel à la distance `d` : couverture lissée sur un pixel, cytoplasme, membrane plus dense.
pub fn intensity(d: f32, pixel: f32) -> f32 {
    let coverage = (0.5 - d / pixel.max(1e-6)).clamp(0.0, 1.0);
    if coverage <= 0.0 {
        return 0.0;
    }
    let rim = 1.0 - smoothstep(0.0, MEMBRANE, -d);
    coverage * (CYTOPLASM + RIM_GAIN * rim)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Teinte de lignée (= `hue_rgb` de bacteria.wgsl) : saturée à 90 %.
pub fn hue_rgb(h: f32) -> Rgb {
    [5.0f32, 3.0, 1.0].map(|n| {
        let k = (n + h * 6.0) % 6.0;
        1.0 - 0.9 * k.min(4.0 - k).clamp(0.0, 1.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nouveau_ne_court_et_bacille_pret_a_se_diviser_long() {
        let born = shape(0.3, 1.0);
        assert_eq!(born.half_len, HALF_LEN_MIN);
        assert_eq!(born.radius, RADIUS);
        assert_eq!(born.pinch, 0.0);
        let ready = shape(1.0, 1.0);
        assert_eq!(ready.half_len, HALF_LEN_MIN + HALF_LEN_GROWTH);
        assert_eq!(ready.pinch, 1.0);
        // Au-delà du seuil (la division a lieu au tick suivant) : rien ne dépasse.
        assert_eq!(shape(5.0, 1.0), ready);
        // Le seuil compte : la même énergie est plus avancée pour un seuil plus bas.
        assert!(shape(0.6, 0.8).half_len > shape(0.6, 1.6).half_len);
    }

    #[test]
    fn allongement_monotone() {
        let mut last = 0.0;
        for i in 0..=20 {
            let h = shape(i as f32 / 20.0, 1.0).half_len;
            assert!(h >= last);
            last = h;
        }
    }

    #[test]
    fn capsule_sans_etranglement() {
        let s = Shape {
            half_len: 1.0,
            radius: 0.5,
            pinch: 0.0,
        };
        assert!((sdf([0.0, 0.0], &s) + 0.5).abs() < 1e-6); // centre : -rayon
        assert!(sdf([0.0, 0.5], &s).abs() < 1e-6); // flanc
        assert!(sdf([1.5, 0.0], &s).abs() < 1e-6); // bout de la calotte
        assert!((sdf([2.5, 0.0], &s) - 1.0).abs() < 1e-6); // dehors
        // Symétries.
        for p in [[0.7, 0.2], [1.3, -0.4]] {
            let d = sdf(p, &s);
            assert!((sdf([-p[0], p[1]], &s) - d).abs() < 1e-6);
            assert!((sdf([p[0], -p[1]], &s) - d).abs() < 1e-6);
        }
    }

    #[test]
    fn etranglement_au_milieu_seulement() {
        let mut s = Shape {
            half_len: 1.5,
            radius: 0.5,
            pinch: 1.0,
        };
        let waist = sdf([0.0, 0.0], &s);
        assert!(waist < 0.0 && waist > -0.15 * s.radius, "{waist}");
        // Les deux lobes restent pleins.
        assert!(sdf([1.2, 0.0], &s) < -0.45);
        s.pinch = 0.5;
        let half = sdf([0.0, 0.0], &s);
        assert!(half < waist && half > -s.radius);
    }

    #[test]
    fn repere_local_suit_le_cap() {
        let l = to_local([3.0, 5.0], [2.0, 2.0], std::f32::consts::FRAC_PI_2);
        assert!(
            (l[0] - 3.0).abs() < 1e-6 && (l[1] + 1.0).abs() < 1e-6,
            "{l:?}"
        );
    }

    #[test]
    fn intensite_bornee_nulle_dehors_et_membrane_plus_dense() {
        let px = 0.05;
        assert_eq!(intensity(1.0, px), 0.0);
        let inside = intensity(-0.4, px);
        let rim = intensity(-0.03, px);
        assert!((inside - CYTOPLASM).abs() < 1e-6);
        assert!(rim > inside);
        for i in -40..=40 {
            let v = intensity(i as f32 * 0.02, px);
            assert!((0.0..=CYTOPLASM + RIM_GAIN).contains(&v));
        }
        // Le bord est anticrénelé : à mi-pixel, la couverture vaut la moitié.
        assert!(intensity(0.0, px) > 0.0 && intensity(0.0, px) < CYTOPLASM + RIM_GAIN);
    }

    #[test]
    fn marge_du_tri_couvre_le_plus_long_quad() {
        let px = 0.7;
        let e = extent(&shape(10.0, 1.0), px);
        assert!(e[0] <= MAX_HALF_EXTENT + px && e[1] <= MAX_HALF_EXTENT + px);
        assert_eq!(MAX_HALF_EXTENT, 2.0); // = bacilli_cull.wgsl
    }

    #[test]
    fn le_quad_couvre_le_bacille() {
        let s = shape(0.9, 1.0);
        let px = 0.1;
        let e = extent(&s, px);
        // Tout point dont l'intensité est non nulle est dans le quad.
        for i in -60..=60 {
            for j in -30..=30 {
                let p = [i as f32 * 0.05, j as f32 * 0.05];
                if intensity(sdf(p, &s), px) > 0.0 {
                    assert!(p[0].abs() <= e[0] && p[1].abs() <= e[1], "{p:?}");
                }
            }
        }
    }

    #[test]
    fn teintes_primaires() {
        let close = |a: Rgb, b: Rgb| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(close(hue_rgb(0.0), [1.0, 0.1, 0.1]));
        assert!(close(hue_rgb(1.0 / 3.0), [0.1, 1.0, 0.1]));
        assert!(close(hue_rgb(2.0 / 3.0), [0.1, 0.1, 1.0]));
    }
}
