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
/// Bactéries : leur propre couleur de lignée.
pub const BACT: u32 = 8;
/// Tissus : une couleur par type (leurs noyaux sont dans le canal DAPI).
pub const TISSUE: u32 = 16;
/// Virgule fixe de la couleur des bactéries (= bacteria.wgsl).
pub const COLOR_SCALE: f32 = 256.0;

/// Valeurs d'une cellule de simulation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub a: f32,
    pub b: f32,
    pub trail: f32,
    /// Couleur de lignée cumulée des bactéries de la cellule (en unités de bactérie : couleur / COLOR_SCALE).
    pub bact: Rgb,
    /// Texel des tissus sous le point (`cell_disk::texel`) : corps, noyau, code du type.
    pub tissue: Rgb,
    /// Gradient de la densité des tissus au pas fin (fond noir), différences centrées.
    pub tissue_grad: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub mode: u32,
    pub fluo_mask: u32,
    /// Poids des traces dans la densité et la fluorescence GFP.
    pub trail_weight: f32,
}

// Constantes partagées avec compose.wgsl : toute modification se fait des deux côtés (le self-test le vérifie).
/// Lumière de la lampe en fond clair : blanc légèrement chaud.
pub const LIGHT: Rgb = [1.0, 0.97, 0.92];
/// Densités optiques de l'hématoxyline (violet) et de l'éosine (rose), vecteurs de Ruifrok.
pub const EPS_H: Rgb = [0.65, 0.70, 0.29];
pub const EPS_E: Rgb = [0.07, 0.99, 0.11];
/// Concentration d'hématoxyline par unité de morphogène B.
pub const H_SCALE: f32 = 6.0;
pub const PHASE_GRAY: Rgb = [0.52, 0.53, 0.52];
pub const PHASE_K: f32 = 3.0;
pub const DARK_COLOR: Rgb = [0.75, 0.85, 1.0];
pub const DARK_K: f32 = 8.0;
pub const DAPI_COLOR: Rgb = [0.25, 0.45, 1.0];
pub const GFP_COLOR: Rgb = [0.3, 1.0, 0.35];
pub const RFP_COLOR: Rgb = [1.0, 0.25, 0.2];
pub const FLUO_B: f32 = 4.0;
pub const FLUO_A: f32 = 2.0;
/// Bactéries : absorption en fond clair, poids dans la densité, gain en fluorescence.
pub const BACT_OD: f32 = 1.5;
pub const BACT_DENSITY: f32 = 0.3;
/// Modéré : au-delà, ACES compresse les lignées vers le blanc (constaté sur un rendu réel).
pub const FLUO_BACT: f32 = 0.6;

/// Tissus : éosine du cytoplasme par type (souche, bord, tige, cœur), hématoxyline du noyau.
pub const TISSUE_EOSIN: [f32; 4] = [0.8, 1.4, 1.0, 2.0];
pub const TISSUE_HEMA: f32 = 3.0;
/// Densité du corps et du noyau (contraste de phase, fond noir).
pub const TISSUE_DENSITY: f32 = 0.18;
pub const TISSUE_NUCLEUS_DENSITY: f32 = 0.09;
/// Fluorescence par type, gain des types et des noyaux (DAPI).
pub const TISSUE_COLOR: [Rgb; 4] = [
    [0.85, 0.85, 0.85],
    [0.25, 1.0, 0.45],
    [1.0, 0.75, 0.2],
    [1.0, 0.25, 0.65],
];
pub const FLUO_TISSUE: f32 = 0.5;
pub const FLUO_NUCLEUS: f32 = 0.8;

/// Type dominant d'un texel des tissus (le code est la moyenne pondérée de type / 3).
pub fn tissue_kind(t: Rgb) -> usize {
    (t[2] * 3.0 / t[0].max(1e-6)).round().clamp(0.0, 3.0) as usize
}

/// Densité des tissus d'un texel.
pub fn tissue_density(t: Rgb) -> f32 {
    t[0] * TISSUE_DENSITY + t[1] * TISSUE_NUCLEUS_DENSITY
}

/// Quantité de bactéries d'une cellule : le canal le plus fort de leur couleur cumulée.
pub fn bact_amount(c: Rgb) -> f32 {
    c[0].max(c[1]).max(c[2])
}

/// Niveaux de la chaîne de bloom : demi-résolution, puis /4, /8, /16, /32.
pub const BLOOM_LEVELS: usize = 5;
// Poids écrits en dur dans bloom.wgsl ; ici, leur somme est vérifiée par `cargo test`.
#[cfg_attr(not(test), allow(dead_code))]
/// Poids du filtre de descente 13 taps (Jimenez 2014) : centre, 4 coins à ±2, 4 côtés à ±2, 4 internes à ±1.
pub const DOWN13_WEIGHTS: [f32; 4] = [0.125, 0.031_25, 0.062_5, 0.125];
#[cfg_attr(not(test), allow(dead_code))]
/// Tente 3x3 de la remontée : centre, 4 côtés, 4 coins (divisés par 16).
pub const TENT_WEIGHTS: [f32; 3] = [4.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0];

/// Tailles des niveaux de bloom pour une cible `width` x `height` (chacune au moins 1x1).
pub fn bloom_sizes(width: u32, height: u32) -> [(u32, u32); BLOOM_LEVELS] {
    let mut sizes = [(1, 1); BLOOM_LEVELS];
    let (mut w, mut h) = (width.max(1), height.max(1));
    for size in &mut sizes {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        *size = (w, h);
    }
    sizes
}

/// Valeur finale du niveau 0 pour une scène uniforme `c` : chaque niveau garde `c x facteur`, et la
/// remontée additive les cumule.
pub fn bloom_of_uniform(c: Rgb, threshold: f32, knee: f32) -> Rgb {
    let bright = c[0].max(c[1]).max(c[2]);
    let f = threshold_factor(bright, threshold, knee);
    c.map(|v| v * f * BLOOM_LEVELS as f32)
}

/// Tonemapping ACES, approximation de Narkowicz (2015), borné dans [0, 1].
pub fn aces(x: f32) -> f32 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Courbe sRGB exacte (linéaire vers affichage), entrée bornée à [0, 1].
pub fn srgb_encode(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Seuil doux du bloom (Karis) sur une luminance : 0 sous `threshold − knee`, `x − threshold` au-dessus
/// de `threshold + knee`, raccord quadratique entre les deux.
// Référence de `threshold_factor` de bloom.wgsl, vérifiée par `cargo test` seulement : le self-test
// compare la finition avec le bloom à 0, pas la chaîne de mips elle-même.
#[cfg_attr(not(test), allow(dead_code))]
pub fn soft_threshold(x: f32, threshold: f32, knee: f32) -> f32 {
    x * threshold_factor(x, threshold, knee)
}

/// Facteur appliqué à une couleur dont la luminance (canal maximal) vaut `x`.
// Référence de `threshold_factor` de bloom.wgsl, vérifiée par `cargo test` seulement : le self-test
// compare la finition avec le bloom à 0, pas la chaîne de mips elle-même.
#[cfg_attr(not(test), allow(dead_code))]
/// Le genou est borné par le seuil : sinon, sous le genou, un pixel presque noir prendrait un facteur énorme.
pub fn threshold_factor(x: f32, threshold: f32, knee: f32) -> f32 {
    let knee = knee.min(threshold);
    let soft = (x - threshold + knee).clamp(0.0, 2.0 * knee);
    let soft = soft * soft / (4.0 * knee + 1e-5);
    soft.max(x - threshold) / x.max(1e-5)
}

/// Transmission de Beer-Lambert pour une densité optique par canal.
pub fn beer_lambert(od: Rgb) -> Rgb {
    od.map(|d| (-d).exp())
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Vignettage de l'oculaire : `r` = distance au centre rapportée au rayon de l'oculaire, `soft` = largeur du bord.
pub fn vignette(r: f32, soft: f32) -> f32 {
    1.0 - smoothstep(1.0 - soft.max(1e-3), 1.0, r)
}

pub fn density(s: Sample, trail_weight: f32) -> f32 {
    s.b + s.trail * trail_weight + bact_amount(s.bact) * BACT_DENSITY
}

fn scale(c: Rgb, k: f32) -> Rgb {
    c.map(|v| v * k)
}

fn add(x: Rgb, y: Rgb) -> Rgb {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}

/// Palette du mode brut (affichage de l'étape 2), sur t dans [0, 1].
fn palette(t: f32) -> Rgb {
    let mix = |x: Rgb, y: Rgb, k: f32| [0, 1, 2].map(|i| x[i] + (y[i] - x[i]) * k);
    let deep = [0.02, 0.03, 0.06];
    let teal = [0.05, 0.45, 0.50];
    let pale = [0.95, 0.92, 0.70];
    mix(
        mix(deep, teal, smoothstep(0.0, 0.5, t)),
        pale,
        smoothstep(0.5, 1.0, t),
    )
}

/// Plafond de la scène HDR : sous le maximum du f16 (65504), pour qu'ACES ne reçoive jamais l'infini.
pub const HDR_MAX: f32 = 60_000.0;

/// Couleur HDR d'un point du carré de simulation. `d_at(dx, dy)` donne la densité de la cellule voisine.
pub fn compose(look: &Look, center: Sample, d_at: impl Fn(i32, i32) -> f32) -> Rgb {
    compose_unbounded(look, center, d_at).map(|v| v.min(HDR_MAX))
}

fn compose_unbounded(look: &Look, center: Sample, d_at: impl Fn(i32, i32) -> f32) -> Rgb {
    let w = look.trail_weight;
    let tissue = center.tissue;
    let kind = tissue_kind(tissue);
    match look.mode {
        BRIGHTFIELD => {
            // Une bactérie absorbe le complément de sa couleur (et un peu de tout) : elle paraît de sa teinte.
            let amount = bact_amount(center.bact);
            let bact_od = center.bact.map(|c| BACT_OD * (1.3 * amount - c));
            let od = add(
                add(
                    scale(EPS_H, center.b * H_SCALE),
                    scale(EPS_E, center.trail * w),
                ),
                bact_od,
            );
            // Tissus : cytoplasme à l'éosine (selon le type), noyau à l'hématoxyline.
            let od = add(
                od,
                add(
                    scale(EPS_E, tissue[0] * TISSUE_EOSIN[kind]),
                    scale(EPS_H, tissue[1] * TISSUE_HEMA),
                ),
            );
            let t = beer_lambert(od);
            [0, 1, 2].map(|i| LIGHT[i] * t[i])
        }
        PHASE => {
            // Moyenne 5x5 de la densité : même ordre de sommation que compose.wgsl.
            let mut sum = 0.0;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    sum += d_at(dx, dy);
                }
            }
            // Les voisins ne voient pas les tissus (pas de halo) : seul le centre s'assombrit.
            let shift = PHASE_K * (sum / 25.0 - (density(center, w) + tissue_density(tissue)));
            PHASE_GRAY.map(|g| (g + shift).max(0.0))
        }
        DARKFIELD => {
            let gx = (d_at(1, 0) - d_at(-1, 0)) * 0.5 + center.tissue_grad[0];
            let gy = (d_at(0, 1) - d_at(0, -1)) * 0.5 + center.tissue_grad[1];
            scale(DARK_COLOR, (gx * gx + gy * gy).sqrt() * DARK_K)
        }
        FLUORESCENCE => {
            let on = |bit: u32| if look.fluo_mask & bit != 0 { 1.0 } else { 0.0 };
            let dapi = scale(DAPI_COLOR, center.b * FLUO_B * on(DAPI));
            let gfp = scale(GFP_COLOR, center.trail * w * on(GFP));
            let rfp = scale(RFP_COLOR, (1.0 - center.a).max(0.0) * FLUO_A * on(RFP));
            let bact = scale(center.bact, FLUO_BACT * on(BACT));
            let nuclei = scale(DAPI_COLOR, tissue[1] * FLUO_NUCLEUS * on(DAPI));
            let cells = scale(TISSUE_COLOR[kind], tissue[0] * FLUO_TISSUE * on(TISSUE));
            add(add(add(add(dapi, gfp), rfp), bact), add(nuclei, cells))
        }
        _ => {
            let glow = 1.0 - (-w * center.trail).exp();
            add(
                add(
                    palette((center.b * 3.0).clamp(0.0, 1.0)),
                    scale([1.0, 0.62, 0.22], glow),
                ),
                add(
                    center.bact,
                    scale(TISSUE_COLOR[kind], tissue[0] * FLUO_TISSUE),
                ),
            )
        }
    }
}

/// Finition : scène + bloom, exposition, ACES, vignettage, puis sRGB. Le mode brut ne garde que le sRGB.
pub fn finish(scene: Rgb, bloom: Rgb, intensity: f32, exposure: f32, vig: f32, raw: bool) -> Rgb {
    if raw {
        return scene.map(srgb_encode);
    }
    [0, 1, 2].map(|i| srgb_encode(aces((scene[i] + bloom[i] * intensity) * exposure) * vig))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(mode: u32) -> Look {
        Look {
            mode,
            fluo_mask: DAPI | GFP | RFP | BACT,
            trail_weight: 0.02,
        }
    }

    const EMPTY: Sample = Sample {
        a: 1.0,
        b: 0.0,
        trail: 0.0,
        bact: [0.0; 3],
        tissue: [0.0; 3],
        tissue_grad: [0.0; 2],
    };

    #[test]
    fn tissus_visibles_dans_chaque_mode() {
        // Cœur (type 3) avec son noyau : corps 1, noyau 1, code 3 / 3.
        let core = Sample {
            tissue: [1.0, 1.0, 1.0],
            ..EMPTY
        };
        let edge = Sample {
            tissue: [0.6, 0.0, 0.2],
            tissue_grad: [0.05, 0.0],
            ..EMPTY
        };
        assert_eq!(tissue_kind(core.tissue), 3);
        assert_eq!(tissue_kind(edge.tissue), 1);
        assert_eq!(tissue_kind([0.0; 3]), 0);
        let empty = |mode| compose(&look(mode), EMPTY, |_, _| 0.0);
        // Fond clair : la cellule absorbe (éosine et hématoxyline).
        let bf = compose(&look(BRIGHTFIELD), core, |_, _| 0.0);
        assert!(
            bf.iter().zip(empty(BRIGHTFIELD)).all(|(c, e)| *c < e),
            "{bf:?}"
        );
        // Contraste de phase : plus dense que son voisinage, donc plus sombre.
        let ph = compose(&look(PHASE), core, |_, _| 0.0);
        assert!(ph[1] < empty(PHASE)[1], "{ph:?}");
        // Fond noir : le bord de la cellule diffuse.
        let df = compose(&look(DARKFIELD), edge, |_, _| 0.0);
        assert!(df.iter().all(|c| *c > 0.0), "{df:?}");
        // Fluorescence : couleur du type (cœur magenta) sur le canal TISSUE, noyau en DAPI.
        let fl = |mask| {
            compose(
                &Look {
                    fluo_mask: mask,
                    ..look(FLUORESCENCE)
                },
                core,
                |_, _| 0.0,
            )
        };
        let kind = fl(TISSUE);
        assert!(kind[0] > kind[1] && kind[2] > kind[1], "{kind:?}");
        assert!(fl(DAPI)[2] > 0.0 && fl(0) == [0.0; 3]);
        // Brut : visible aussi.
        let raw = compose(&look(RAW), core, |_, _| 0.0);
        assert!(raw != empty(RAW), "{raw:?}");
    }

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
    fn seuil_bas_ne_fait_pas_briller_les_pixels_sombres() {
        // Seuil sous le genou : sans borne, un pixel presque noir ressortait à 0.125.
        assert!(soft_threshold(1e-4, 0.2, 0.5) <= 1e-4);
        assert!(soft_threshold(1e-3, 0.0, 0.5) <= 1e-3);
        assert!((soft_threshold(3.0, 0.2, 0.5) - 2.8).abs() < 1e-5);
    }

    #[test]
    fn scene_hdr_bornee_sous_le_maximum_du_f16() {
        let huge = Sample {
            trail: 1e9,
            ..EMPTY
        };
        let c = compose(&look(FLUORESCENCE), huge, |_, _| 0.0);
        assert!(c.iter().all(|v| *v <= HDR_MAX), "{c:?}");
    }

    #[test]
    fn poids_des_filtres_de_bloom_sommes_a_un() {
        let [center, corners, sides, inner] = DOWN13_WEIGHTS;
        assert!((center + 4.0 * (corners + sides + inner) - 1.0).abs() < 1e-6);
        let [c, s, k] = TENT_WEIGHTS;
        assert!((c + 4.0 * (s + k) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tailles_de_la_chaine_de_bloom() {
        assert_eq!(bloom_sizes(1920, 1013)[0], (960, 506));
        assert_eq!(bloom_sizes(1920, 1013)[4], (60, 31));
        assert_eq!(
            bloom_sizes(2560, 1440),
            [(1280, 720), (640, 360), (320, 180), (160, 90), (80, 45)]
        );
        assert_eq!(bloom_sizes(3, 1), [(1, 1); BLOOM_LEVELS]);
        assert_eq!(bloom_sizes(0, 0), [(1, 1); BLOOM_LEVELS]);
    }

    #[test]
    fn bloom_d_une_scene_uniforme() {
        let b = bloom_of_uniform([1.0, 0.5, 0.0], 0.5, 0.25);
        // facteur 0.5 au-dessus du coude, cumulé sur 5 niveaux
        assert!(
            (b[0] - 2.5).abs() < 1e-4 && (b[1] - 1.25).abs() < 1e-4 && b[2] == 0.0,
            "{b:?}"
        );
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
        let stained = compose(&look(BRIGHTFIELD), Sample { b: 0.3, ..EMPTY }, |_, _| 0.3);
        assert!(
            stained.iter().zip(&empty).all(|(s, e)| s < e),
            "{stained:?}"
        );
    }

    #[test]
    fn contraste_de_phase_uniforme_donne_le_gris_de_fond() {
        let flat = compose(&look(PHASE), Sample { b: 0.3, ..EMPTY }, |_, _| 0.3);
        let empty = compose(&look(PHASE), EMPTY, |_, _| 0.0);
        assert!(
            flat.iter().zip(&empty).all(|(f, e)| (f - e).abs() < 1e-5),
            "{flat:?}"
        );
        assert!(flat.iter().all(|c| *c > 0.3 && *c < 0.7), "{flat:?}");
        // Objet dense au centre : sombre ; bord extérieur (voisins denses) : halo clair.
        let center = compose(&look(PHASE), Sample { b: 0.4, ..EMPTY }, |dx, dy| {
            if dx == 0 && dy == 0 { 0.4 } else { 0.0 }
        });
        let halo = compose(&look(PHASE), EMPTY, |dx, _| if dx > 0 { 0.4 } else { 0.0 });
        assert!(
            center[1] < flat[1] && halo[1] > flat[1],
            "{center:?} {halo:?}"
        );
    }

    #[test]
    fn fond_noir_uniforme_est_noir_et_les_bords_eclairent() {
        let flat = compose(&look(DARKFIELD), Sample { b: 0.3, ..EMPTY }, |_, _| 0.3);
        assert_eq!(flat, [0.0; 3]);
        let edge = compose(
            &look(DARKFIELD),
            EMPTY,
            |dx, _| if dx > 0 { 0.4 } else { 0.0 },
        );
        assert!(edge.iter().all(|c| *c > 0.0), "{edge:?}");
    }

    #[test]
    fn fluorescence_additive_et_canaux_desactivables() {
        let s = Sample {
            a: 0.5,
            b: 0.3,
            trail: 40.0,
            bact: [0.2, 0.9, 0.4],
            ..EMPTY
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
        let sum = with(DAPI | GFP | RFP | BACT);
        let parts = [with(DAPI), with(GFP), with(RFP), with(BACT)];
        for c in 0..3 {
            let added: f32 = parts.iter().map(|p| p[c]).sum();
            assert!((sum[c] - added).abs() < 1e-5);
        }
        assert!(with(DAPI)[2] > with(DAPI)[0]); // DAPI bleu
        assert!(with(GFP)[1] > with(GFP)[0]); // GFP vert
        assert!(with(RFP)[0] > with(RFP)[2]); // RFP rouge
    }

    #[test]
    fn bacteries_visibles_dans_chaque_mode() {
        let red = Sample {
            bact: [1.0, 0.25, 0.25],
            ..EMPTY
        };
        // Fond clair : une bactérie rouge absorbe surtout le vert et le bleu.
        let bf = compose(&look(BRIGHTFIELD), red, |_, _| 0.0);
        let empty = compose(&look(BRIGHTFIELD), EMPTY, |_, _| 0.0);
        assert!(
            bf[1] < empty[1] && bf[2] < empty[2] && bf[0] > bf[1],
            "{bf:?}"
        );
        // Fluorescence : sa couleur, telle quelle (au gain près).
        let fl = compose(&look(FLUORESCENCE), red, |_, _| 0.0);
        assert!(fl[0] > fl[1] && fl[1] > 0.0, "{fl:?}");
        // Densité : une bactérie pèse dans le contraste de phase et le fond noir.
        assert!(density(red, 0.02) > density(EMPTY, 0.02));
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
