//! Référence CPU de Physarum (Jones 2010). `agents.wgsl` reproduit exactement ces calculs.
//! Monde torique de `size` x `size` cellules ; un agent a une position continue et un angle (radians).
//! Convention : la direction est (cos a, sin a) ; « gauche » = angle + angle de capteur.

/// Facteur de la virgule fixe du dépôt : `atomicAdd` sur u32 rend la somme indépendante de l'ordre.
/// 2^12 : précision de 2.4e-4, et une cellule reçoit plus de 50 000 agents par tick au dépôt maximal
/// sans déborder (avec 2^16, 3 277 agents suffisaient à faire repasser la cellule près de zéro).
pub const FIXED_SCALE: f32 = 4096.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgentParams {
    /// Écart angulaire des capteurs latéraux (radians).
    pub sensor_angle: f32,
    /// Distance des capteurs (cellules).
    pub sensor_dist: f32,
    /// Rotation appliquée à chaque décision (radians).
    pub turn_angle: f32,
    /// Distance parcourue par pas (cellules).
    pub step: f32,
    /// Phéromone déposée par pas.
    pub deposit: f32,
    /// Fraction de traces perdue par pas.
    pub decay: f32,
}

/// Dépôt maximal réglable dans le panneau.
pub const MAX_DEPOSIT: f32 = 20.0;

/// Répulsion par la toxine : retranchée du champ perçu, par unité de toxine.
pub const TOX_REPEL: f32 = 50.0;

/// Champ perçu par un capteur : traces + couplage x B − TOX_REPEL x toxine (même ordre que agents.wgsl).
pub fn perceived(trail: f32, b: f32, toxin: f32, coupling: f32) -> f32 {
    trail + coupling * b - TOX_REPEL * toxin
}

/// Valeurs de référence de Jones (2010).
pub const JONES: AgentParams = AgentParams {
    sensor_angle: std::f32::consts::FRAC_PI_8, // 22.5°
    sensor_dist: 9.0,
    turn_angle: std::f32::consts::FRAC_PI_4, // 45°
    step: 1.0,
    deposit: 5.0,
    decay: 0.1,
};

/// Valeur positive vers la virgule fixe, arrondie au plus proche.
pub fn to_fixed(v: f32) -> u32 {
    (v * FIXED_SCALE + 0.5) as u32
}

pub fn from_fixed(v: u32) -> f32 {
    v as f32 / FIXED_SCALE
}

/// Repli torique dans [0, size). Même formule que le WGSL (pas de `rem_euclid`, absent du WGSL) ;
/// l'arrondi peut donner exactement `size` pour un petit négatif : ramené à 0.
pub fn wrap(v: f32, size: f32) -> f32 {
    let r = v - size * (v / size).floor();
    if r >= size { 0.0 } else { r }
}

/// Cellule qui contient le point (x, y) du monde torique.
pub fn cell(x: f32, y: f32, size: u32) -> (u32, u32) {
    let s = size as f32;
    let c = |v: f32| (wrap(v, s) as u32).min(size - 1);
    (c(x), c(y))
}

/// Un pas d'agent : perception (3 capteurs), rotation, déplacement torique.
/// `sense(cx, cy)` lit le champ perçu dans une cellule ; `rand` dans [0, 1) départage les égalités.
pub fn step_agent(
    pos: [f32; 2],
    angle: f32,
    p: &AgentParams,
    size: u32,
    sense: impl Fn(u32, u32) -> f32,
    rand: f32,
) -> ([f32; 2], f32) {
    let sense_at = |a: f32| {
        let (cx, cy) = cell(
            pos[0] + p.sensor_dist * a.cos(),
            pos[1] + p.sensor_dist * a.sin(),
            size,
        );
        sense(cx, cy)
    };
    let front = sense_at(angle);
    let left = sense_at(angle + p.sensor_angle);
    let right = sense_at(angle - p.sensor_angle);

    let mut a = angle;
    if front > left && front > right {
        // tout droit
    } else if front < left && front < right {
        a += if rand < 0.5 {
            p.turn_angle
        } else {
            -p.turn_angle
        };
    } else if left > right {
        a += p.turn_angle;
    } else if right > left {
        a -= p.turn_angle;
    }
    // Angle gardé dans [0, 2π) : sans cela il grandit sans fin et perd sa précision en f32.
    let a = wrap(a, std::f32::consts::TAU);
    let s = size as f32;
    (
        [
            wrap(pos[0] + p.step * a.cos(), s),
            wrap(pos[1] + p.step * a.sin(), s),
        ],
        a,
    )
}

/// Traces : moyenne 3x3 torique, décroissance, puis ajout du dépôt de la cellule (en virgule fixe).
pub fn diffuse_decay(
    trail: &[f32],
    deposit: &[u32],
    out: &mut [f32],
    w: usize,
    h: usize,
    decay: f32,
) {
    for y in 0..h {
        for x in 0..w {
            // Même ordre de sommation que `trail_blur` (agents.wgsl) : ligne du dessus, puis la sienne, puis celle du dessous.
            let mut sum = 0.0;
            for dy in [h - 1, 0, 1] {
                let row = ((y + dy) % h) * w;
                for dx in [w - 1, 0, 1] {
                    sum += trail[row + (x + dx) % w];
                }
            }
            let i = y * w + x;
            out[i] = sum / 9.0 * (1.0 - decay) + from_fixed(deposit[i]);
        }
    }
}

/// Vrai si l'agent `i` fait partie des `count` agents réensemencés à partir de `offset` (tampon circulaire de `n`).
pub fn in_seed_range(i: u32, offset: u32, count: u32, n: u32) -> bool {
    (i + n - offset) % n < count
}

/// Générateur PCG : avance l'état d'un agent et renvoie un tirage dans [0, 1).
pub fn rand01(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((*state >> ((*state >> 28) + 4)) ^ *state).wrapping_mul(277_803_737);
    let out = (word >> 22) ^ word;
    (out >> 8) as f32 / 16_777_216.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Champ perçu selon la ligne du capteur : y > 100 à gauche, y < 100 à droite, sinon devant.
    fn field(front: f32, left: f32, right: f32) -> impl Fn(u32, u32) -> f32 {
        move |_, y| {
            if y > 100 {
                left
            } else if y < 100 {
                right
            } else {
                front
            }
        }
    }

    const START: [f32; 2] = [100.5, 100.5];

    #[test]
    fn tout_droit_si_le_capteur_central_est_le_plus_fort() {
        let (_, angle) = step_agent(START, 0.0, &JONES, 1024, field(3.0, 1.0, 2.0), 0.9);
        assert_eq!(angle, 0.0);
    }

    #[test]
    fn tourne_vers_le_capteur_le_plus_fort() {
        // Centre entre les deux : l'agent suit le capteur latéral le plus fort, sans tirage.
        let (_, left) = step_agent(START, 0.0, &JONES, 1024, field(2.0, 3.0, 1.0), 0.9);
        assert_eq!(left, JONES.turn_angle);
        let (_, right) = step_agent(START, 0.0, &JONES, 1024, field(2.0, 1.0, 3.0), 0.1);
        assert_eq!(right, wrap(-JONES.turn_angle, std::f32::consts::TAU));
    }

    #[test]
    fn departage_aleatoire_si_le_centre_est_le_plus_faible() {
        let f = || field(0.0, 1.0, 1.0);
        let (_, a) = step_agent(START, 0.0, &JONES, 1024, f(), 0.2);
        let (_, b) = step_agent(START, 0.0, &JONES, 1024, f(), 0.7);
        assert_eq!(a, JONES.turn_angle);
        assert_eq!(b, wrap(-JONES.turn_angle, std::f32::consts::TAU));
    }

    #[test]
    fn la_toxine_fait_fuir_l_agent() {
        // Traces égales devant et sur les côtés, toxine sous le capteur gauche : l'agent tourne à droite.
        let sense = |_: u32, y: u32| perceived(10.0, 0.0, if y > 100 { 1.0 } else { 0.0 }, 20.0);
        let (_, angle) = step_agent(START, 0.0, &JONES, 1024, sense, 0.1);
        assert_eq!(angle, wrap(-JONES.turn_angle, std::f32::consts::TAU));
        assert_eq!(perceived(10.0, 0.5, 0.0, 20.0), 20.0);
    }

    #[test]
    fn le_pas_de_deplacement_est_respecte() {
        let p = AgentParams { step: 2.5, ..JONES };
        let (pos, angle) = step_agent(START, 0.0, &p, 1024, field(1.0, 0.0, 0.0), 0.0);
        let d = ((pos[0] - START[0]).powi(2) + (pos[1] - START[1]).powi(2)).sqrt();
        assert!((d - 2.5).abs() < 1e-4, "{d}");
        assert!((pos[0] - (START[0] + 2.5 * angle.cos())).abs() < 1e-4);
    }

    #[test]
    fn repli_torique_au_bord() {
        let (pos, _) = step_agent([1023.8, 5.5], 0.0, &JONES, 1024, |_, _| 0.0, 0.0);
        // Champ nul partout : égalité sans centre plus faible, l'agent va tout droit et sort à droite.
        assert!(pos[0] >= 0.0 && pos[0] < 1.0, "{pos:?}");
        assert_eq!(wrap(-0.5, 1024.0), 1023.5);
        assert_eq!(wrap(1024.0, 1024.0), 0.0);
        assert_eq!(wrap(-1e-9, 1024.0), 0.0); // jamais égal à size
        assert_eq!(cell(-0.5, 1024.25, 1024), (1023, 0));
    }

    #[test]
    fn un_champ_uniforme_decroit_de_un_moins_decay() {
        let (w, h) = (8, 6);
        let trail = vec![2.0; w * h];
        let mut out = vec![0.0; w * h];
        diffuse_decay(&trail, &vec![0; w * h], &mut out, w, h, 0.1);
        assert!(out.iter().all(|v| (v - 1.8).abs() < 1e-6), "{out:?}");
    }

    #[test]
    fn sans_decroissance_la_masse_est_conservee_et_le_flou_traverse_les_bords() {
        let (w, h) = (8, 6);
        let mut trail = vec![0.0; w * h];
        trail[0] = 9.0; // coin (0, 0)
        let mut out = vec![0.0; w * h];
        diffuse_decay(&trail, &vec![0; w * h], &mut out, w, h, 0.0);
        let mass: f32 = out.iter().sum();
        assert!((mass - 9.0).abs() < 1e-5, "{mass}");
        assert!((out[(h - 1) * w + (w - 1)] - 1.0).abs() < 1e-6); // coin opposé, par le tore
    }

    #[test]
    fn le_depot_s_ajoute_a_sa_cellule() {
        let (w, h) = (4, 4);
        let mut deposit = vec![0; w * h];
        deposit[5] = to_fixed(5.0);
        let mut out = vec![0.0; w * h];
        diffuse_decay(&vec![0.0; w * h], &deposit, &mut out, w, h, 0.1);
        assert_eq!(out[5], 5.0);
        assert_eq!(out[6], 0.0);
    }

    #[test]
    fn virgule_fixe_aller_retour_et_somme_independante_de_l_ordre() {
        for v in [0.0, 1.0, 5.0, 0.123_456, 1000.5] {
            assert!(
                (from_fixed(to_fixed(v)) - v).abs() <= 0.5 / FIXED_SCALE,
                "{v}"
            );
        }
        let deposits = [to_fixed(5.0), to_fixed(0.3), to_fixed(1.7), to_fixed(2.2)];
        let forward = deposits.iter().fold(0u32, |s, d| s.wrapping_add(*d));
        let backward = deposits.iter().rev().fold(0u32, |s, d| s.wrapping_add(*d));
        assert_eq!(forward, backward);
        assert_eq!(from_fixed(forward), from_fixed(to_fixed(9.2)));
    }

    /// Agents qu'une même cellule doit pouvoir recevoir en un tick, au dépôt maximal, sans déborder le u32.
    const MIN_AGENTS_PER_CELL: u64 = 50_000;

    #[test]
    fn le_depot_d_une_cellule_ne_deborde_pas() {
        let worst = u64::from(to_fixed(MAX_DEPOSIT)) * MIN_AGENTS_PER_CELL;
        assert!(worst <= u64::from(u32::MAX), "{worst}");
    }

    #[test]
    fn plage_d_ensemencement_simple_et_circulaire() {
        assert!(in_seed_range(12, 10, 5, 100));
        assert!(!in_seed_range(15, 10, 5, 100));
        assert!(!in_seed_range(9, 10, 5, 100));
        // 98, 99, 0, 1 : la plage fait le tour.
        assert!(in_seed_range(99, 98, 4, 100));
        assert!(in_seed_range(1, 98, 4, 100));
        assert!(!in_seed_range(2, 98, 4, 100));
    }

    #[test]
    fn tirages_deterministes_dans_l_intervalle() {
        let (mut s1, mut s2) = (42u32, 42u32);
        for _ in 0..1000 {
            let r = rand01(&mut s1);
            assert!((0.0..1.0).contains(&r), "{r}");
            assert_eq!(r, rand01(&mut s2));
        }
    }
}
