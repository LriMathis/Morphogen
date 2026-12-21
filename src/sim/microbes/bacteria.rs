//! Référence CPU des bactéries : génome, course et culbute, métabolisme, liste libre. `bacteria.wgsl`
//! reproduit exactement ces calculs (même ordre des tirages aléatoires : culbute, angle, toxine).

use super::physarum::{rand01, wrap};
use crate::sim::grid::{Grid, INVALID, Spec, min_image};

/// Capacité de la population (emplacements).
pub const CAPACITY: u32 = 1 << 20;
/// Énergie d'une bactérie ensemencée (lue par bacteria.wgsl, passe des naissances).
#[allow(dead_code)]
pub const SEED_ENERGY: f32 = 0.5;
/// Gain de la chimiotaxie : une hausse de nutriment de 1/CHEMO_GAIN par pas suffit à freiner la culbute.
pub const CHEMO_GAIN: f32 = 50.0;
/// Virgule fixe de la consommation de nutriment (comme le dépôt de Physarum).
pub const CONSUME_SCALE: f32 = 4096.0;

/// Indices des 8 gènes (4 bits chacun, 0 à 15).
pub const SPEED: u32 = 0;
pub const TUMBLE: u32 = 1;
pub const AFFINITY: u32 = 2;
pub const DIVISION: u32 = 3;
pub const RESISTANCE: u32 = 4;
pub const HUE: u32 = 5;
/// Lu à l'étape 7 (les traces de Physarum guideront les bactéries coopératives).
#[allow(dead_code)]
pub const COOPERATION: u32 = 6;
pub const EFFICIENCY: u32 = 7;

// Référence de la passe des naissances de bacteria.wgsl, vérifiée par `cargo test` seulement.
#[cfg_attr(not(test), allow(dead_code))]
/// Génome des bactéries ensemencées : valeurs moyennes (8) partout, sauf la teinte, tirée au hasard.
pub const DEFAULT_GENOME: u32 = 0x8888_8888;

pub fn gene(genome: u32, index: u32) -> u32 {
    (genome >> (4 * index)) & 0xF
}

// Référence de bacteria.wgsl (naissances), vérifiée par `cargo test` seulement.
#[cfg_attr(not(test), allow(dead_code))]
pub fn with_gene(genome: u32, index: u32, value: u32) -> u32 {
    let shift = 4 * index;
    (genome & !(0xF << shift)) | ((value & 0xF) << shift)
}

/// Position du gène dans [0, 1].
fn unit(genome: u32, index: u32) -> f32 {
    gene(genome, index) as f32 / 15.0
}

/// Traits physiques lus dans le génome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Traits {
    /// Cellules parcourues par tick.
    pub speed: f32,
    /// Probabilité de culbute par tick, sans gradient de nutriment.
    pub tumble: f32,
    /// Force de la chimiotaxie, dans [0, 1].
    pub affinity: f32,
    /// Énergie au-delà de laquelle la bactérie se divise.
    pub division: f32,
    /// Protection contre la toxine, dans [0, 1].
    pub resistance: f32,
    /// Teinte de la lignée, dans [0, 1].
    pub hue: f32,
    /// Énergie tirée d'une unité de nutriment par tick.
    pub efficiency: f32,
}

pub fn traits(genome: u32) -> Traits {
    Traits {
        speed: 0.2 + 1.3 * unit(genome, SPEED),
        tumble: 0.02 + 0.3 * unit(genome, TUMBLE),
        affinity: unit(genome, AFFINITY),
        division: 0.6 + 1.2 * unit(genome, DIVISION),
        resistance: unit(genome, RESISTANCE),
        hue: unit(genome, HUE),
        efficiency: 0.05 + 0.15 * unit(genome, EFFICIENCY),
    }
}

// Référence de la mutation de bacteria.wgsl, vérifiée par `cargo test` seulement : le self-test
// compare la mise à jour, pas les naissances (leur ordre d'attribution des emplacements varie).
#[cfg_attr(not(test), allow(dead_code))]
/// Mutation à la division : pour chaque gène, deux tirages ; avec la probabilité `rate`, le gène
/// gagne ou perd une unité (borné à 0..15).
pub fn mutate(genome: u32, rate: f32, state: &mut u32) -> u32 {
    let mut out = genome;
    for i in 0..8 {
        let roll = rand01(state);
        let direction = rand01(state);
        if roll < rate {
            let g = gene(out, i);
            let next = if direction < 0.5 {
                g.saturating_sub(1)
            } else {
                (g + 1).min(15)
            };
            out = with_gene(out, i, next);
        }
    }
    out
}

/// Probabilité de culbute : réduite quand le nutriment perçu augmente (`gain` = R − mémoire).
pub fn tumble_probability(t: &Traits, gain: f32) -> f32 {
    (t.tumble * (1.0 - t.affinity * (gain * CHEMO_GAIN).clamp(0.0, 1.0))).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bacterium {
    pub pos: [f32; 2],
    pub angle: f32,
    pub energy: f32,
    pub genome: u32,
    /// Nutriment perçu au pas précédent.
    pub memory: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Live,
    Divide,
    Die,
}

#[derive(Clone, Copy, Debug)]
pub struct BacteriaParams {
    /// Énergie perdue par cellule parcourue.
    pub move_cost: f32,
}

/// Un tick : poussée de la répulsion (calculée avant, `total_push`), culbute éventuelle, déplacement torique,
/// nutrition, issue. `nutrient` et `toxin` sont lus
/// dans la cellule de départ ; la nourriture prise (renvoyée) y est consommée.
pub fn step_bacterium(
    b: &Bacterium,
    push: [f32; 2],
    nutrient: f32,
    toxin: f32,
    p: &BacteriaParams,
    size: u32,
    rng: &mut u32,
) -> (Bacterium, Fate, f32) {
    let t = traits(b.genome);
    // `nutrient` est l'excédent au-dessus du niveau de base (canal R) : lui seul nourrit.
    let r = nutrient.max(0.0);
    let p_tumble = tumble_probability(&t, r - b.memory);
    // Trois tirages à chaque pas, toujours dans cet ordre (comme bacteria.wgsl).
    let roll_tumble = rand01(rng);
    let roll_angle = rand01(rng);
    let roll_toxin = rand01(rng);
    let angle = if roll_tumble < p_tumble {
        std::f32::consts::TAU * roll_angle
    } else {
        b.angle
    };
    let s = size as f32;
    let pos = [
        wrap(b.pos[0] + push[0] + t.speed * angle.cos(), s),
        wrap(b.pos[1] + push[1] + t.speed * angle.sin(), s),
    ];
    let eaten = t.efficiency * r;
    let energy = b.energy + eaten - p.move_cost * t.speed;
    let fate = if roll_toxin < toxin * (1.0 - t.resistance) || energy <= 0.0 {
        Fate::Die
    } else if energy > t.division {
        Fate::Divide
    } else {
        Fate::Live
    };
    let next = Bacterium {
        pos,
        angle,
        energy,
        genome: b.genome,
        memory: r,
    };
    (next, fate, eaten)
}

// Forme et répulsion (étape 6) : chaque bactérie est une capsule, celle que dessine bacilli.wgsl.
/// Rayon du bâtonnet.
pub const RADIUS: f32 = 0.5;
/// Demi-segment (hors calottes) d'une bactérie qui vient de naître, et son allongement maximal.
pub const HALF_LEN_MIN: f32 = 0.5;
pub const HALF_LEN_GROWTH: f32 = 1.0;
/// Avancement vers la division (énergie / seuil) où l'allongement commence, et où l'étranglement commence.
pub const GROWTH_START: f32 = 0.4;
pub const PINCH_START: f32 = 0.8;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Demi-longueur du segment central (la longueur totale vaut `2 x (half_len + radius)`).
    pub half_len: f32,
    pub radius: f32,
    /// Étranglement de 0 (aucun) à 1 (au plus fort, juste avant la division).
    pub pinch: f32,
}

/// Forme selon l'énergie et le seuil de division du génome.
pub fn shape(energy: f32, division: f32) -> Shape {
    let progress = (energy / division.max(1e-6)).clamp(0.0, 1.0);
    let growth = ((progress - GROWTH_START) / (1.0 - GROWTH_START)).clamp(0.0, 1.0);
    Shape {
        half_len: HALF_LEN_MIN + HALF_LEN_GROWTH * growth,
        radius: RADIUS,
        pinch: ((progress - PINCH_START) / (1.0 - PINCH_START)).clamp(0.0, 1.0),
    }
}

/// Taille des cases de la grille des bactéries : la plus grande distance d'interaction entre deux centres,
/// `2 x (demi-longueur maximale + rayon)`.
pub const GRID_CASE: u32 = 4;
/// Déplacement maximal dû à la répulsion en un tick.
pub const MAX_PUSH: f32 = 0.5;
/// Sous cette distance entre segments, deux bâtonnets se croisent : ils s'écartent selon leurs centres.
pub const CROSSING: f32 = 0.05;

/// Capsule d'une bactérie : centre, direction de l'axe, demi-longueur du segment (rayon `RADIUS`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    pub center: [f32; 2],
    pub dir: [f32; 2],
    pub half_len: f32,
}

pub fn capsule(b: &Bacterium) -> Capsule {
    Capsule {
        center: b.pos,
        dir: [b.angle.cos(), b.angle.sin()],
        half_len: shape(b.energy, traits(b.genome).division).half_len,
    }
}

fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn along(p: [f32; 2], d: [f32; 2], t: f32) -> [f32; 2] {
    [p[0] + d[0] * t, p[1] + d[1] * t]
}

/// Points les plus proches de deux segments `[a0, a1]` et `[b0, b1]` (Ericson, « Real-Time Collision
/// Detection », 5.1.9 ; même calcul dans bacteria_push.wgsl).
pub fn closest_points(
    a0: [f32; 2],
    a1: [f32; 2],
    b0: [f32; 2],
    b1: [f32; 2],
) -> ([f32; 2], [f32; 2]) {
    const EPS: f32 = 1e-8;
    let (d1, d2, r) = (sub(a1, a0), sub(b1, b0), sub(a0, b0));
    let (a, e, f) = (dot(d1, d1), dot(d2, d2), dot(d2, r));
    let (s, t) = if a <= EPS && e <= EPS {
        (0.0, 0.0)
    } else if a <= EPS {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= EPS {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let s = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = (b * s + f) / e;
            if t < 0.0 {
                ((-c / a).clamp(0.0, 1.0), 0.0)
            } else if t > 1.0 {
                (((b - c) / a).clamp(0.0, 1.0), 1.0)
            } else {
                (s, t)
            }
        }
    };
    (along(a0, d1, s), along(b0, d2, t))
}

/// Poussée reçue par `a` de la part de `b` (boîte torique de côté `size`) : `raideur x recouvrement / 2`,
/// le long de la droite des points les plus proches (des centres si les segments se croisent). Deux centres
/// confondus se séparent selon la normale de la capsule du plus petit emplacement (`a_first` : c'est `a`),
/// dans les deux sens : la paire reste symétrique.
/// Raideur par défaut de la répulsion : un recouvrement se résorbe en quelques ticks, sans à-coups.
pub const STIFFNESS: f32 = 0.3;

pub fn pair_push(a: &Capsule, b: &Capsule, size: f32, stiffness: f32, a_first: bool) -> [f32; 2] {
    if stiffness <= 0.0 {
        return [0.0; 2];
    }
    // `b` ramenée à son image la plus proche de `a`.
    let bc = [
        a.center[0] + min_image(b.center[0] - a.center[0], size),
        a.center[1] + min_image(b.center[1] - a.center[1], size),
    ];
    let (p, q) = closest_points(
        along(a.center, a.dir, -a.half_len),
        along(a.center, a.dir, a.half_len),
        along(bc, b.dir, -b.half_len),
        along(bc, b.dir, b.half_len),
    );
    let d = sub(p, q);
    let dist = dot(d, d).sqrt();
    let rest = 2.0 * RADIUS;
    if dist >= rest {
        return [0.0; 2];
    }
    // Segments qui se croisent (ou presque) : la direction des points les plus proches n'a plus de sens,
    // on sépare selon la droite des centres ; centres confondus : selon une normale.
    let centers = sub(a.center, bc);
    let center_dist = dot(centers, centers).sqrt();
    let n = if dist > CROSSING {
        [d[0] / dist, d[1] / dist]
    } else if center_dist > 1e-6 {
        [centers[0] / center_dist, centers[1] / center_dist]
    } else if a_first {
        [-a.dir[1], a.dir[0]]
    } else {
        [b.dir[1], -b.dir[0]]
    };
    let k = stiffness * (rest - dist) * 0.5;
    [n[0] * k, n[1] * k]
}

/// Somme bornée (MAX_PUSH) des poussées reçues par l'emplacement `i` de ses voisins de la grille.
pub fn total_push(
    i: usize,
    capsules: &[Capsule],
    keys: &[u32],
    grid: &Grid,
    spec: &Spec,
    stiffness: f32,
) -> [f32; 2] {
    if keys[i] == INVALID {
        return [0.0; 2];
    }
    let mut sum = [0.0f32; 2];
    for case in spec.neighborhood(keys[i]) {
        for &j in grid.case(case) {
            let j = j as usize;
            if j != i {
                let p = pair_push(&capsules[i], &capsules[j], spec.size, stiffness, i < j);
                sum = [sum[0] + p[0], sum[1] + p[1]];
            }
        }
    }
    let len = dot(sum, sum).sqrt();
    if len > MAX_PUSH {
        sum = [sum[0] * MAX_PUSH / len, sum[1] * MAX_PUSH / len];
    }
    sum
}

/// Écart de chaque fille au centre du parent, le long de l'axe : chacune naît sur une moitié du bâtonnet.
pub fn division_offset(parent: &Bacterium) -> f32 {
    let s = shape(parent.energy, traits(parent.genome).division);
    0.5 * (s.half_len + s.radius)
}

// Modèle CPU de la liste libre, vérifié par `cargo test` ; le self-test contrôle ses invariants sur GPU.
#[cfg_attr(not(test), allow(dead_code))]
/// Mélange de l'état aléatoire de l'enfant (= bacteria.wgsl).
pub const CHILD_RNG_MIX: u32 = 0x9E37_79B9;

/// Division (passe des naissances) : `parent` est l'état après sa mise à jour, `rng` son état aléatoire.
/// Renvoie le parent (énergie divisée par deux, avancé d'une demi-moitié dans son cap), l'enfant (reculé
/// d'autant, angle opposé, génome muté, mémoire héritée) et les états aléatoires de l'enfant et du parent.
/// Taille de la boîte : `size`.
pub fn divide(
    parent: &Bacterium,
    rate: f32,
    rng: u32,
    size: u32,
) -> (Bacterium, Bacterium, u32, u32) {
    let mut state = rng;
    let genome = mutate(parent.genome, rate, &mut state);
    let energy = parent.energy * 0.5;
    let o = division_offset(parent);
    let (dx, dy) = (o * parent.angle.cos(), o * parent.angle.sin());
    let s = size as f32;
    let child = Bacterium {
        pos: [wrap(parent.pos[0] - dx, s), wrap(parent.pos[1] - dy, s)],
        angle: wrap(parent.angle + std::f32::consts::PI, std::f32::consts::TAU),
        energy,
        genome,
        memory: parent.memory,
    };
    (
        Bacterium {
            pos: [wrap(parent.pos[0] + dx, s), wrap(parent.pos[1] + dy, s)],
            energy,
            ..*parent
        },
        child,
        state ^ CHILD_RNG_MIX,
        state,
    )
}

/// Bactérie semée par le pinceau : rang `k` dans le tick, sel de la frame, emplacement reçu (différent à
/// chaque tick, d'où des bactéries différentes même avec le même sel), pinceau (x, y, rayon).
pub fn seed(k: u32, salt: u32, slot: u32, brush: [f32; 3], size: u32) -> (Bacterium, u32) {
    let mut rng = (k + 1).wrapping_mul(2_654_435_761)
        ^ salt.wrapping_mul(2_246_822_519)
        ^ slot.wrapping_mul(374_761_393);
    let radius = brush[2] * rand01(&mut rng).sqrt();
    let t = std::f32::consts::TAU * rand01(&mut rng);
    let s = size as f32;
    let pos = [
        wrap(brush[0] + radius * t.cos(), s),
        wrap(brush[1] + radius * t.sin(), s),
    ];
    let hue = ((rand01(&mut rng) * 16.0) as u32).min(15);
    let genome = with_gene(DEFAULT_GENOME, HUE, hue);
    let angle = std::f32::consts::TAU * rand01(&mut rng);
    (
        Bacterium {
            pos,
            angle,
            energy: SEED_ENERGY,
            genome,
            memory: 0.0,
        },
        rng,
    )
}

/// Simulation CPU de la liste libre du GPU : les morts empilent dans la passe de mise à jour, les
/// naissances dépilent dans une passe distincte, sans course.
#[derive(Clone, Debug)]
pub struct Pool {
    pub alive: Vec<bool>,
    pub free: Vec<u32>,
    pub high_water: u32,
}

#[cfg_attr(not(test), allow(dead_code))]
impl Pool {
    /// Pile initiale décroissante : les premiers emplacements dépilés sont les plus bas, ce qui garde
    /// le plus haut emplacement utilisé (borne du dispatch) proche de la population.
    pub fn new(capacity: u32) -> Self {
        Self {
            alive: vec![false; capacity as usize],
            free: (0..capacity).rev().collect(),
            high_water: 0,
        }
    }

    /// Passe de mise à jour : libère les emplacements des morts.
    pub fn die(&mut self, slots: &[u32]) {
        for &slot in slots {
            self.alive[slot as usize] = false;
            self.free.push(slot);
        }
    }

    /// Passe des naissances : un emplacement par demande, `None` si la liste libre est vide.
    pub fn birth(&mut self, requests: usize) -> Vec<Option<u32>> {
        (0..requests)
            .map(|_| {
                let slot = self.free.pop()?;
                self.alive[slot as usize] = true;
                self.high_water = self.high_water.max(slot + 1);
                Some(slot)
            })
            .collect()
    }

    pub fn alive_count(&self) -> usize {
        self.alive.iter().filter(|a| **a).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMS: BacteriaParams = BacteriaParams { move_cost: 0.01 };

    fn bacterium(genome: u32, energy: f32) -> Bacterium {
        Bacterium {
            pos: [10.5, 10.5],
            angle: 0.0,
            energy,
            genome,
            memory: 0.5,
        }
    }

    #[test]
    fn genes_aller_retour() {
        let mut g = 0;
        for i in 0..8 {
            g = with_gene(g, i, (i * 2 + 1) % 16);
        }
        for i in 0..8 {
            assert_eq!(gene(g, i), (i * 2 + 1) % 16, "gène {i}");
        }
        assert_eq!(gene(DEFAULT_GENOME, HUE), 8);
        assert_eq!(with_gene(0xFFFF_FFFF, SPEED, 0), 0xFFFF_FFF0);
    }

    #[test]
    fn mutation_bornee_d_une_unite_et_deterministe() {
        let mut changed = false;
        for seed in 0..200u32 {
            let genome = if seed % 2 == 0 { 0 } else { 0xFFFF_FFFF };
            let (mut s1, mut s2) = (seed * 7919 + 1, seed * 7919 + 1);
            let m = mutate(genome, 0.5, &mut s1);
            assert_eq!(m, mutate(genome, 0.5, &mut s2));
            for i in 0..8 {
                let (a, b) = (gene(genome, i) as i32, gene(m, i) as i32);
                assert!((a - b).abs() <= 1 && (0..16).contains(&b));
                changed |= a != b;
            }
        }
        assert!(changed, "aucune mutation sur 200 tirages à 50 %");
        let mut s = 99;
        assert_eq!(mutate(0x1234_5678, 0.0, &mut s), 0x1234_5678);
    }

    #[test]
    fn culbute_freinee_par_le_nutriment_et_bornee() {
        let weak = traits(with_gene(DEFAULT_GENOME, AFFINITY, 2));
        let strong = traits(with_gene(DEFAULT_GENOME, AFFINITY, 15));
        let flat = tumble_probability(&strong, 0.0);
        let rising = tumble_probability(&strong, 0.01);
        assert!(rising < flat, "{rising} {flat}");
        assert!(tumble_probability(&strong, 0.01) < tumble_probability(&weak, 0.01));
        for gain in [-10.0, -0.1, 0.0, 0.1, 10.0] {
            let p = tumble_probability(&strong, gain);
            assert!((0.0..=1.0).contains(&p), "{gain} {p}");
        }
        assert_eq!(tumble_probability(&strong, -1.0), flat); // une baisse ne freine pas
    }

    #[test]
    fn nutrition_proportionnelle_a_l_excedent_de_nutriment() {
        // Le canal R porte l'excédent de nutriment au-dessus du niveau de base (0 au repos) : seules les
        // sources posées au pinceau nourrissent, le fond de la boîte non.
        let t = traits(DEFAULT_GENOME);
        let eat = |e: f32| {
            step_bacterium(
                &bacterium(DEFAULT_GENOME, 1.0),
                [0.0, 0.0],
                e,
                0.0,
                &PARAMS,
                64,
                &mut 1,
            )
            .2
        };
        assert_eq!(eat(0.0), 0.0);
        assert_eq!(eat(-0.5), 0.0);
        assert!((eat(0.5) - 0.5 * t.efficiency).abs() < 1e-6, "{}", eat(0.5));
        assert!((eat(1.0) - 2.0 * eat(0.5)).abs() < 1e-6);
        let (b, _, _) = step_bacterium(
            &bacterium(DEFAULT_GENOME, 1.0),
            [0.0, 0.0],
            0.5,
            0.0,
            &PARAMS,
            64,
            &mut 1,
        );
        let expected = 1.0 + 0.5 * t.efficiency - PARAMS.move_cost * t.speed;
        assert!((b.energy - expected).abs() < 1e-6, "{}", b.energy);
        assert_eq!(b.memory, 0.5);
    }

    #[test]
    fn division_energie_partagee_enfant_oppose_et_mute() {
        let parent = Bacterium {
            pos: [5.0, 6.0],
            angle: 1.0,
            energy: 2.0,
            genome: DEFAULT_GENOME,
            memory: 0.3,
        };
        let (p, child, child_rng, parent_rng) = divide(&parent, 0.0, 42, 64);
        assert_eq!((p.energy, child.energy), (1.0, 1.0));
        // Les filles sont sur les deux moitiés du bâtonnet, de part et d'autre du centre du parent.
        let o = division_offset(&parent);
        assert!((child.pos[0] - (5.0 - o * 1f32.cos())).abs() < 1e-5);
        assert!((p.pos[1] - (6.0 + o * 1f32.sin())).abs() < 1e-5);
        assert!((child.angle - (1.0 + std::f32::consts::PI)).abs() < 1e-6);
        assert_eq!((child.genome, child.memory), (DEFAULT_GENOME, 0.3)); // sans mutation
        assert_eq!(child_rng, parent_rng ^ CHILD_RNG_MIX);
        let mut s = 42;
        let _ = mutate(DEFAULT_GENOME, 0.0, &mut s);
        assert_eq!(parent_rng, s); // le parent a consommé les tirages de la mutation
        let (_, mutated, ..) = divide(&parent, 1.0, 42, 64);
        assert_ne!(mutated.genome, DEFAULT_GENOME);
    }

    #[test]
    fn ensemencement_dans_le_disque_avec_energie_de_depart() {
        for k in 0..50 {
            let (b, _) = seed(k, 7, 100 + k, [30.0, 40.0, 10.0], 128);
            let d = ((b.pos[0] - 30.0).powi(2) + (b.pos[1] - 40.0).powi(2)).sqrt();
            assert!(d <= 10.0 + 1e-4, "{d}");
            assert_eq!(b.energy, SEED_ENERGY);
            assert_eq!(
                b.genome & !(0xF << (4 * HUE)),
                DEFAULT_GENOME & !(0xF << (4 * HUE))
            );
        }
        // Le même rang k dans deux ticks (emplacements différents) ne donne pas la même bactérie.
        assert_ne!(
            seed(3, 7, 10, [30.0, 40.0, 10.0], 128).0,
            seed(3, 7, 11, [30.0, 40.0, 10.0], 128).0
        );
    }

    #[test]
    fn deplacement_a_la_vitesse_du_genome() {
        let t = traits(DEFAULT_GENOME);
        // La distance parcourue ne dépend pas de la culbute (seul l'angle change) : elle vaut la vitesse.
        let (b, _, _) = step_bacterium(
            &bacterium(DEFAULT_GENOME, 1.0),
            [0.0, 0.0],
            1.0,
            0.0,
            &PARAMS,
            64,
            &mut 3,
        );
        let d = ((b.pos[0] - 10.5).powi(2) + (b.pos[1] - 10.5).powi(2)).sqrt();
        assert!((d - t.speed).abs() < 1e-4, "{d} {}", t.speed);
    }

    #[test]
    fn issues_mort_division_et_toxine() {
        let threshold = traits(DEFAULT_GENOME).division;
        let (_, fate, _) = step_bacterium(
            &bacterium(DEFAULT_GENOME, 0.001),
            [0.0, 0.0],
            0.0,
            0.0,
            &PARAMS,
            64,
            &mut 1,
        );
        assert_eq!(fate, Fate::Die);
        let (_, fate, _) = step_bacterium(
            &bacterium(DEFAULT_GENOME, threshold + 0.5),
            [0.0, 0.0],
            1.0,
            0.0,
            &PARAMS,
            64,
            &mut 1,
        );
        assert_eq!(fate, Fate::Divide);
        // Toxine maximale : morte sans résistance, épargnée avec la résistance 15.
        let fragile = with_gene(DEFAULT_GENOME, RESISTANCE, 0);
        let immune = with_gene(DEFAULT_GENOME, RESISTANCE, 15);
        for seed in 1..50 {
            let (_, f, _) = step_bacterium(
                &bacterium(fragile, 1.0),
                [0.0, 0.0],
                1.0,
                1.0,
                &PARAMS,
                64,
                &mut { seed },
            );
            assert_eq!(f, Fate::Die, "graine {seed}");
            let (_, f, _) = step_bacterium(
                &bacterium(immune, 1.0),
                [0.0, 0.0],
                1.0,
                1.0,
                &PARAMS,
                64,
                &mut { seed },
            );
            assert_ne!(f, Fate::Die, "graine {seed}");
        }
    }

    #[test]
    fn liste_libre_sans_double_attribution() {
        let mut pool = Pool::new(8);
        let first = pool.birth(5);
        let slots: Vec<u32> = first.iter().map(|s| s.unwrap()).collect();
        assert_eq!(slots, vec![0, 1, 2, 3, 4]); // les plus bas d'abord
        assert_eq!(pool.high_water, 5);
        pool.die(&[1, 3]);
        assert_eq!(pool.alive_count(), 3);
        let second = pool.birth(6);
        let got: Vec<u32> = second.iter().flatten().copied().collect();
        assert_eq!(got.len(), 5, "8 places : 3 vivantes, 5 libres"); // une naissance annulée
        assert!(second.iter().any(Option::is_none));
        // Les 5 nouvelles places sont distinctes et toutes étaient libres : 3 survivantes + 5 = 8.
        let mut new_slots = got.clone();
        new_slots.sort_unstable();
        new_slots.dedup();
        assert_eq!(new_slots.len(), 5);
        assert!(new_slots.iter().all(|s| ![0, 2, 4].contains(s)));
        assert_eq!(pool.alive_count(), 8);
        assert!(pool.free.is_empty());
        assert_eq!(pool.high_water, 8);
    }

    #[test]
    fn comptabilite_vivants_plus_libres_egale_capacite() {
        let mut pool = Pool::new(64);
        let mut state = 5u32;
        for _ in 0..100 {
            let alive: Vec<u32> = (0..64).filter(|&i| pool.alive[i as usize]).collect();
            let dead: Vec<u32> = alive
                .into_iter()
                .filter(|_| rand01(&mut state) < 0.3)
                .collect();
            pool.die(&dead);
            pool.birth((rand01(&mut state) * 20.0) as usize);
            assert_eq!(pool.alive_count() + pool.free.len(), 64);
            let mut free = pool.free.clone();
            free.sort_unstable();
            free.dedup();
            assert_eq!(free.len(), pool.free.len(), "doublon dans la liste libre");
            assert!(free.iter().all(|&s| !pool.alive[s as usize]));
        }
    }

    fn cap(center: [f32; 2], angle: f32, half_len: f32) -> Capsule {
        Capsule {
            center,
            dir: [angle.cos(), angle.sin()],
            half_len,
        }
    }

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5
    }

    #[test]
    fn points_les_plus_proches_de_deux_segments() {
        // Croisés en X : ils se touchent au centre.
        let (p, q) = closest_points([-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]);
        assert!(close(p, [0.0, 0.0]) && close(q, [0.0, 0.0]), "{p:?} {q:?}");
        // Parallèles décalés : distance 2, n'importe quel couple en face, à la verticale.
        let (p, q) = closest_points([0.0, 0.0], [4.0, 0.0], [1.0, 2.0], [3.0, 2.0]);
        assert!(
            (p[1], q[1]) == (0.0, 2.0) && (p[0] - q[0]).abs() < 1e-5,
            "{p:?} {q:?}"
        );
        // En T : le bout du second contre le milieu du premier.
        let (p, q) = closest_points([-2.0, 0.0], [2.0, 0.0], [0.5, 1.0], [0.5, 3.0]);
        assert!(close(p, [0.5, 0.0]) && close(q, [0.5, 1.0]), "{p:?} {q:?}");
        // Bout à bout dans l'axe.
        let (p, q) = closest_points([0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [5.0, 0.0]);
        assert!(close(p, [1.0, 0.0]) && close(q, [3.0, 0.0]), "{p:?} {q:?}");
        // Segment réduit à un point.
        let (p, q) = closest_points([0.0, 0.0], [0.0, 0.0], [-1.0, 1.0], [1.0, 1.0]);
        assert!(close(p, [0.0, 0.0]) && close(q, [0.0, 1.0]), "{p:?} {q:?}");
    }

    #[test]
    fn capsule_de_la_forme_dessinee() {
        let b = Bacterium {
            pos: [3.0, 4.0],
            angle: 0.5,
            energy: 10.0,
            genome: DEFAULT_GENOME,
            memory: 0.0,
        };
        let c = capsule(&b);
        assert_eq!(c.center, b.pos);
        assert!(close(c.dir, [0.5f32.cos(), 0.5f32.sin()]));
        assert_eq!(
            c.half_len,
            shape(b.energy, traits(b.genome).division).half_len
        );
    }

    #[test]
    fn deux_capsules_qui_se_recouvrent_s_ecartent_symetriquement() {
        let k = 0.8;
        // Côte à côte, axes parallèles, à 0.6 l'une de l'autre : recouvrement 1 - 0.6 = 0.4.
        let a = cap([10.0, 10.0], 0.0, 1.0);
        let b = cap([10.0, 10.6], 0.0, 1.0);
        let pa = pair_push(&a, &b, 64.0, k, true);
        let pb = pair_push(&b, &a, 64.0, k, false);
        assert!(close(pa, [0.0, -k * 0.4 / 2.0]), "{pa:?}");
        assert!(close(pb, [-pa[0], -pa[1]]), "{pb:?}");
        // Sans contact, aucune poussée.
        let far = cap([10.0, 11.2], 0.0, 1.0);
        assert_eq!(pair_push(&a, &far, 64.0, k, true), [0.0, 0.0]);
        // Raideur nulle : répulsion coupée.
        assert_eq!(pair_push(&a, &b, 64.0, 0.0, true), [0.0, 0.0]);
        // À travers le bord du tore.
        let edge = cap([0.2, 10.0], std::f32::consts::FRAC_PI_2, 1.0);
        let other = cap([63.6, 10.0], std::f32::consts::FRAC_PI_2, 1.0);
        let pe = pair_push(&edge, &other, 64.0, k, true);
        assert!(pe[0] > 0.0 && pe[1].abs() < 1e-5, "{pe:?}");
    }

    #[test]
    fn batonnets_croises_ecartes_selon_les_centres() {
        // Deux bâtonnets en croix, centres décalés de 0.3 en x : leurs segments se coupent.
        let a = cap([10.0, 10.0], 0.0, 1.0);
        let b = cap([10.3, 10.0], std::f32::consts::FRAC_PI_2, 1.0);
        let p = pair_push(&a, &b, 64.0, 1.0, true);
        assert!(p[0] < 0.0 && p[1].abs() < 1e-6, "{p:?}");
        assert!((p[0] + 0.5).abs() < 1e-5, "recouvrement total : {p:?}");
    }

    #[test]
    fn axes_confondus_separes_dans_les_deux_sens() {
        let a = cap([5.0, 5.0], 0.3, 1.0);
        let pa = pair_push(&a, &a, 64.0, 1.0, true);
        let pb = pair_push(&a, &a, 64.0, 1.0, false);
        assert!(pa[0].hypot(pa[1]) > 0.0);
        assert!(close(pb, [-pa[0], -pa[1]]));
        // Perpendiculaire à l'axe.
        assert!((pa[0] * a.dir[0] + pa[1] * a.dir[1]).abs() < 1e-5);
    }

    #[test]
    fn poussee_totale_bornee_et_limitee_aux_voisins() {
        let size = 64;
        let spec = Spec::new(size, GRID_CASE);
        // Une capsule au milieu d'un paquet de dix autres presque confondues, et une lointaine.
        let mut caps = vec![cap([20.0, 20.0], 0.0, 1.0)];
        for i in 0..10 {
            caps.push(cap([20.0 + 0.01 * i as f32, 20.05], 0.1 * i as f32, 1.5));
        }
        caps.push(cap([50.0, 50.0], 0.0, 1.0));
        let keys: Vec<u32> = caps.iter().map(|c| spec.key(c.center)).collect();
        let grid = crate::sim::grid::build(&keys, spec.cases());
        let p = total_push(0, &caps, &keys, &grid, &spec, 1.0);
        assert!((p[0].hypot(p[1]) - MAX_PUSH).abs() < 1e-5, "{p:?}");
        assert_eq!(total_push(11, &caps, &keys, &grid, &spec, 1.0), [0.0, 0.0]);
        // Une seule voisine : la poussée de la paire, non bornée.
        let pair = [caps[0], cap([20.0, 20.7], 0.0, 1.0)];
        let keys2: Vec<u32> = pair.iter().map(|c| spec.key(c.center)).collect();
        let grid2 = crate::sim::grid::build(&keys2, spec.cases());
        let expected = pair_push(&pair[0], &pair[1], size as f32, 1.0, true);
        assert!(close(
            total_push(0, &pair, &keys2, &grid2, &spec, 1.0),
            expected
        ));
    }

    #[test]
    fn poussee_appliquee_avant_le_deplacement() {
        let t = traits(DEFAULT_GENOME);
        let b = bacterium(DEFAULT_GENOME, 1.0);
        let (still, _, _) = step_bacterium(&b, [0.0, 0.0], 1.0, 0.0, &PARAMS, 64, &mut 3);
        let (pushed, _, _) = step_bacterium(&b, [0.25, -0.1], 1.0, 0.0, &PARAMS, 64, &mut 3);
        assert!((pushed.pos[0] - still.pos[0] - 0.25).abs() < 1e-5);
        assert!((pushed.pos[1] - still.pos[1] + 0.1).abs() < 1e-5);
        // La poussée ne coûte pas d'énergie (le déplacement propre, si).
        assert_eq!(pushed.energy, still.energy);
        assert!(t.speed > 0.0);
    }

    #[test]
    fn les_filles_naissent_sur_les_deux_moities_du_batonnet() {
        let parent = Bacterium {
            pos: [30.0, 30.0],
            angle: 0.9,
            // Juste au-dessus du seuil, comme une vraie division (le parent est au plus long).
            energy: 1.05 * traits(DEFAULT_GENOME).division,
            genome: DEFAULT_GENOME,
            memory: 0.0,
        };
        let s = shape(parent.energy, traits(parent.genome).division);
        assert!((division_offset(&parent) - 0.5 * (s.half_len + s.radius)).abs() < 1e-6);
        let (p, child, ..) = divide(&parent, 0.0, 7, 64);
        let (ca, cb) = (capsule(&p), capsule(&child));
        // Les filles sont à l'écart l'une de l'autre, le long de l'axe, et ne se recouvrent pas plus que
        // l'épaisseur d'un rayon.
        let (x, y) = closest_points(
            [
                ca.center[0] - ca.dir[0] * ca.half_len,
                ca.center[1] - ca.dir[1] * ca.half_len,
            ],
            [
                ca.center[0] + ca.dir[0] * ca.half_len,
                ca.center[1] + ca.dir[1] * ca.half_len,
            ],
            [
                cb.center[0] - cb.dir[0] * cb.half_len,
                cb.center[1] - cb.dir[1] * cb.half_len,
            ],
            [
                cb.center[0] + cb.dir[0] * cb.half_len,
                cb.center[1] + cb.dir[1] * cb.half_len,
            ],
        );
        let gap = (x[0] - y[0]).hypot(x[1] - y[1]);
        assert!(gap >= RADIUS - 1e-4, "{gap}");
        let mid = [
            (p.pos[0] + child.pos[0]) / 2.0,
            (p.pos[1] + child.pos[1]) / 2.0,
        ];
        assert!(close(mid, parent.pos), "{mid:?}");
        // Le parent avance dans son cap, l'enfant (cap opposé) recule.
        let ahead = (p.pos[0] - parent.pos[0]) * parent.angle.cos()
            + (p.pos[1] - parent.pos[1]) * parent.angle.sin();
        assert!(ahead > 0.0);
    }
}
