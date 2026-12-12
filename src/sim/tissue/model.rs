//! Référence CPU des tissus : cellules en disques mous (répulsion au contact, adhésion dans un même organisme,
//! régime sur-amorti), croissance, division perpendiculaire au gradient de A, différenciation par seuils de B
//! (drapeau français de Wolpert), sécrétion de B, énergie tirée de A et apoptose. `tissue.wgsl` reproduit ces
//! calculs (même ordre des tirages aléatoires).

use crate::sim::grid::{Grid, Spec};

/// Capacité de la population (emplacements).
pub const CAPACITY: u32 = 1 << 15;
/// Taille des cases de la grille des tissus : la plus grande portée de l'adhésion,
/// `ADHESION_RANGE x 2 x DIVIDE_RADIUS`, arrondie au-dessus.
pub const GRID_CASE: u32 = 8;

/// Types de cellule. La souche garde son type jusqu'à sa première division.
pub const STEM: u32 = 0;
/// Bord (épithélium) : peu de B, loin du cœur de l'organisme.
pub const EPITHELIUM: u32 = 1;
/// Tige : B intermédiaire.
pub const STALK: u32 = 2;
/// Cœur : beaucoup de B.
pub const CORE: u32 = 3;
pub const KINDS: usize = 4;

/// Rayon de la cellule souche posée au pinceau, et rayon où une cellule se divise.
pub const STEM_RADIUS: f32 = 2.5;
pub const DIVIDE_RADIUS: f32 = 3.0;
/// L'adhésion agit jusqu'à `ADHESION_RANGE x (ri + rj)`.
pub const ADHESION_RANGE: f32 = 1.25;
/// Vitesse par unité de force (régime sur-amorti : la viscosité absorbe l'inertie) et déplacement maximal.
pub const MOBILITY: f32 = 0.5;
pub const MAX_STEP: f32 = 0.5;
/// Énergie tirée d'une unité de A par tick, énergie maximale, et énergie au-dessus de laquelle la cellule
/// grandit.
pub const EAT: f32 = 0.004;
pub const ENERGY_MAX: f32 = 1.0;
pub const GROW_ENERGY: f32 = 0.5;
/// Probabilité de mort par tick et par unité de toxine.
pub const TOXIN_KILL: f32 = 0.05;
/// Virgule fixe de la sécrétion de B.
pub const SECRETE_SCALE: f32 = 65536.0;
/// Croissance relative selon le type : le cœur se divise lentement, le bord vite.
pub const GROWTH_RATE: [f32; KINDS] = [1.0, 1.2, 1.0, 0.4];
/// Adhésion relative entre deux types (symétrique) : forte entre cellules du même type.
pub const ADHESION: [[f32; KINDS]; KINDS] = [
    [1.0, 0.6, 0.6, 0.6],
    [0.6, 1.0, 0.5, 0.3],
    [0.6, 0.5, 1.0, 0.5],
    [0.6, 0.3, 0.5, 1.0],
];
/// Mélange de l'état aléatoire de la fille (comme les bactéries).
pub const CHILD_RNG_MIX: u32 = 0x9E37_79B9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub pos: [f32; 2],
    pub radius: f32,
    pub energy: f32,
    pub kind: u32,
    /// Numéro de l'organisme (une cellule souche posée = un organisme).
    pub organism: u32,
}

/// Réglages des tissus (panneau et presets).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueParams {
    /// Répulsion par unité de recouvrement.
    pub stiffness: f32,
    /// Adhésion par unité d'écart au-delà du contact.
    pub adhesion: f32,
    /// Croissance du rayon par tick.
    pub growth: f32,
    /// B sécrété par cellule et par tick.
    pub secretion: f32,
    /// Seuils du drapeau français sur B : sous `low`, bord ; au-dessus de `high`, cœur ; entre les deux, tige.
    pub low: f32,
    pub high: f32,
    /// Énergie dépensée par tick.
    pub upkeep: f32,
}

impl Default for TissueParams {
    fn default() -> Self {
        Self {
            stiffness: 0.3,
            adhesion: 0.15,
            growth: 0.01,
            secretion: 0.02,
            low: 0.05,
            high: 0.15,
            upkeep: 0.002,
        }
    }
}

/// Type d'une cellule différenciée selon B (drapeau français).
pub fn kind_for(b: f32, low: f32, high: f32) -> u32 {
    let _ = (b, low, high);
    STEM
}

/// Force reçue par `a` de la part de `b` sur une boîte torique de côté `size`. `a_first` (l'emplacement de
/// `a` est le plus petit) oriente la séparation de deux cellules confondues.
pub fn pair_force(a: &Cell, b: &Cell, size: f32, p: &TissueParams, a_first: bool) -> [f32; 2] {
    let _ = (a, b, size, p, a_first);
    [0.0; 2]
}

/// Vitesse de l'emplacement `i` : `MOBILITY x` somme des forces de ses voisins de la grille, bornée à
/// MAX_STEP.
pub fn velocity(
    i: usize,
    cells: &[Cell],
    keys: &[u32],
    grid: &Grid,
    spec: &Spec,
    p: &TissueParams,
) -> [f32; 2] {
    let _ = (i, cells, keys, grid, spec, p);
    [0.0; 2]
}

/// Ce qu'une cellule lit dans le milieu, à la cellule de simulation qui contient son centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub a: f32,
    pub b: f32,
    pub toxin: f32,
    /// Gradient de A par différences centrées (repli torique).
    pub grad_a: [f32; 2],
}

/// Lecture du milieu (champs `size` x `size`) au centre `pos`.
pub fn sample(a: &[f32], b: &[f32], toxin: &[f32], size: u32, pos: [f32; 2]) -> Sample {
    let _ = (a, b, toxin, size, pos);
    Sample {
        a: 0.0,
        b: 0.0,
        toxin: 0.0,
        grad_a: [0.0; 2],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Live,
    Divide,
    Die,
}

/// Un tick : déplacement de `vel` (calculée avant, `velocity`), type selon B, énergie, croissance, issue.
/// Renvoie aussi le B sécrété (0 si la cellule meurt). Un tirage : la toxine.
pub fn step_cell(
    c: &Cell,
    vel: [f32; 2],
    s: &Sample,
    p: &TissueParams,
    size: u32,
    rng: &mut u32,
) -> (Cell, Fate, f32) {
    let _ = (vel, s, p, size, rng);
    (*c, Fate::Live, 0.0)
}

/// Axe le long duquel les deux filles se séparent : perpendiculaire au gradient de A, ou tiré au hasard
/// (`roll` dans [0, 1)) si le gradient est presque nul.
pub fn division_axis(grad: [f32; 2], roll: f32) -> [f32; 2] {
    let _ = (grad, roll);
    [1.0, 0.0]
}

/// Division (passe des naissances) : deux filles de même aire totale, de part et d'autre du centre le long de
/// `division_axis`. Une souche se différencie à cette occasion. Renvoie le parent, la fille, et les états
/// aléatoires de la fille et du parent.
pub fn divide(
    c: &Cell,
    s: &Sample,
    p: &TissueParams,
    size: u32,
    rng: u32,
) -> (Cell, Cell, u32, u32) {
    let _ = (s, p, size);
    (*c, *c, rng, rng)
}

/// Cellule souche posée au pinceau.
pub fn stem(pos: [f32; 2], organism: u32) -> Cell {
    Cell {
        pos,
        radius: 0.0,
        energy: 0.0,
        kind: STEM,
        organism,
    }
}

/// Sécrétion d'une cellule en virgule fixe (comme l'`atomicAdd` du GPU).
pub fn secretion_fixed(amount: f32) -> u32 {
    let _ = amount;
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::grid::build;
    use crate::sim::medium::gray_scott::{Fields, FieldsMut, Params, secrete_tick, step_full};
    use crate::sim::medium::presets::{DA, DB};
    use crate::sim::microbes::physarum::rand01;

    const P: TissueParams = TissueParams {
        stiffness: 0.3,
        adhesion: 0.15,
        growth: 0.01,
        secretion: 0.02,
        low: 0.05,
        high: 0.15,
        upkeep: 0.002,
    };

    fn cell(pos: [f32; 2], radius: f32, kind: u32, organism: u32) -> Cell {
        Cell {
            pos,
            radius,
            energy: 0.8,
            kind,
            organism,
        }
    }

    fn flat(a: f32, b: f32) -> Sample {
        Sample {
            a,
            b,
            toxin: 0.0,
            grad_a: [0.0, 0.0],
        }
    }

    #[test]
    fn drapeau_francais_trois_bandes() {
        assert_eq!(kind_for(0.0, 0.05, 0.15), EPITHELIUM);
        assert_eq!(kind_for(0.049, 0.05, 0.15), EPITHELIUM);
        assert_eq!(kind_for(0.05, 0.05, 0.15), STALK);
        assert_eq!(kind_for(0.15, 0.05, 0.15), STALK);
        assert_eq!(kind_for(0.151, 0.05, 0.15), CORE);
    }

    #[test]
    fn forces_repos_contact_et_adhesion() {
        let a = cell([10.0, 10.0], 2.0, CORE, 1);
        // Au repos (contact exact) : aucune force.
        let rest = cell([14.0, 10.0], 2.0, CORE, 1);
        assert_eq!(pair_force(&a, &rest, 64.0, &P, true), [0.0, 0.0]);
        // Recouvrement de 1 : répulsion vers -x, raideur x 1.
        let over = cell([13.0, 10.0], 2.0, CORE, 1);
        let f = pair_force(&a, &over, 64.0, &P, true);
        assert!((f[0] + P.stiffness).abs() < 1e-6 && f[1] == 0.0, "{f:?}");
        // Écart de 0.5 au-delà du contact, même organisme : attraction vers +x.
        let near = cell([14.5, 10.0], 2.0, CORE, 1);
        let f = pair_force(&a, &near, 64.0, &P, true);
        let expected = P.adhesion * ADHESION[CORE as usize][CORE as usize] * 0.5;
        assert!((f[0] - expected).abs() < 1e-6, "{f:?}");
        // Autre organisme : pas d'adhésion (mais la répulsion reste).
        let stranger = cell([14.5, 10.0], 2.0, CORE, 2);
        assert_eq!(pair_force(&a, &stranger, 64.0, &P, true), [0.0, 0.0]);
        let f = pair_force(&a, &cell([13.0, 10.0], 2.0, CORE, 2), 64.0, &P, true);
        assert!(f[0] < 0.0);
        // Hors de portée de l'adhésion.
        let far = cell([15.1, 10.0], 2.0, CORE, 1);
        assert_eq!(pair_force(&a, &far, 64.0, &P, true), [0.0, 0.0]);
        // Symétrie, y compris à travers le bord du tore et pour deux cellules confondues.
        let e = cell([0.5, 5.0], 2.0, STALK, 1);
        let w = cell([62.0, 5.5], 2.0, EPITHELIUM, 1);
        let (fe, fw) = (
            pair_force(&e, &w, 64.0, &P, true),
            pair_force(&w, &e, 64.0, &P, false),
        );
        assert!(fe[0] > 0.0, "{fe:?}");
        assert!((fe[0] + fw[0]).abs() < 1e-6 && (fe[1] + fw[1]).abs() < 1e-6);
        let (f1, f2) = (
            pair_force(&a, &a, 64.0, &P, true),
            pair_force(&a, &a, 64.0, &P, false),
        );
        assert!(f1[0].hypot(f1[1]) > 0.0);
        assert!((f1[0] + f2[0]).abs() < 1e-6 && (f1[1] + f2[1]).abs() < 1e-6);
    }

    #[test]
    fn vitesse_somme_des_voisins_bornee() {
        let spec = Spec::new(64, GRID_CASE);
        let mut cells = vec![cell([20.0, 20.0], 2.5, CORE, 1)];
        for i in 0..8 {
            cells.push(cell([20.0 + 0.05 * i as f32, 20.1], 2.5, CORE, 1));
        }
        cells.push(cell([50.0, 50.0], 2.5, CORE, 1));
        let keys: Vec<u32> = cells.iter().map(|c| spec.key(c.pos)).collect();
        let grid = build(&keys, spec.cases());
        let v = velocity(0, &cells, &keys, &grid, &spec, &P);
        assert!((v[0].hypot(v[1]) - MAX_STEP).abs() < 1e-5, "{v:?}");
        assert_eq!(velocity(9, &cells, &keys, &grid, &spec, &P), [0.0, 0.0]);
        let two = [cells[0], cell([24.0, 20.0], 2.5, CORE, 1)];
        let keys2: Vec<u32> = two.iter().map(|c| spec.key(c.pos)).collect();
        let grid2 = build(&keys2, spec.cases());
        let f = pair_force(&two[0], &two[1], 64.0, &P, true);
        let v = velocity(0, &two, &keys2, &grid2, &spec, &P);
        assert!((v[0] - MOBILITY * f[0]).abs() < 1e-6 && (v[1] - MOBILITY * f[1]).abs() < 1e-6);
    }

    #[test]
    fn lecture_du_milieu_et_gradient_replie() {
        let n = 16u32;
        let a: Vec<f32> = (0..n * n).map(|i| (i % n) as f32 * 0.1).collect(); // A croît en x
        let b = vec![0.3; (n * n) as usize];
        let g = vec![0.0; (n * n) as usize];
        let s = sample(&a, &b, &g, n, [5.7, 3.2]);
        assert!((s.a - 0.5).abs() < 1e-6 && s.b == 0.3);
        assert!(
            (s.grad_a[0] - 0.1).abs() < 1e-6 && s.grad_a[1].abs() < 1e-6,
            "{s:?}"
        );
        // Au bord gauche, le voisin de gauche est la colonne 15 (A = 1.5) : (0.1 - 1.5) / 2.
        let edge = sample(&a, &b, &g, n, [0.2, 3.0]);
        assert!((edge.grad_a[0] + 0.7).abs() < 1e-6, "{edge:?}");
    }

    #[test]
    fn energie_croissance_et_issues() {
        let c = cell([10.0, 10.0], 2.0, EPITHELIUM, 1);
        // Riche en A : gagne de l'énergie, grandit, prend le type de son B, sécrète.
        let (n, fate, secreted) = step_cell(&c, [0.2, 0.0], &flat(1.0, 0.2), &P, 64, &mut 1);
        assert_eq!(fate, Fate::Live);
        assert!((n.energy - (0.8 + EAT - P.upkeep)).abs() < 1e-6);
        assert!((n.radius - (2.0 + P.growth * GROWTH_RATE[CORE as usize])).abs() < 1e-6);
        assert_eq!(n.kind, CORE);
        assert!((n.pos[0] - 10.2).abs() < 1e-6);
        assert_eq!(secreted, P.secretion);
        // Énergie bornée.
        let full = Cell {
            energy: ENERGY_MAX,
            ..c
        };
        assert_eq!(
            step_cell(&full, [0.0; 2], &flat(1.0, 0.0), &P, 64, &mut 1)
                .0
                .energy,
            ENERGY_MAX
        );
        // Sous GROW_ENERGY : ne grandit pas.
        let weak = Cell { energy: 0.3, ..c };
        assert_eq!(
            step_cell(&weak, [0.0; 2], &flat(1.0, 0.0), &P, 64, &mut 1)
                .0
                .radius,
            2.0
        );
        // Apoptose : plus d'énergie (A épuisé).
        let starving = Cell { energy: 0.001, ..c };
        let (_, fate, secreted) = step_cell(&starving, [0.0; 2], &flat(0.0, 0.0), &P, 64, &mut 1);
        assert_eq!((fate, secreted), (Fate::Die, 0.0));
        // Division au rayon de division.
        let big = Cell {
            radius: DIVIDE_RADIUS - 0.001,
            energy: 0.9,
            ..c
        };
        assert_eq!(
            step_cell(&big, [0.0; 2], &flat(1.0, 0.0), &P, 64, &mut 1).1,
            Fate::Divide
        );
        // Une souche garde son type.
        let s = Cell { kind: STEM, ..c };
        assert_eq!(
            step_cell(&s, [0.0; 2], &flat(1.0, 0.3), &P, 64, &mut 1)
                .0
                .kind,
            STEM
        );
        // Toxine maximale : meurt avec la probabilité TOXIN_KILL par tick.
        let mut deaths = 0;
        for seed in 1..2001u32 {
            let toxic = Sample {
                toxin: 1.0,
                ..flat(1.0, 0.0)
            };
            if step_cell(&c, [0.0; 2], &toxic, &P, 64, &mut { seed }).1 == Fate::Die {
                deaths += 1;
            }
        }
        let rate = deaths as f32 / 2000.0;
        assert!((rate - TOXIN_KILL).abs() < 0.02, "{rate}");
    }

    #[test]
    fn axe_de_division_perpendiculaire_au_gradient() {
        let axis = division_axis([3.0, 4.0], 0.5);
        assert!((axis[0] * 3.0 + axis[1] * 4.0).abs() < 1e-6);
        assert!((axis[0].hypot(axis[1]) - 1.0).abs() < 1e-6);
        // Gradient nul : axe tiré au hasard, unitaire.
        let a = division_axis([0.0, 0.0], 0.25);
        assert!(a[0].abs() < 1e-6 && (a[1] - 1.0).abs() < 1e-6, "{a:?}");
    }

    #[test]
    fn division_aire_conservee_et_filles_sur_l_axe() {
        let c = Cell {
            kind: STEM,
            ..cell([30.0, 30.0], DIVIDE_RADIUS, STEM, 4)
        };
        let s = Sample {
            grad_a: [0.0, 0.2],
            ..flat(1.0, 0.2)
        };
        let (p, child, child_rng, parent_rng) = divide(&c, &s, &P, 64, 77);
        let area = |r: f32| r * r;
        assert!((area(p.radius) + area(child.radius) - area(c.radius)).abs() < 1e-4);
        assert_eq!(p.radius, child.radius);
        // Gradient selon y : les filles s'écartent selon x, de part et d'autre du centre.
        assert!((p.pos[1] - 30.0).abs() < 1e-5 && (child.pos[1] - 30.0).abs() < 1e-5);
        assert!((p.pos[0] - 30.0 + child.pos[0] - 30.0).abs() < 1e-5);
        assert!((p.pos[0] - child.pos[0]).abs() > 0.5);
        assert_eq!((p.energy, child.energy), (c.energy / 2.0, c.energy / 2.0));
        // La souche se différencie ; l'organisme est hérité.
        assert_eq!((p.kind, child.kind), (CORE, CORE));
        assert_eq!((p.organism, child.organism), (4, 4));
        assert_eq!(child_rng, parent_rng ^ CHILD_RNG_MIX);
        // Une cellule déjà différenciée garde son type à la division.
        let e = cell([30.0, 30.0], DIVIDE_RADIUS, EPITHELIUM, 4);
        assert_eq!(divide(&e, &s, &P, 64, 77).1.kind, EPITHELIUM);
    }

    #[test]
    fn souche_et_secretion_en_virgule_fixe() {
        let s = stem([3.0, 4.0], 9);
        assert_eq!(
            (s.radius, s.energy, s.kind, s.organism),
            (STEM_RADIUS, ENERGY_MAX, STEM, 9)
        );
        assert_eq!(secretion_fixed(0.02), (0.02 * SECRETE_SCALE + 0.5) as u32);
        assert_eq!(secretion_fixed(0.0), 0);
    }

    /// Simulation CPU complète : milieu de Gray-Scott, grille, forces, tick des cellules, divisions,
    /// sécrétion. Elle traduit le « fait quand » de l'étape 6.
    fn grow_organism(size: u32, ticks: u32, substeps: u32) -> Vec<Cell> {
        let n = (size * size) as usize;
        let (mut a, mut b) = (vec![1.0; n], vec![0.0; n]);
        let (mut r, mut g) = (vec![0.0; n], vec![0.0; n]);
        let (mut a2, mut b2, mut r2, mut g2) = (a.clone(), b.clone(), r.clone(), g.clone());
        let medium = Params {
            f: 0.03,
            k: 0.062,
            da: DA,
            db: DB,
            dt: 1.0,
        };
        let spec = Spec::new(size, GRID_CASE);
        let mut cells = vec![stem([size as f32 / 2.0, size as f32 / 2.0], 1)];
        let mut rngs = vec![12345u32];
        for _ in 0..ticks {
            let keys: Vec<u32> = cells.iter().map(|c| spec.key(c.pos)).collect();
            let grid = build(&keys, spec.cases());
            let vel: Vec<[f32; 2]> = (0..cells.len())
                .map(|i| velocity(i, &cells, &keys, &grid, &spec, &P))
                .collect();
            let mut secreted = vec![0u32; n];
            let mut next = Vec::new();
            let mut next_rngs = Vec::new();
            for (i, c) in cells.iter().enumerate() {
                let s = sample(&a, &b, &g, size, c.pos);
                let mut rng = rngs[i];
                let (moved, fate, amount) = step_cell(c, vel[i], &s, &P, size, &mut rng);
                if fate == Fate::Die {
                    continue;
                }
                let x = moved.pos[0] as usize % size as usize;
                let y = moved.pos[1] as usize % size as usize;
                secreted[y * size as usize + x] += secretion_fixed(amount);
                if fate == Fate::Divide {
                    let s2 = sample(&a, &b, &g, size, moved.pos);
                    let (p, child, child_rng, parent_rng) = divide(&moved, &s2, &P, size, rng);
                    next.extend([p, child]);
                    next_rngs.extend([parent_rng, child_rng]);
                } else {
                    next.push(moved);
                    next_rngs.push(rng);
                }
            }
            cells = next;
            rngs = next_rngs;
            secrete_tick(&mut b, &secreted, SECRETE_SCALE);
            for _ in 0..substeps {
                step_full(
                    &Fields {
                        a: &a,
                        b: &b,
                        r: &r,
                        g: &g,
                    },
                    &mut FieldsMut {
                        a: &mut a2,
                        b: &mut b2,
                        r: &mut r2,
                        g: &mut g2,
                    },
                    size as usize,
                    size as usize,
                    &medium,
                );
                std::mem::swap(&mut a, &mut a2);
                std::mem::swap(&mut b, &mut b2);
                std::mem::swap(&mut r, &mut r2);
                std::mem::swap(&mut g, &mut g2);
            }
        }
        cells
    }

    #[test]
    fn une_souche_donne_un_organisme_a_trois_types() {
        let cells = grow_organism(64, 700, 2);
        let mut kinds = [0usize; KINDS];
        for c in &cells {
            kinds[c.kind as usize] += 1;
        }
        assert!(
            cells.len() >= 30,
            "{} cellules, types {kinds:?}",
            cells.len()
        );
        assert!(
            kinds[EPITHELIUM as usize] > 0 && kinds[STALK as usize] > 0 && kinds[CORE as usize] > 0,
            "types {kinds:?}"
        );
        // Un seul organisme, compact : toutes les cellules restent près du centre.
        let mid = 32.0;
        assert!(
            cells
                .iter()
                .all(|c| (c.pos[0] - mid).hypot(c.pos[1] - mid) < 30.0)
        );
        let _ = rand01;
    }
}
