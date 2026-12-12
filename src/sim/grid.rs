//! Grille spatiale torique, partagée par les bactéries et les tissus. Référence CPU de `grid.wgsl` :
//! même tri par comptage (compteurs, préfixe exclusif par blocs de 256, dispersion) et même clé de case.
//! Chaque famille écrit d'abord la case de chacun de ses emplacements (`INVALID` pour une place libre).

use crate::sim::microbes::physarum::wrap;

/// Clé d'un emplacement libre : ignoré par le comptage et la dispersion.
pub const INVALID: u32 = u32::MAX;
/// Taille d'un bloc du préfixe parallèle (un workgroup).
pub const SCAN_BLOCK: usize = 256;
/// Le préfixe tient en deux niveaux : au plus SCAN_BLOCK blocs.
pub const MAX_CASES: usize = SCAN_BLOCK * SCAN_BLOCK;

/// Grille de `side` x `side` cases couvrant une boîte torique de `size` cellules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub side: u32,
    pub size: f32,
}

impl Spec {
    /// Cases d'au moins `case` cellules : `side` = `size` / `case` (au moins 3, pour que le voisinage 3x3
    /// ne compte jamais deux fois la même case).
    pub fn new(size: u32, case: u32) -> Self {
        let side = (size / case.max(1)).max(3);
        assert!(
            (side * side) as usize <= MAX_CASES,
            "grille trop fine : {side}²"
        );
        Self {
            side,
            size: size as f32,
        }
    }

    pub fn cases(&self) -> usize {
        (self.side * self.side) as usize
    }

    /// Côté d'une case en cellules.
    pub fn case_len(&self) -> f32 {
        self.size / self.side as f32
    }

    /// Case d'une position (repliée sur la boîte), comme `case_of` des shaders.
    pub fn key(&self, p: [f32; 2]) -> u32 {
        let c = |v: f32| ((wrap(v, self.size) / self.case_len()) as u32).min(self.side - 1);
        c(p[1]) * self.side + c(p[0])
    }

    /// Les 9 cases du voisinage 3x3 de la case `key`, repliées sur le tore.
    pub fn neighborhood(&self, key: u32) -> [u32; 9] {
        let (x, y) = (key % self.side, key / self.side);
        let mut out = [0; 9];
        for (k, o) in out.iter_mut().enumerate() {
            let nx = (x + self.side + k as u32 % 3 - 1) % self.side;
            let ny = (y + self.side + k as u32 / 3 - 1) % self.side;
            *o = ny * self.side + nx;
        }
        out
    }
}

/// Écart `d` ramené à l'image la plus proche sur un tore de période `size`.
pub fn min_image(d: f32, size: f32) -> f32 {
    d - size * (d / size).round()
}

/// Préfixe exclusif par blocs, comme le GPU : préfixe dans chaque bloc de SCAN_BLOCK, préfixe des sommes de
/// blocs, puis ajout. Renvoie `counts.len() + 1` valeurs : la dernière est le total.
pub fn exclusive_scan_blocked(counts: &[u32]) -> Vec<u32> {
    let mut out = vec![0; counts.len() + 1];
    let mut block_sums = Vec::new();
    for (b, block) in counts.chunks(SCAN_BLOCK).enumerate() {
        let mut sum = 0;
        for (k, &c) in block.iter().enumerate() {
            out[b * SCAN_BLOCK + k] = sum;
            sum += c;
        }
        block_sums.push(sum);
    }
    let mut offset = 0;
    for (b, sum) in block_sums.iter().enumerate() {
        let end = ((b + 1) * SCAN_BLOCK).min(counts.len());
        for v in &mut out[b * SCAN_BLOCK..end] {
            *v += offset;
        }
        offset += sum;
    }
    out[counts.len()] = offset;
    out
}

/// Grille construite : la case `c` contient `sorted[start[c]..start[c + 1]]`.
#[derive(Clone, Debug)]
pub struct Grid {
    pub start: Vec<u32>,
    pub sorted: Vec<u32>,
}

impl Grid {
    pub fn case(&self, c: u32) -> &[u32] {
        &self.sorted[self.start[c as usize] as usize..self.start[c as usize + 1] as usize]
    }
}

/// Tri par comptage des emplacements selon leur clé (`INVALID` ignoré). Dans une case, le CPU range par
/// emplacement croissant ; le GPU, dans l'ordre de ses atomiques.
pub fn build(keys: &[u32], cases: usize) -> Grid {
    let mut counts = vec![0u32; cases];
    let mut rank = vec![0u32; keys.len()];
    for (i, &k) in keys.iter().enumerate() {
        if k != INVALID {
            rank[i] = counts[k as usize];
            counts[k as usize] += 1;
        }
    }
    let start = exclusive_scan_blocked(&counts);
    let mut sorted = vec![0; start[cases] as usize];
    for (i, &k) in keys.iter().enumerate() {
        if k != INVALID {
            sorted[(start[k as usize] + rank[i]) as usize] = i as u32;
        }
    }
    Grid { start, sorted }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::microbes::physarum::rand01;

    fn naive_scan(counts: &[u32]) -> Vec<u32> {
        let mut out = vec![0];
        for &c in counts {
            out.push(out.last().unwrap() + c);
        }
        out
    }

    #[test]
    fn specification_des_cases() {
        let s = Spec::new(1024, 4);
        assert_eq!((s.side, s.cases(), s.case_len()), (256, 65536, 4.0));
        assert_eq!(s.key([0.5, 0.5]), 0);
        assert_eq!(s.key([5.0, 9.0]), 2 * 256 + 1);
        // Repli torique, et bord droit exclu.
        assert_eq!(s.key([-1.0, 0.0]), 255);
        assert_eq!(s.key([1024.0, 1023.99]), 255 * 256);
        // Petite boîte : jamais moins de 3 cases par côté.
        assert_eq!(Spec::new(8, 4).side, 3);
        assert!(Spec::new(1024, 4).cases() <= MAX_CASES);
    }

    #[test]
    fn voisinage_replie_sur_le_tore() {
        let s = Spec::new(64, 8); // 8 x 8 cases
        let mut n = s.neighborhood(0).to_vec();
        n.sort_unstable();
        assert_eq!(n, vec![0, 1, 7, 8, 9, 15, 56, 57, 63]);
        let mut m = s.neighborhood(2 * 8 + 3).to_vec();
        m.sort_unstable();
        m.dedup();
        assert_eq!(m.len(), 9);
    }

    #[test]
    fn image_la_plus_proche() {
        assert_eq!(min_image(3.0, 100.0), 3.0);
        assert_eq!(min_image(97.0, 100.0), -3.0);
        assert_eq!(min_image(-98.0, 100.0), 2.0);
        assert!(min_image(50.0, 100.0).abs() == 50.0);
    }

    #[test]
    fn prefixe_par_blocs_egal_au_prefixe_naif() {
        let mut state = 3u32;
        for len in [1usize, 255, 256, 257, 1000, 4096, MAX_CASES] {
            let counts: Vec<u32> = (0..len)
                .map(|_| (rand01(&mut state) * 7.0) as u32)
                .collect();
            assert_eq!(
                exclusive_scan_blocked(&counts),
                naive_scan(&counts),
                "{len}"
            );
        }
    }

    #[test]
    fn tri_par_comptage_complet_et_places_libres_ignorees() {
        let keys = [2, INVALID, 0, 2, 5, INVALID, 0];
        let g = build(&keys, 6);
        assert_eq!(g.start, vec![0, 2, 2, 4, 4, 4, 5]);
        assert_eq!(g.case(0), &[2, 6]);
        assert_eq!(g.case(2), &[0, 3]);
        assert_eq!(g.case(5), &[4]);
        assert!(g.case(1).is_empty());
        assert_eq!(g.sorted.len(), 5);
    }

    #[test]
    fn voisins_de_la_grille_egaux_a_la_recherche_exhaustive() {
        let size = 96.0;
        let spec = Spec::new(96, 8);
        let radius = spec.case_len();
        let mut state = 11u32;
        let n = 600;
        // Positions au hasard, dont un paquet collé aux bords pour traverser le tore.
        let pos: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let x = rand01(&mut state) * size;
                let y = rand01(&mut state) * size;
                if i % 5 == 0 {
                    [x * 0.05, size - 0.01 - y * 0.05]
                } else {
                    [x, y]
                }
            })
            .collect();
        let keys: Vec<u32> = pos
            .iter()
            .enumerate()
            .map(|(i, &p)| if i % 7 == 3 { INVALID } else { spec.key(p) })
            .collect();
        let grid = build(&keys, spec.cases());
        for i in 0..n {
            if keys[i] == INVALID {
                continue;
            }
            let mut found: Vec<usize> = spec
                .neighborhood(keys[i])
                .iter()
                .flat_map(|&c| grid.case(c).iter().map(|&j| j as usize))
                .filter(|&j| {
                    let dx = min_image(pos[j][0] - pos[i][0], size);
                    let dy = min_image(pos[j][1] - pos[i][1], size);
                    j != i && dx * dx + dy * dy < radius * radius
                })
                .collect();
            found.sort_unstable();
            let expected: Vec<usize> = (0..n)
                .filter(|&j| {
                    let dx = min_image(pos[j][0] - pos[i][0], size);
                    let dy = min_image(pos[j][1] - pos[i][1], size);
                    j != i && keys[j] != INVALID && dx * dx + dy * dy < radius * radius
                })
                .collect();
            assert_eq!(found, expected, "voisins de {i}");
        }
    }
}
