//! Motif et paramètres du self-test GPU/CPU (`--selftest`).

use super::gray_scott::Params;
use super::presets::{DA, DB, MITOSIS};

/// Multiple de 64 : une ligne de texture Rgba16Float (SIZE * 8 octets) doit être alignée sur 256 octets.
pub const SELF_TEST_SIZE: usize = 128;
pub const SELF_TEST_STEPS: usize = 200;
/// Si B max retombe sous ce seuil, le motif est mort et la comparaison ne prouve rien.
pub const MIN_ALIVE_B: f32 = 0.1;
/// Demi-côté (exclu) du carré initial : 11x11 cellules. Doit rester égal à SEED_HALF dans medium.wgsl.
pub const SEED_HALF: i32 = 6;

pub fn self_test_params() -> Params {
    Params {
        f: MITOSIS.f,
        k: MITOSIS.k,
        da: DA,
        db: DB,
        dt: 1.0,
    }
}

/// Carré de toxine du mode 2, décalé de TOXIN_OFFSET vers la droite (= medium.wgsl).
pub const TOXIN_OFFSET: i32 = 10;
pub const TOXIN_HALF: i32 = 8;
/// Mode d'initialisation GPU du motif de chimie.
pub const CHEM_INIT_MODE: u32 = super::gpu::InitMode::Chemistry as u32;

/// Motif de chimie (mode 2 de `init_main`) : carré central, excédent de nutriment `x / 256`, carré de toxine.
/// Renvoie (a, b, r, g).
pub fn self_test_chem_pattern(size: usize) -> [Vec<f32>; 4] {
    let (a, b) = self_test_pattern(size);
    let half = (size / 2) as i32;
    let mut r = vec![0.0; size * size];
    let mut g = vec![0.0; size * size];
    for y in 0..size {
        for x in 0..size {
            r[y * size + x] = x as f32 / 256.0;
            let (tx, ty) = (
                (x as i32 - half - TOXIN_OFFSET).abs(),
                (y as i32 - half).abs(),
            );
            if tx < TOXIN_HALF && ty < TOXIN_HALF {
                g[y * size + x] = 1.0;
            }
        }
    }
    [a, b, r, g]
}

/// Carré central A=0.5, B=0.25 sur fond A=1, B=0 : même motif que `init_main` (mode 0) dans medium.wgsl.
pub fn self_test_pattern(size: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![1.0; size * size];
    let mut b = vec![0.0; size * size];
    let half = (size / 2) as i32;
    for y in 0..size {
        for x in 0..size {
            if (x as i32 - half).abs() < SEED_HALF && (y as i32 - half).abs() < SEED_HALF {
                a[y * size + x] = 0.5;
                b[y * size + x] = 0.25;
            }
        }
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::medium::gray_scott::step;

    #[test]
    fn le_motif_du_self_test_survit_sinon_le_test_ne_prouve_rien() {
        let n = SELF_TEST_SIZE;
        let (mut a, mut b) = self_test_pattern(n);
        let (mut na, mut nb) = (vec![0.0; n * n], vec![0.0; n * n]);
        let p = self_test_params();
        for _ in 0..SELF_TEST_STEPS {
            step(&a, &b, &mut na, &mut nb, n, n, &p);
            std::mem::swap(&mut a, &mut na);
            std::mem::swap(&mut b, &mut nb);
        }
        let max_b = b.iter().copied().fold(0.0, f32::max);
        assert!(max_b > MIN_ALIVE_B, "B max = {max_b}");
    }
}
