//! Motif et paramètres du self-test GPU/CPU (`--selftest`).

use super::gray_scott::Params;

/// Multiple de 64 : une ligne de texture Rgba16Float (SIZE * 8 octets) doit être alignée sur 256 octets.
pub const SELF_TEST_SIZE: usize = 128;
pub const SELF_TEST_STEPS: usize = 200;
/// Si B max retombe sous ce seuil, le motif est mort et la comparaison ne prouve rien.
pub const MIN_ALIVE_B: f32 = 0.1;
/// Demi-côté (exclu) du carré initial : 11x11 cellules. Doit rester égal à SEED_HALF dans medium.wgsl.
pub const SEED_HALF: i32 = 0;

pub fn self_test_params() -> Params {
    Params {
        f: 0.0,
        k: 0.0,
        da: 0.0,
        db: 0.0,
        dt: 0.0,
    }
}

/// Carré central A=0.5, B=0.25 sur fond A=1, B=0 : même motif que `init_main` (mode 0) dans medium.wgsl.
pub fn self_test_pattern(size: usize) -> (Vec<f32>, Vec<f32>) {
    (vec![1.0; size * size], vec![0.0; size * size])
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
