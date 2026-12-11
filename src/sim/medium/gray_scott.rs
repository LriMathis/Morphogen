//! Référence CPU du modèle de Gray-Scott. `medium.wgsl` doit reproduire exactement ce calcul.
//! Grille torique, laplacien 3x3 : centre -1, côtés 0.2, diagonales 0.05.

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub f: f32,
    pub k: f32,
    pub da: f32,
    pub db: f32,
    pub dt: f32,
}

pub const LAPLACIAN_SIDE: f32 = 0.2;
pub const LAPLACIAN_DIAGONAL: f32 = 0.05;

pub fn laplacian(field: &[f32], w: usize, h: usize, x: usize, y: usize) -> f32 {
    let xl = (x + w - 1) % w;
    let xr = (x + 1) % w;
    let row = y * w;
    let up = ((y + h - 1) % h) * w;
    let down = ((y + 1) % h) * w;
    let sides = field[row + xl] + field[row + xr] + field[up + x] + field[down + x];
    let diagonals = field[up + xl] + field[up + xr] + field[down + xl] + field[down + xr];
    -field[row + x] + LAPLACIAN_SIDE * sides + LAPLACIAN_DIAGONAL * diagonals
}

/// Un pas explicite : lit `a`, `b`, écrit `out_a`, `out_b`, sans allocation.
pub fn step(
    a: &[f32],
    b: &[f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
    w: usize,
    h: usize,
    p: &Params,
) {
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (av, bv) = (a[i], b[i]);
            let reaction = av * bv * bv;
            out_a[i] = av + p.dt * (p.da * laplacian(a, w, h, x, y) - reaction + p.f * (1.0 - av));
            out_b[i] = bv + p.dt * (p.db * laplacian(b, w, h, x, y) + reaction - (p.k + p.f) * bv);
        }
    }
}

/// Couplage inverse : les traces de Physarum nourrissent B après le pas (même ordre que medium.wgsl).
pub fn feed_trail(out_b: &mut [f32], trail: &[f32], dt: f32, feed: f32) {
    for (b, t) in out_b.iter_mut().zip(trail) {
        *b += dt * feed * t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::medium::presets::{DA, DB, MITOSIS};

    fn mitosis() -> Params {
        Params {
            f: MITOSIS.f,
            k: MITOSIS.k,
            da: DA,
            db: DB,
            dt: 1.0,
        }
    }

    fn run(a: &[f32], b: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
        let mut oa = vec![0.0; w * h];
        let mut ob = vec![0.0; w * h];
        step(a, b, &mut oa, &mut ob, w, h, &mitosis());
        (oa, ob)
    }

    fn close(x: f32, y: f32) -> bool {
        (x - y).abs() < 1e-6
    }

    #[test]
    fn apport_des_traces_a_b() {
        let mut b = vec![0.1, 0.2, 0.3];
        feed_trail(&mut b, &[0.0, 10.0, 100.0], 1.0, 0.001);
        assert!(
            close(b[0], 0.1) && close(b[1], 0.21) && close(b[2], 0.4),
            "{b:?}"
        );
        let mut c = vec![0.5; 3];
        feed_trail(&mut c, &[7.0; 3], 1.0, 0.0);
        assert_eq!(c, vec![0.5; 3]); // sans apport, B est inchangé à l'identique
    }

    #[test]
    fn laplacien_nul_sur_champ_uniforme() {
        let field = vec![0.7; 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                assert!(close(laplacian(&field, 4, 4, x, y), 0.0));
            }
        }
    }

    #[test]
    fn a1_b0_est_un_point_fixe() {
        let (oa, ob) = run(&[1.0; 64], &[0.0; 64], 8, 8);
        assert!(oa.iter().all(|&v| close(v, 1.0)));
        assert!(ob.iter().all(|&v| close(v, 0.0)));
    }

    #[test]
    fn grille_3x3_valeurs_calculees_a_la_main() {
        let mut b = [0.0; 9];
        b[4] = 1.0; // centre (1,1)
        let (oa, ob) = run(&[1.0; 9], &b, 3, 3);
        let p = mitosis();
        assert!(close(oa[4], 0.0)); // A' = 1 + (0 - 1 + f*0)
        assert!(close(ob[4], 1.5 - (p.k + p.f))); // B' = 1 + (0.5*(-1) + 1 - (k+f))
        assert!(close(ob[1], 0.1)); // côté : 0.5 * 0.2
        assert!(close(ob[0], 0.025)); // diagonale : 0.5 * 0.05
    }

    #[test]
    fn bords_toriques_gauche_droite() {
        let (w, h) = (5, 5);
        let mut b = vec![0.0; w * h];
        b[2 * w] = 1.0; // (0,2)
        let (_, ob) = run(&vec![1.0; w * h], &b, w, h);
        assert!(close(ob[2 * w + 4], 0.1)); // (4,2) voisin par repli
        assert!(close(ob[4], 0.0)); // (4,0) hors voisinage
    }

    #[test]
    fn coin_torique_et_grille_non_carree() {
        // 6 x 4 : une inversion de w et h serait détectée.
        let (w, h) = (6, 4);
        let mut b = vec![0.0; w * h];
        b[0] = 1.0; // (0,0)
        let (_, ob) = run(&vec![1.0; w * h], &b, w, h);
        assert!(close(ob[(h - 1) * w + (w - 1)], 0.025)); // (w-1,h-1) : diagonale par repli
        assert!(close(ob[w - 1], 0.1)); // (w-1,0) : côté par repli
        assert!(close(ob[(h - 1) * w], 0.1)); // (0,h-1) : côté par repli
        assert!(close(ob[3], 0.0)); // (3,0) hors voisinage
    }
}
