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

/// Un pas explicite : lit `a`, `b`, écrit `out_a`, `out_b`, sans allocation. Gray-Scott sans nutriment ni
/// toxine : la référence d'origine, à laquelle `step_full` est comparée (le self-test utilise `step_full`).
#[cfg(test)]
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

// Chimie des canaux R (nutriment) et G (toxine), partagée avec medium.wgsl.
/// Diffusion de l'excédent de nutriment (canal R : 0 au repos ; sa décroissance est dans `nutrient_tick`).
pub const NUTRIENT_DIFFUSION: f32 = 0.2;
/// Diffusion et décroissance de la toxine.
pub const TOXIN_DIFFUSION: f32 = 0.1;
pub const TOXIN_DECAY: f32 = 0.002;
/// Supplément d'élimination de B par unité de toxine : `k_local = k + G x TOX_KILL`.
pub const TOX_KILL: f32 = 0.03;

/// Les quatre canaux du milieu : A, B, nutriment R, toxine G.
pub struct Fields<'a> {
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub r: &'a [f32],
    pub g: &'a [f32],
}

pub struct FieldsMut<'a> {
    pub a: &'a mut [f32],
    pub b: &'a mut [f32],
    pub r: &'a mut [f32],
    pub g: &'a mut [f32],
}

/// Un sous-pas complet : Gray-Scott avec feed `f x (1 + R)` et élimination `k + G x TOX_KILL` locaux (R est
/// l'excédent de nutriment), puis diffusion de R, diffusion et décroissance de G. Avec R = 0 et G = 0, A et B
/// sont exactement ceux de `step`.
pub fn step_full(src: &Fields, out: &mut FieldsMut, w: usize, h: usize, p: &Params) {
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (av, bv, rv, gv) = (src.a[i], src.b[i], src.r[i], src.g[i]);
            let f = p.f * (1.0 + rv);
            let k = p.k + gv * TOX_KILL;
            let reaction = av * bv * bv;
            out.a[i] =
                av + p.dt * (p.da * laplacian(src.a, w, h, x, y) - reaction + f * (1.0 - av));
            out.b[i] = bv + p.dt * (p.db * laplacian(src.b, w, h, x, y) + reaction - (k + f) * bv);
            out.r[i] = rv + p.dt * (NUTRIENT_DIFFUSION * laplacian(src.r, w, h, x, y));
            out.g[i] =
                gv + p.dt * (TOXIN_DIFFUSION * laplacian(src.g, w, h, x, y) - TOXIN_DECAY * gv);
        }
    }
}

/// Effet d'un pinceau sur une cellule (a, b, r, g), dans son disque. Modes de `BrushMode` : 0 morphogène B,
/// 2 nutriment, 3 toxine, 4 gomme ; les autres (1, ensemencement) ne touchent pas le milieu.
pub fn apply_brush(mode: u32, cell: [f32; 4]) -> [f32; 4] {
    let [a, b, r, g] = cell;
    match mode {
        0 => [0.5, 0.25, r, g],
        2 => [a, b, 1.0, g],
        3 => [a, b, r, 1.0],
        4 => [1.0, 0.0, 0.0, 0.0],
        _ => cell,
    }
}

/// Décroissance relative de l'excédent de nutriment par tick : une source s'épuise en quelques
/// secondes même sans bactérie. Relative (et non vers une valeur de base) pour survivre au f16.
pub const NUTRIENT_DECAY_TICK: f32 = 0.003;

/// Passe nutriment, une fois par tick avant les sous-pas : retire tout ce que les bactéries ont mangé
/// (virgule fixe `scale`), sans descendre sous 0, puis applique la décroissance (même ordre que medium.wgsl).
pub fn nutrient_tick(e: &mut [f32], consumed: &[u32], scale: f32) {
    for (v, &c) in e.iter_mut().zip(consumed) {
        *v = (*v - c as f32 / scale).max(0.0) * (1.0 - NUTRIENT_DECAY_TICK);
    }
}

/// Sécrétion des tissus, dans la même passe que `nutrient_tick` et après elle : le B sécrété pendant le tick
/// (virgule fixe `scale`) est ajouté d'un coup (une fois par tick, pour survivre au f16).
pub fn secrete_tick(b: &mut [f32], secreted: &[u32], scale: f32) {
    for (v, &s) in b.iter_mut().zip(secreted) {
        *v += s as f32 / scale;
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

    /// Lance `step_full` sur des champs donnés et renvoie (a, b, r, g).
    fn full(a: &[f32], b: &[f32], r: &[f32], g: &[f32], w: usize, h: usize) -> [Vec<f32>; 4] {
        let n = w * h;
        let (mut oa, mut ob, mut or, mut og) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        step_full(
            &Fields { a, b, r, g },
            &mut FieldsMut {
                a: &mut oa,
                b: &mut ob,
                r: &mut or,
                g: &mut og,
            },
            w,
            h,
            &mitosis(),
        );
        [oa, ob, or, og]
    }

    #[test]
    fn sans_nutriment_ni_toxine_step_full_egale_step() {
        // Excédent de nutriment nul et toxine nulle : exactement Gray-Scott.
        let (w, h) = (6, 5);
        let a: Vec<f32> = (0..w * h).map(|i| 0.5 + 0.01 * i as f32).collect();
        let b: Vec<f32> = (0..w * h).map(|i| 0.02 * (i % 7) as f32).collect();
        let [oa, ob, or, og] = full(&a, &b, &vec![0.0; w * h], &vec![0.0; w * h], w, h);
        let (ra, rb) = run(&a, &b, w, h);
        assert_eq!(oa, ra);
        assert_eq!(ob, rb);
        assert!(or.iter().all(|v| *v == 0.0) && og.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn le_nutriment_augmente_le_feed_local() {
        // A = 0.5 uniforme, B = 0 : seul le terme f x (1 + excédent) x (1 − A) fait croître A.
        let [plain, ..] = full(&[0.5; 9], &[0.0; 9], &[0.0; 9], &[0.0; 9], 3, 3);
        let [fed, ..] = full(&[0.5; 9], &[0.0; 9], &[1.0; 9], &[0.0; 9], 3, 3);
        assert!(
            fed[4] > plain[4] && plain[4] > 0.5,
            "{} {}",
            fed[4],
            plain[4]
        );
    }

    #[test]
    fn la_toxine_fait_decroitre_b() {
        let [_, clean, ..] = full(&[0.5; 9], &[0.2; 9], &[0.0; 9], &[0.0; 9], 3, 3);
        let [_, poisoned, ..] = full(&[0.5; 9], &[0.2; 9], &[0.0; 9], &[1.0; 9], 3, 3);
        assert!(poisoned[4] < clean[4], "{} {}", poisoned[4], clean[4]);
    }

    #[test]
    fn la_toxine_decroit_et_le_nutriment_uniforme_reste_entre_deux_ticks() {
        // Le nutriment ne change qu'à la passe par tick (`nutrient_tick`) ; un sous-pas ne fait que le diffuser.
        let [_, _, r, g] = full(&[1.0; 9], &[0.0; 9], &[1.0; 9], &[1.0; 9], 3, 3);
        assert_eq!(r[4], 1.0);
        assert!(g[4] < 1.0 && g[4] > 0.0, "{}", g[4]);
    }

    #[test]
    fn passe_nutriment_consommation_puis_decroissance_relative() {
        let mut e = vec![1.0, 1.0, 0.001, 0.0];
        nutrient_tick(&mut e, &[0, 4096 * 4, 4096, 0], 4096.0);
        let k = 1.0 - NUTRIENT_DECAY_TICK;
        assert_eq!(e, vec![k, 0.0, 0.0, 0.0]); // jamais négatif, zéro reste zéro
        // Décroissance relative : visible même pour un petit excédent (elle survit au f16).
        let mut small = vec![0.01];
        nutrient_tick(&mut small, &[0], 4096.0);
        assert!(small[0] < 0.01 && (0.01 - small[0]) / 0.01 > 2.0_f32.powi(-11));
    }

    #[test]
    fn effet_de_chaque_pinceau() {
        let cell = [0.3, 0.2, 0.4, 0.5]; // a, b, excédent de nutriment, toxine
        assert_eq!(apply_brush(0, cell), [0.5, 0.25, 0.4, 0.5]);
        assert_eq!(apply_brush(1, cell), cell);
        assert_eq!(apply_brush(2, cell), [0.3, 0.2, 1.0, 0.5]);
        assert_eq!(apply_brush(3, cell), [0.3, 0.2, 0.4, 1.0]);
        assert_eq!(apply_brush(4, cell), [1.0, 0.0, 0.0, 0.0]);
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

    #[test]
    fn secretion_ajoutee_a_b_en_virgule_fixe() {
        let mut b = vec![0.1, 0.2, 0.0];
        secrete_tick(&mut b, &[0, 4096, 8192], 4096.0);
        assert_eq!(b, vec![0.1, 1.2, 2.0]);
    }
}
