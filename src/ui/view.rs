//! Vue du microscope : zoom et déplacement sur la boîte. Fonctions pures, reproduites par `compose.wgsl`
//! et `bacilli.wgsl` (`box = (uv - 0.5) x aspect / zoom + centre`).

use super::brush::contain_aspect;

pub const MIN_ZOOM: f32 = 1.0;
pub const MAX_ZOOM: f32 = 32.0;

/// Centre de la vue en fraction de la boîte (0 à 1) et grossissement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub center: [f32; 2],
    pub zoom: f32,
}

impl Default for View {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            zoom: 1.0,
        }
    }
}

/// Pixel de fenêtre vers position dans la boîte (fraction, 0 à 1 dans le carré de simulation).
pub fn screen_to_box(px: f32, py: f32, width: u32, height: u32, view: View) -> [f32; 2] {
    let a = contain_aspect(width, height);
    let uv = [px / width.max(1) as f32, py / height.max(1) as f32];
    [0, 1].map(|i| (uv[i] - 0.5) * a[i] / view.zoom + view.center[i])
}

// Reproduit par `box_to_view` de compose.wgsl et par `vs_bacilli` ; ici, vérifié par `cargo test`.
#[cfg_attr(not(test), allow(dead_code))]
/// Inverse de `screen_to_box`.
pub fn box_to_screen(b: [f32; 2], width: u32, height: u32, view: View) -> [f32; 2] {
    let a = contain_aspect(width, height);
    let size = [width.max(1) as f32, height.max(1) as f32];
    [0, 1].map(|i| ((b[i] - view.center[i]) * view.zoom / a[i] + 0.5) * size[i])
}

/// Pixel de fenêtre vers coordonnées de cellule de simulation.
pub fn screen_to_sim(
    px: f32,
    py: f32,
    width: u32,
    height: u32,
    sim_size: u32,
    view: View,
) -> (f32, f32) {
    let b = screen_to_box(px, py, width, height, view);
    let size = sim_size as f32;
    (b[0] * size, b[1] * size)
}

/// Borne le zoom et garde la vue dans la boîte (centrée sur un axe que la vue couvre déjà en entier).
pub fn clamp_view(view: View, width: u32, height: u32) -> View {
    let a = contain_aspect(width, height);
    let zoom = view.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    let center = [0, 1].map(|i| {
        let half = 0.5 * a[i] / zoom;
        if half >= 0.5 {
            0.5
        } else {
            view.center[i].clamp(half, 1.0 - half)
        }
    });
    View { center, zoom }
}

/// Zoom d'un facteur `factor` autour du pixel `(px, py)`, qui reste sous le curseur (hors des bords).
pub fn zoom_at(view: View, px: f32, py: f32, width: u32, height: u32, factor: f32) -> View {
    let grabbed = screen_to_box(px, py, width, height, view);
    let zoom = (view.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
    let a = contain_aspect(width, height);
    let uv = [px / width.max(1) as f32, py / height.max(1) as f32];
    let center = [0, 1].map(|i| grabbed[i] - (uv[i] - 0.5) * a[i] / zoom);
    clamp_view(View { center, zoom }, width, height)
}

/// Déplacement de la vue qui suit un glisser de `(dx, dy)` pixels : le contenu suit la souris.
pub fn pan(view: View, dx: f32, dy: f32, width: u32, height: u32) -> View {
    let a = contain_aspect(width, height);
    let size = [width.max(1) as f32, height.max(1) as f32];
    let d = [dx, dy];
    let center = [0, 1].map(|i| view.center[i] - d[i] / size[i] * a[i] / view.zoom);
    clamp_view(View { center, ..view }, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 1600;
    const H: u32 = 800;

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4
    }

    #[test]
    fn vue_par_defaut_identique_au_cadrage_contain() {
        let v = View::default();
        // Comme brush::screen_to_sim avant le zoom : le carré occupe x de 400 à 1200.
        assert_eq!(screen_to_sim(400.0, 0.0, W, H, 1024, v), (0.0, 0.0));
        assert_eq!(screen_to_sim(800.0, 400.0, W, H, 1024, v), (512.0, 512.0));
        assert_eq!(
            screen_to_sim(1200.0, 800.0, W, H, 1024, v),
            (1024.0, 1024.0)
        );
    }

    #[test]
    fn vue_par_defaut_en_portrait() {
        // 800 x 1600 : le carré occupe y de 400 à 1200.
        let v = View::default();
        assert_eq!(screen_to_sim(0.0, 400.0, 800, 1600, 1024, v), (0.0, 0.0));
        assert_eq!(
            screen_to_sim(800.0, 1200.0, 800, 1600, 1024, v),
            (1024.0, 1024.0)
        );
    }

    #[test]
    fn aller_retour_ecran_boite_ecran() {
        let v = View {
            center: [0.3, 0.7],
            zoom: 6.0,
        };
        for &(px, py) in &[(0.0, 0.0), (800.0, 400.0), (1234.5, 77.0)] {
            let b = screen_to_box(px, py, W, H, v);
            let back = box_to_screen(b, W, H, v);
            // En pixels : 1e-2 px, la précision du f32 à 1000 px de l'origine.
            assert!(
                (back[0] - px).abs() < 1e-2 && (back[1] - py).abs() < 1e-2,
                "{back:?}"
            );
        }
    }

    #[test]
    fn le_zoom_grossit_autour_du_centre() {
        let v = View {
            center: [0.5, 0.5],
            zoom: 4.0,
        };
        // Le petit côté (800 px) couvre 1/4 de la boîte.
        let top = screen_to_box(800.0, 0.0, W, H, v);
        let bottom = screen_to_box(800.0, 800.0, W, H, v);
        assert!(close(top, [0.5, 0.375]));
        assert!(close(bottom, [0.5, 0.625]));
    }

    #[test]
    fn zoom_sous_le_curseur_invariant() {
        let v = View {
            center: [0.4, 0.55],
            zoom: 3.0,
        };
        let (px, py) = (900.0, 300.0);
        let before = screen_to_box(px, py, W, H, v);
        let z = zoom_at(v, px, py, W, H, 2.0);
        assert!((z.zoom - 6.0).abs() < 1e-6);
        assert!(close(screen_to_box(px, py, W, H, z), before));
    }

    #[test]
    fn zoom_borne_entre_1_et_32() {
        let v = View::default();
        assert_eq!(zoom_at(v, 800.0, 400.0, W, H, 0.5).zoom, MIN_ZOOM);
        let big = View {
            center: [0.5, 0.5],
            zoom: 30.0,
        };
        assert_eq!(zoom_at(big, 800.0, 400.0, W, H, 4.0).zoom, MAX_ZOOM);
    }

    #[test]
    fn la_vue_reste_dans_la_boite() {
        // Zoom 4 en paysage 2:1 : la vue couvre 1/2 en x et 1/4 en y.
        let v = clamp_view(
            View {
                center: [0.0, 1.0],
                zoom: 4.0,
            },
            W,
            H,
        );
        assert!(close(v.center, [0.25, 0.875]), "{:?}", v.center);
        // Zoom 1 : la vue couvre déjà toute la boîte, elle reste centrée.
        let v = clamp_view(
            View {
                center: [0.1, 0.9],
                zoom: 1.0,
            },
            W,
            H,
        );
        assert!(close(v.center, [0.5, 0.5]));
    }

    #[test]
    fn le_contenu_suit_la_souris() {
        let v = View {
            center: [0.5, 0.5],
            zoom: 8.0,
        };
        let grabbed = screen_to_box(700.0, 350.0, W, H, v);
        let moved = pan(v, 40.0, -25.0, W, H);
        assert!(close(screen_to_box(740.0, 325.0, W, H, moved), grabbed));
    }
}
