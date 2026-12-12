//! Pinceau à la souris, en coordonnées de simulation. Le carré de simulation est centré dans la fenêtre
//! (mode « contain »), puis grossi et déplacé par la vue (`ui::view`).

use super::view::{View, screen_to_sim};

/// Facteur écran vers simulation pour une fenêtre `width` x `height` : vaut 1 sur le petit côté.
pub fn contain_aspect(width: u32, height: u32) -> [f32; 2] {
    let ratio = width as f32 / height.max(1) as f32;
    [ratio.max(1.0), (1.0 / ratio).max(1.0)]
}

/// État du pinceau, mis à jour par les événements et lu une fois par frame.
#[derive(Default)]
pub struct Brush {
    pub x: f32,
    pub y: f32,
    pub active: bool,
    /// Vrai si le GPU doit recevoir le nouvel état du pinceau.
    pub changed: bool,
}

impl Brush {
    pub fn on_cursor(
        &mut self,
        px: f32,
        py: f32,
        width: u32,
        height: u32,
        sim_size: u32,
        view: View,
    ) {
        (self.x, self.y) = screen_to_sim(px, py, width, height, sim_size, view);
        if self.active {
            self.changed = true;
        }
    }

    pub fn set_active(&mut self, active: bool) {
        if self.active != active {
            self.active = active;
            self.changed = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_paysage_portrait_et_carre() {
        assert_eq!(contain_aspect(1600, 800), [2.0, 1.0]);
        assert_eq!(contain_aspect(800, 1600), [1.0, 2.0]);
        assert_eq!(contain_aspect(900, 900), [1.0, 1.0]);
        assert_eq!(contain_aspect(900, 0), [900.0, 1.0]); // fenêtre réduite : pas de division par zéro
    }

    #[test]
    fn survol_sans_clic_ne_reveille_pas_le_gpu() {
        let mut b = Brush::default();
        b.on_cursor(10.0, 10.0, 100, 100, 100, View::default());
        assert!(!b.changed);
        b.set_active(true);
        assert!(b.changed);
        b.changed = false;
        b.on_cursor(20.0, 20.0, 100, 100, 100, View::default());
        assert!(b.changed);
        b.changed = false;
        b.set_active(true); // déjà actif : rien à envoyer
        assert!(!b.changed);
    }
}
