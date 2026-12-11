//! Horloge à pas fixe : convertit le temps écoulé en nombre de pas de simulation.
//! Au-delà de `max_steps`, le retard est abandonné (pas de spirale de rattrapage).

pub struct FixedClock {
    pub paused: bool,
}

impl FixedClock {
    pub fn new(_step_ms: f64, _max_steps: u32) -> Self {
        Self { paused: false }
    }

    pub fn advance(&mut self, _elapsed_ms: f64) -> u32 {
        99
    }

    pub fn request_step(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock() -> FixedClock {
        FixedClock::new(1000.0 / 60.0, 4)
    }

    #[test]
    fn seize_ms_donnent_un_pas() {
        assert_eq!(clock().advance(16.7), 1);
    }

    #[test]
    fn les_restes_s_accumulent() {
        let mut c = clock();
        assert_eq!(c.advance(10.0), 0);
        assert_eq!(c.advance(10.0), 1);
    }

    #[test]
    fn gros_retard_plafonne_et_abandonne() {
        let mut c = clock();
        assert_eq!(c.advance(1000.0), 4);
        assert_eq!(c.advance(0.0), 0);
    }

    #[test]
    fn pause_et_pas_a_pas() {
        let mut c = clock();
        c.paused = true;
        assert_eq!(c.advance(100.0), 0);
        c.request_step();
        assert_eq!(c.advance(0.0), 1);
        assert_eq!(c.advance(100.0), 0);
    }

    #[test]
    fn temps_negatif_compte_pour_zero() {
        let mut c = clock();
        assert_eq!(c.advance(-3.0), 0);
        assert_eq!(c.advance(16.7), 1);
    }

    #[test]
    fn nan_ne_bloque_pas_l_horloge() {
        let mut c = clock();
        assert_eq!(c.advance(f64::NAN), 0);
        assert_eq!(c.advance(16.7), 1);
    }
}
