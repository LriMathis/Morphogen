//! Horloge à pas fixe : convertit le temps écoulé en nombre de pas de simulation.
//! Au-delà de `max_steps`, le retard est abandonné (pas de spirale de rattrapage).

pub struct FixedClock {
    pub paused: bool,
    step_ms: f64,
    max_steps: u32,
    accumulator: f64,
    step_requested: bool,
}

impl FixedClock {
    pub fn new(step_ms: f64, max_steps: u32) -> Self {
        assert!(
            step_ms > 0.0,
            "FixedClock : step_ms doit être strictement positif"
        );
        Self {
            paused: false,
            step_ms,
            max_steps,
            accumulator: 0.0,
            step_requested: false,
        }
    }

    pub fn advance(&mut self, elapsed_ms: f64) -> u32 {
        if self.paused {
            self.accumulator = 0.0;
            return u32::from(std::mem::take(&mut self.step_requested));
        }
        // Hors pause, une demande de pas-à-pas n'a pas de sens : elle est abandonnée.
        self.step_requested = false;
        // Temps négatif ou NaN : compté comme nul pour ne jamais corrompre l'accumulateur.
        if elapsed_ms > 0.0 {
            self.accumulator += elapsed_ms;
        }
        let steps = (self.accumulator / self.step_ms).floor();
        if steps > f64::from(self.max_steps) {
            self.accumulator = 0.0;
            return self.max_steps;
        }
        self.accumulator -= steps * self.step_ms;
        steps as u32
    }

    pub fn request_step(&mut self) {
        self.step_requested = true;
    }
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
    #[test]
    fn pas_a_pas_demande_hors_pause_ne_laisse_pas_de_pas_fantome() {
        let mut c = clock();
        c.request_step();
        assert_eq!(c.advance(16.7), 1); // pas normal, la demande est consommée
        c.paused = true;
        assert_eq!(c.advance(0.0), 0);
    }
}
