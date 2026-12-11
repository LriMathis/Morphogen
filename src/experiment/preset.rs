//! Preset d'expérience : fichier texte `clé = valeur`, une ligne par réglage, `#` pour les commentaires.
//! La première ligne utile est `format = morphogen-1`. Une clé absente garde sa valeur par défaut.

use crate::ui::panel::Settings;

pub const FORMAT: &str = "morphogen-1";
/// Extension des fichiers de preset.
pub const EXTENSION: &str = "morpho";

pub fn to_text(_s: &Settings) -> String {
    String::new()
}

/// Lit un preset. Erreur avec numéro de ligne pour une ligne mal formée ou une valeur invalide.
/// Les clés inconnues sont ignorées et renvoyées dans `warnings`.
pub fn from_text(_text: &str) -> Result<(Settings, Vec<String>), String> {
    Err(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::post::optics;
    use crate::sim::world::BrushMode;

    fn modified() -> Settings {
        Settings {
            seed: 42,
            preset: 2,
            f: 0.031_234,
            k: 0.061_9,
            substeps: 12,
            agents_on: false,
            sensor_angle_deg: 33.3,
            turn_angle_deg: 12.5,
            sensor_dist: 17.0,
            step: 1.7,
            deposit: 7.25,
            decay: 0.05,
            coupling: 80.0,
            trail_feed: 0.000_25,
            mode: optics::PHASE,
            dapi: false,
            gfp: true,
            rfp: false,
            exposure: 2.5,
            bloom_threshold: 0.8,
            bloom_knee: 0.3,
            bloom_intensity: 0.4,
            vignette: 0.6,
            trail_weight: 0.0123,
            ..Settings::default()
        }
    }

    #[test]
    fn aller_retour_des_reglages_par_defaut_et_modifies() {
        for s in [Settings::default(), modified()] {
            let (back, warnings) = from_text(&to_text(&s)).expect("relecture");
            assert_eq!(back, s);
            assert!(warnings.is_empty(), "{warnings:?}");
        }
    }

    #[test]
    fn l_etat_de_l_interface_n_est_pas_enregistre() {
        let s = Settings {
            paused: true,
            show_help: true,
            raw: true,
            brush_mode: BrushMode::Agents,
            ..Settings::default()
        };
        let (back, _) = from_text(&to_text(&s)).unwrap();
        assert_eq!(back, Settings::default());
    }

    #[test]
    fn cle_absente_valeur_par_defaut_et_commentaires_toleres() {
        let text = "# essai\n\nformat = morphogen-1\n  f =  0.05  # commentaire de fin\nseed=7\n";
        let (s, _) = from_text(text).unwrap();
        assert_eq!(s.f, 0.05);
        assert_eq!(s.seed, 7);
        assert_eq!(s.k, Settings::default().k);
    }

    #[test]
    fn valeur_invalide_signalee_avec_sa_ligne() {
        let err = from_text("format = morphogen-1\nf = 0.05\nk = beaucoup\n").unwrap_err();
        assert!(err.contains("ligne 3"), "{err}");
        let err = from_text("format = morphogen-1\nseed\n").unwrap_err();
        assert!(err.contains("ligne 2"), "{err}");
    }

    #[test]
    fn version_inconnue_ou_absente_refusee() {
        assert!(from_text("format = morphogen-9\nf = 0.05\n").is_err());
        assert!(from_text("f = 0.05\n").is_err());
    }

    #[test]
    fn cle_inconnue_ignoree_avec_avertissement() {
        let (s, warnings) = from_text("format = morphogen-1\ncouleur = bleu\n").unwrap();
        assert_eq!(s, Settings::default());
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("couleur"));
    }
}
