//! Preset d'expérience : fichier texte `clé = valeur`, une ligne par réglage, `#` pour les commentaires.
//! La première ligne utile est `format = morphogen-1`. Une clé absente garde sa valeur par défaut.

use crate::render::post::optics;
use crate::sim::medium::presets::PRESETS;
use crate::ui::panel::Settings;

pub const FORMAT: &str = "morphogen-1";
/// Extension des fichiers de preset.
pub const EXTENSION: &str = "morpho";

/// Écrit les réglages de l'expérience. L'état de l'interface (pause, aide, texture brute, pinceau) n'en
/// fait pas partie. Les flottants sont écrits au plus court sans perte : la relecture est exacte.
pub fn to_text(s: &Settings) -> String {
    let lines: [(&str, String); 24] = [
        ("seed", s.seed.to_string()),
        ("preset", s.preset.to_string()),
        ("f", s.f.to_string()),
        ("k", s.k.to_string()),
        ("substeps", s.substeps.to_string()),
        ("agents_on", s.agents_on.to_string()),
        ("sensor_angle_deg", s.sensor_angle_deg.to_string()),
        ("turn_angle_deg", s.turn_angle_deg.to_string()),
        ("sensor_dist", s.sensor_dist.to_string()),
        ("step", s.step.to_string()),
        ("deposit", s.deposit.to_string()),
        ("decay", s.decay.to_string()),
        ("coupling", s.coupling.to_string()),
        ("trail_feed", s.trail_feed.to_string()),
        ("mode", s.mode.to_string()),
        ("dapi", s.dapi.to_string()),
        ("gfp", s.gfp.to_string()),
        ("rfp", s.rfp.to_string()),
        ("exposure", s.exposure.to_string()),
        ("bloom_threshold", s.bloom_threshold.to_string()),
        ("bloom_knee", s.bloom_knee.to_string()),
        ("bloom_intensity", s.bloom_intensity.to_string()),
        ("vignette", s.vignette.to_string()),
        ("trail_weight", s.trail_weight.to_string()),
    ];
    let mut text = format!("# Preset Morphogen\nformat = {FORMAT}\n");
    for (key, value) in lines {
        text.push_str(&format!("{key} = {value}\n"));
    }
    text
}

fn parse<T: std::str::FromStr>(value: &str, line: usize, key: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("ligne {line} : valeur invalide pour {key} : « {value} »"))
}

/// Lit un preset. Erreur avec numéro de ligne pour une ligne mal formée ou une valeur invalide.
/// Les clés inconnues sont ignorées et renvoyées dans `warnings`.
pub fn from_text(text: &str) -> Result<(Settings, Vec<String>), String> {
    let mut s = Settings::default();
    let mut warnings = Vec::new();
    let mut format_seen = false;
    for (index, raw) in text.lines().enumerate() {
        let n = index + 1;
        let content = raw.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let (key, value) = content
            .split_once('=')
            .map(|(k, v)| (k.trim(), v.trim()))
            .ok_or_else(|| format!("ligne {n} : « clé = valeur » attendu, trouvé « {content} »"))?;
        if !format_seen {
            if key != "format" || value != FORMAT {
                return Err(format!(
                    "ligne {n} : « format = {FORMAT} » attendu en tête du fichier"
                ));
            }
            format_seen = true;
            continue;
        }
        match key {
            "seed" => s.seed = parse(value, n, key)?,
            "preset" => s.preset = parse(value, n, key)?,
            "f" => s.f = parse(value, n, key)?,
            "k" => s.k = parse(value, n, key)?,
            "substeps" => s.substeps = parse(value, n, key)?,
            "agents_on" => s.agents_on = parse(value, n, key)?,
            "sensor_angle_deg" => s.sensor_angle_deg = parse(value, n, key)?,
            "turn_angle_deg" => s.turn_angle_deg = parse(value, n, key)?,
            "sensor_dist" => s.sensor_dist = parse(value, n, key)?,
            "step" => s.step = parse(value, n, key)?,
            "deposit" => s.deposit = parse(value, n, key)?,
            "decay" => s.decay = parse(value, n, key)?,
            "coupling" => s.coupling = parse(value, n, key)?,
            "trail_feed" => s.trail_feed = parse(value, n, key)?,
            "mode" => s.mode = parse(value, n, key)?,
            "dapi" => s.dapi = parse(value, n, key)?,
            "gfp" => s.gfp = parse(value, n, key)?,
            "rfp" => s.rfp = parse(value, n, key)?,
            "exposure" => s.exposure = parse(value, n, key)?,
            "bloom_threshold" => s.bloom_threshold = parse(value, n, key)?,
            "bloom_knee" => s.bloom_knee = parse(value, n, key)?,
            "bloom_intensity" => s.bloom_intensity = parse(value, n, key)?,
            "vignette" => s.vignette = parse(value, n, key)?,
            "trail_weight" => s.trail_weight = parse(value, n, key)?,
            "format" => return Err(format!("ligne {n} : « format » répété")),
            _ => warnings.push(format!("ligne {n} : clé inconnue ignorée : « {key} »")),
        }
        if key == "preset" && s.preset >= PRESETS.len() {
            return Err(format!(
                "ligne {n} : preset de milieu {} inexistant",
                s.preset
            ));
        }
        if key == "mode" && s.mode > optics::FLUORESCENCE {
            return Err(format!(
                "ligne {n} : mode d'observation {} inexistant",
                s.mode
            ));
        }
    }
    if !format_seen {
        return Err(format!("fichier vide : « format = {FORMAT} » attendu"));
    }
    Ok((s, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn preset_et_mode_hors_limites_refuses() {
        assert!(from_text("format = morphogen-1\npreset = 99\n").is_err());
        assert!(from_text("format = morphogen-1\nmode = 7\n").is_err());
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
