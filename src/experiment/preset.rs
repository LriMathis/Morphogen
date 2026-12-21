//! Preset d'expérience : fichier texte `clé = valeur`, une ligne par réglage, `#` pour les commentaires.
//! La première ligne utile est `format = morphogen-1`. Une clé absente garde sa valeur par défaut.

use std::ops::RangeInclusive;

use super::limits;
use crate::render::post::optics;
use crate::sim::medium::presets::PRESETS;
use crate::ui::panel::Settings;

pub const FORMAT: &str = "morphogen-1";
/// Extension des fichiers de preset.
pub const EXTENSION: &str = "morpho";

/// Écrit les réglages de l'expérience. L'état de l'interface (pause, aide, texture brute, pinceau) n'en
/// fait pas partie. Les flottants sont écrits au plus court sans perte : la relecture est exacte.
pub fn to_text(s: &Settings) -> String {
    let lines: [(&str, String); 38] = [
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
        ("bacteria_on", s.bacteria_on.to_string()),
        ("mutation", s.mutation.to_string()),
        ("move_cost", s.move_cost.to_string()),
        ("bacteria_fluo", s.bact_fluo.to_string()),
        ("bacteria_stiffness", s.bact_stiffness.to_string()),
        ("tissue_on", s.tissue_on.to_string()),
        ("tissue_fluo", s.tissue_fluo.to_string()),
        ("tissue_stiffness", s.tissue_stiffness.to_string()),
        ("tissue_adhesion", s.tissue_adhesion.to_string()),
        ("tissue_growth", s.tissue_growth.to_string()),
        ("tissue_secretion", s.tissue_secretion.to_string()),
        ("tissue_low", s.tissue_low.to_string()),
        ("tissue_high", s.tissue_high.to_string()),
        ("tissue_upkeep", s.tissue_upkeep.to_string()),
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

/// Lit une valeur et la refuse hors de la plage du curseur correspondant (NaN et infinis compris :
/// aucune comparaison ne les place dans une plage).
fn parse_in<T>(value: &str, line: usize, key: &str, range: RangeInclusive<T>) -> Result<T, String>
where
    T: std::str::FromStr + PartialOrd + std::fmt::Display,
{
    let v: T = parse(value, line, key)?;
    if range.contains(&v) {
        Ok(v)
    } else {
        Err(format!(
            "ligne {line} : {key} = {value} hors de la plage [{}, {}]",
            range.start(),
            range.end()
        ))
    }
}

/// Lit un preset. Erreur avec numéro de ligne pour une ligne mal formée ou une valeur invalide.
/// Les clés inconnues sont ignorées et renvoyées dans `warnings`.
pub fn from_text(text: &str) -> Result<(Settings, Vec<String>), String> {
    let mut s = Settings::default();
    let mut warnings = Vec::new();
    let mut format_seen = false;
    let mut seen = std::collections::HashSet::new();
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
        if !seen.insert(key.to_string()) {
            warnings.push(format!(
                "ligne {n} : clé {key} répétée, la dernière valeur l'emporte"
            ));
        }
        match key {
            "seed" => s.seed = parse(value, n, key)?,
            "preset" => s.preset = parse(value, n, key)?,
            "f" => s.f = parse_in(value, n, key, limits::F)?,
            "k" => s.k = parse_in(value, n, key, limits::K)?,
            "substeps" => s.substeps = parse_in(value, n, key, limits::SUBSTEPS)?,
            "agents_on" => s.agents_on = parse(value, n, key)?,
            "sensor_angle_deg" => {
                s.sensor_angle_deg = parse_in(value, n, key, limits::SENSOR_ANGLE)?
            }
            "turn_angle_deg" => s.turn_angle_deg = parse_in(value, n, key, limits::TURN)?,
            "sensor_dist" => s.sensor_dist = parse_in(value, n, key, limits::SENSOR_DIST)?,
            "step" => s.step = parse_in(value, n, key, limits::STEP)?,
            "deposit" => s.deposit = parse_in(value, n, key, limits::DEPOSIT)?,
            "decay" => s.decay = parse_in(value, n, key, limits::DECAY)?,
            "coupling" => s.coupling = parse_in(value, n, key, limits::COUPLING)?,
            "trail_feed" => s.trail_feed = parse_in(value, n, key, limits::TRAIL_FEED)?,
            "mode" => s.mode = parse(value, n, key)?,
            "dapi" => s.dapi = parse(value, n, key)?,
            "gfp" => s.gfp = parse(value, n, key)?,
            "rfp" => s.rfp = parse(value, n, key)?,
            "exposure" => s.exposure = parse_in(value, n, key, limits::EXPOSURE)?,
            "bloom_threshold" => {
                s.bloom_threshold = parse_in(value, n, key, limits::BLOOM_THRESHOLD)?
            }
            "bloom_knee" => s.bloom_knee = parse_in(value, n, key, limits::BLOOM_KNEE)?,
            "bloom_intensity" => {
                s.bloom_intensity = parse_in(value, n, key, limits::BLOOM_INTENSITY)?
            }
            "vignette" => s.vignette = parse_in(value, n, key, limits::VIGNETTE)?,
            "trail_weight" => s.trail_weight = parse_in(value, n, key, limits::TRAIL_WEIGHT)?,
            "bacteria_on" => s.bacteria_on = parse(value, n, key)?,
            "mutation" => s.mutation = parse_in(value, n, key, limits::MUTATION)?,
            "move_cost" => s.move_cost = parse_in(value, n, key, limits::MOVE_COST)?,
            "bacteria_fluo" => s.bact_fluo = parse(value, n, key)?,
            "bacteria_stiffness" => {
                s.bact_stiffness = parse_in(value, n, key, limits::BACT_STIFFNESS)?
            }
            "tissue_on" => s.tissue_on = parse(value, n, key)?,
            "tissue_fluo" => s.tissue_fluo = parse(value, n, key)?,
            "tissue_stiffness" => {
                s.tissue_stiffness = parse_in(value, n, key, limits::TISSUE_STIFFNESS)?
            }
            "tissue_adhesion" => {
                s.tissue_adhesion = parse_in(value, n, key, limits::TISSUE_ADHESION)?
            }
            "tissue_growth" => s.tissue_growth = parse_in(value, n, key, limits::TISSUE_GROWTH)?,
            "tissue_secretion" => {
                s.tissue_secretion = parse_in(value, n, key, limits::TISSUE_SECRETION)?
            }
            "tissue_low" => s.tissue_low = parse_in(value, n, key, limits::TISSUE_LOW)?,
            "tissue_high" => s.tissue_high = parse_in(value, n, key, limits::TISSUE_HIGH)?,
            "tissue_upkeep" => s.tissue_upkeep = parse_in(value, n, key, limits::TISSUE_UPKEEP)?,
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
    // Seuils inversés : `kind_for` ne donnerait plus jamais de tige (deux types seulement).
    if s.tissue_low > s.tissue_high {
        return Err(format!(
            "tissue_low ({}) supérieur à tissue_high ({}) : le seuil bord / tige doit rester sous le seuil \
             tige / cœur",
            s.tissue_low, s.tissue_high
        ));
    }
    Ok((s, warnings))
}

/// Nom de fichier accepté : lettres et chiffres ASCII, `-` et `_`, 1 à 64 caractères (ni chemin ni point).
pub fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Dossier des presets, relatif au dossier de lancement.
pub const DIR: &str = "presets";

pub fn path_of(name: &str) -> std::path::PathBuf {
    std::path::Path::new(DIR).join(format!("{name}.{EXTENSION}"))
}

/// Noms des presets du dossier, triés. Lu au clic seulement, jamais par frame.
pub fn list() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(DIR)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            (path.extension()? == EXTENSION)
                .then(|| path.file_stem()?.to_str().map(str::to_owned))?
        })
        .collect();
    names.sort();
    names
}

pub fn save(name: &str, s: &Settings) -> Result<std::path::PathBuf, String> {
    if !valid_name(name) {
        return Err(format!(
            "nom invalide : « {name} » (lettres, chiffres, - et _)"
        ));
    }
    std::fs::create_dir_all(DIR).map_err(|e| format!("création de {DIR} : {e}"))?;
    let path = path_of(name);
    std::fs::write(&path, to_text(s))
        .map_err(|e| format!("écriture de {} : {e}", path.display()))?;
    Ok(path)
}

pub fn load(name: &str) -> Result<(Settings, Vec<String>), String> {
    let path = path_of(name);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("lecture de {} : {e}", path.display()))?;
    from_text(&text).map_err(|e| format!("{} : {e}", path.display()))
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
            bacteria_on: false,
            mutation: 0.07,
            move_cost: 0.02,
            bact_fluo: false,
            bact_stiffness: 0.45,
            tissue_on: false,
            tissue_fluo: false,
            tissue_stiffness: 0.6,
            tissue_adhesion: 0.25,
            tissue_growth: 0.02,
            tissue_secretion: 0.04,
            tissue_low: 0.012,
            tissue_high: 0.03,
            tissue_upkeep: 0.004,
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
    fn les_presets_de_reference_se_chargent() {
        // cargo test tourne à la racine du dépôt : presets/ y est lu tel qu'il est commité.
        let names = list();
        for expected in [
            "corail",
            "mitose",
            "organisme",
            "physarum-libre",
            "solitons",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "{expected} absent de {names:?}"
            );
        }
        for (i, name) in ["mitose", "corail", "solitons"].iter().enumerate() {
            let (s, warnings) = load(name).unwrap();
            assert!(warnings.is_empty(), "{name} : {warnings:?}");
            assert_eq!(
                (s.preset, s.f, s.k),
                (i, PRESETS[i].f, PRESETS[i].k),
                "{name}"
            );
        }
        assert_eq!(load("physarum-libre").unwrap().0.coupling, 0.0);
        let (organism, warnings) = load("organisme").unwrap();
        assert!(warnings.is_empty(), "organisme : {warnings:?}");
        assert!(organism.tissue_on && !organism.bacteria_on && !organism.agents_on);
        assert_eq!(
            organism.tissue_params(),
            Settings::default().tissue_params()
        );
    }

    #[test]
    fn noms_de_preset_acceptes_et_refuses() {
        for ok in ["mitose", "essai-2", "Physarum_toxine"] {
            assert!(valid_name(ok), "{ok}");
        }
        for bad in [
            "",
            "../etc",
            "a/b",
            "nom.morpho",
            "avec espace",
            "é",
            &"x".repeat(65),
        ] {
            assert!(!valid_name(bad), "{bad}");
        }
    }

    #[test]
    fn valeurs_hostiles_refusees() {
        for line in [
            "substeps = 4000000000",
            "substeps = 0",
            "deposit = 1e9",
            "f = NaN",
            "k = inf",
            "decay = -0.5",
            "exposure = 1e30",
        ] {
            let text = format!("format = morphogen-1\n{line}\n");
            let err = from_text(&text).expect_err(line);
            assert!(err.contains("ligne 2"), "{line} : {err}");
        }
    }

    #[test]
    fn bornes_des_plages_acceptees() {
        let text = "format = morphogen-1\nsubsteps = 32\ndeposit = 20\ntrail_feed = 0\n";
        let (s, _) = from_text(text).unwrap();
        assert_eq!((s.substeps, s.deposit, s.trail_feed), (32, 20.0, 0.0));
    }

    #[test]
    fn cle_en_double_signalee() {
        let (s, warnings) = from_text("format = morphogen-1\nf = 0.05\nf = 0.06\n").unwrap();
        assert_eq!(s.f, 0.06);
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("ligne 3") && w.contains('f')),
            "{warnings:?}"
        );
    }

    #[test]
    fn seuils_des_tissus_inverses_refuses() {
        let text = "format = morphogen-1\ntissue_low = 0.08\ntissue_high = 0.02\n";
        let err = from_text(text).unwrap_err();
        assert!(err.contains("tissue_low"), "{err}");
        let equal = "format = morphogen-1\ntissue_low = 0.01\ntissue_high = 0.01\n";
        assert!(from_text(equal).is_ok());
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
