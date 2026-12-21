//! Panneau egui. Les réglages ne recompilent rien : ils mettent à jour des uniforms.

use crate::experiment::limits;
use crate::render::post::optics;
use crate::sim::medium::presets::PRESETS;
use crate::sim::microbes::bacteria::{CAPACITY as BACTERIA_CAPACITY, STIFFNESS as BACT_STIFFNESS};
use crate::sim::microbes::physarum::{AgentParams, JONES};
use crate::sim::tissue::model::{
    CAPACITY as TISSUE_CAPACITY, DEFAULT_PARAMS as TISSUE, TissueParams,
};
use crate::sim::world::BrushMode;
use crate::ui::help::{self, Help};

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Graine de l'initialisation du milieu et des agents : la même graine rejoue la même expérience.
    pub seed: u32,
    pub preset: usize,
    pub f: f32,
    pub k: f32,
    pub substeps: u32,
    pub brush_radius: f32,
    pub brush_mode: BrushMode,
    pub paused: bool,
    pub agents_on: bool,
    /// Angles en degrés dans le panneau, convertis en radians pour le GPU.
    pub sensor_angle_deg: f32,
    pub turn_angle_deg: f32,
    pub sensor_dist: f32,
    pub step: f32,
    pub deposit: f32,
    pub decay: f32,
    pub coupling: f32,
    pub trail_feed: f32,
    /// Mode d'observation, touches 1 à 4 (`optics::BRIGHTFIELD` à `optics::FLUORESCENCE`).
    pub mode: u32,
    /// Contourne le post-traitement (méthode de débogage du CLAUDE.md).
    pub raw: bool,
    pub dapi: bool,
    pub gfp: bool,
    pub rfp: bool,
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_intensity: f32,
    pub vignette: f32,
    pub trail_weight: f32,
    pub bacteria_on: bool,
    /// Probabilité de mutation de chaque gène à la division.
    pub mutation: f32,
    /// Énergie perdue par cellule parcourue.
    pub move_cost: f32,
    /// Canal de fluorescence des bactéries.
    pub bact_fluo: bool,
    /// Raideur de la répulsion entre bactéries (0 : coupée).
    pub bact_stiffness: f32,
    pub tissue_on: bool,
    /// Canal de fluorescence des tissus.
    pub tissue_fluo: bool,
    pub tissue_stiffness: f32,
    pub tissue_adhesion: f32,
    pub tissue_growth: f32,
    /// B sécrété par cellule et par sous-pas.
    pub tissue_secretion: f32,
    /// Seuils du drapeau français sur le B perçu : bord sous `low`, cœur au-dessus de `high`.
    pub tissue_low: f32,
    pub tissue_high: f32,
    pub tissue_upkeep: f32,
    /// Zoom à partir duquel les bactéries sont des bâtonnets (affichage, hors presets).
    pub bacilli_zoom: f32,
    pub show_help: bool,
}

impl Settings {
    /// Réglages chargés d'un preset, avec l'état de l'interface en cours (pause, aide, mode brut, pinceau),
    /// qui ne fait pas partie des presets.
    pub fn with_ui_of(self, current: &Settings) -> Settings {
        Settings {
            paused: current.paused,
            show_help: current.show_help,
            raw: current.raw,
            brush_mode: current.brush_mode,
            brush_radius: current.brush_radius,
            bacilli_zoom: current.bacilli_zoom,
            ..self
        }
    }

    /// Graine suivante (bouton « nouvelle graine »).
    pub fn next_seed(&mut self) {
        self.seed = self.seed.wrapping_add(1);
    }

    /// Mode envoyé au GPU : le mode brut l'emporte sur le mode choisi.
    pub fn render_mode(&self) -> u32 {
        if self.raw { optics::RAW } else { self.mode }
    }

    pub fn fluo_mask(&self) -> u32 {
        let bit = |on: bool, b: u32| if on { b } else { 0 };
        bit(self.dapi, optics::DAPI)
            | bit(self.gfp, optics::GFP)
            | bit(self.rfp, optics::RFP)
            | bit(self.bact_fluo, optics::BACT)
            | bit(self.tissue_fluo, optics::TISSUE)
    }

    pub fn tissue_params(&self) -> TissueParams {
        TissueParams {
            stiffness: self.tissue_stiffness,
            adhesion: self.tissue_adhesion,
            growth: self.tissue_growth,
            secretion: self.tissue_secretion,
            low: self.tissue_low,
            high: self.tissue_high,
            upkeep: self.tissue_upkeep,
        }
    }

    pub fn agent_params(&self) -> AgentParams {
        AgentParams {
            sensor_angle: self.sensor_angle_deg.to_radians(),
            sensor_dist: self.sensor_dist,
            turn_angle: self.turn_angle_deg.to_radians(),
            step: self.step,
            deposit: self.deposit,
            decay: self.decay,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            seed: 1,
            preset: 0,
            f: PRESETS[0].f,
            k: PRESETS[0].k,
            substeps: 16,
            brush_radius: 12.0,
            brush_mode: BrushMode::Morphogen,
            paused: false,
            agents_on: true,
            sensor_angle_deg: JONES.sensor_angle.to_degrees(),
            turn_angle_deg: JONES.turn_angle.to_degrees(),
            sensor_dist: JONES.sensor_dist,
            step: JONES.step,
            deposit: JONES.deposit,
            decay: JONES.decay,
            coupling: 20.0,
            trail_feed: 0.0,
            mode: optics::FLUORESCENCE,
            raw: false,
            dapi: true,
            gfp: true,
            rfp: true,
            exposure: 1.0,
            bloom_threshold: 1.0,
            bloom_knee: 0.5,
            // La remontée additive cumule les 5 niveaux : 0.12 donne un halo discret (réglé sur un rendu réel).
            bloom_intensity: 0.12,
            vignette: 0.25,
            // Traces de 50 à 200 sur les filaments : 0.005 les ramène au niveau de B sans saturer la phase.
            trail_weight: 0.005,
            bacteria_on: true,
            mutation: 0.02,
            move_cost: 0.01,
            bact_fluo: true,
            bact_stiffness: BACT_STIFFNESS,
            tissue_on: true,
            tissue_fluo: true,
            tissue_stiffness: TISSUE.stiffness,
            tissue_adhesion: TISSUE.adhesion,
            tissue_growth: TISSUE.growth,
            tissue_secretion: TISSUE.secretion,
            tissue_low: TISSUE.low,
            tissue_high: TISSUE.high,
            tissue_upkeep: TISSUE.upkeep,
            bacilli_zoom: 8.0,
            show_help: false,
        }
    }
}

pub struct Stats {
    pub adapter: String,
    pub frame_ms: f32,
    pub gpu_medium_ms: f32,
    pub gpu_medium_steps: u32,
    pub gpu_agents_ms: f32,
    pub gpu_trail_ms: f32,
    pub gpu_bacteria_ms: f32,
    /// Population relue de manière asynchrone (quelques frames de retard).
    pub bacteria_alive: u32,
    pub gpu_compose_ms: f32,
    pub gpu_bloom_ms: f32,
    pub gpu_finish_ms: f32,
    /// NaN quand la passe est sautée.
    pub gpu_bacilli_ms: f32,
    pub gpu_tissue_ms: f32,
    pub gpu_tissue_draw_ms: f32,
    pub tissue_alive: u32,
    /// Grossissement courant de la vue.
    pub zoom: f32,
}

#[derive(Default)]
pub struct Actions {
    pub params_changed: bool,
    pub reset: bool,
    pub step: bool,
    /// Réglages Physarum ou affichage modifiés : l'uniform est à réécrire.
    pub world_changed: bool,
    pub agents_reset: bool,
    /// Graine suivante puis réinitialisation complète.
    pub new_seed: bool,
    pub save: bool,
    /// Nom du preset à charger.
    pub load: Option<String>,
    pub refresh_presets: bool,
    pub capture: bool,
    pub bacteria_reset: bool,
    pub tissue_reset: bool,
    pub reset_view: bool,
}

/// État de la fenêtre Expérience (interface seulement, pas enregistré dans les presets).
pub struct ExperimentUi {
    pub name: String,
    pub presets: Vec<String>,
    pub selected: usize,
    /// Dernier message : fichier écrit, preset chargé, erreur.
    pub status: String,
    pub capture_available: bool,
}

fn ms(value: f32) -> String {
    if value.is_nan() {
        "indisponible".to_string()
    } else {
        format!("{value:.3} ms")
    }
}

/// Curseur avec son infobulle d'aide ; renvoie vrai si la valeur a changé.
fn slider<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    value: &mut T,
    range: std::ops::RangeInclusive<T>,
    h: &Help,
    decimals: Option<usize>,
) -> bool {
    let mut widget = egui::Slider::new(value, range).text(h.label);
    // Décimales d'affichage seulement : `fixed_decimals` arrondirait la valeur stockée à chaque frame et
    // réécrirait en silence un réglage chargé d'un preset.
    if let Some(d) = decimals {
        widget = widget.min_decimals(d);
    }
    ui.add(widget).on_hover_text(h.text).changed()
}

pub fn show(
    ctx: &egui::Context,
    s: &mut Settings,
    stats: &Stats,
    exp: &mut ExperimentUi,
) -> Actions {
    let mut actions = Actions::default();
    egui::Window::new("Morphogen : milieu")
        .default_pos([12.0, 12.0])
        .resizable(false)
        .show(ctx, |ui| {
            egui::ComboBox::from_label(help::PRESET.label)
                .selected_text(PRESETS[s.preset].name)
                .show_ui(ui, |ui| {
                    for (i, p) in PRESETS.iter().enumerate() {
                        if ui.selectable_value(&mut s.preset, i, p.name).changed() {
                            s.f = p.f;
                            s.k = p.k;
                            actions.params_changed = true;
                            actions.reset = true;
                        }
                    }
                })
                .response
                .on_hover_text(help::PRESET.text);
            actions.params_changed |= slider(ui, &mut s.f, limits::F, &help::F, Some(4));
            actions.params_changed |= slider(ui, &mut s.k, limits::K, &help::K, Some(4));
            actions.params_changed |=
                slider(ui, &mut s.substeps, limits::SUBSTEPS, &help::SUBSTEPS, None);
            ui.label(format!("{} :", help::BRUSH_MODE.label))
                .on_hover_text(help::BRUSH_MODE.text);
            ui.horizontal_wrapped(|ui| {
                for (mode, name) in [
                    (BrushMode::Morphogen, "morphogène B"),
                    (BrushMode::Agents, "ensemencer"),
                    (BrushMode::Nutrient, "nutriment"),
                    (BrushMode::Toxin, "toxine"),
                    (BrushMode::Eraser, "gomme"),
                    (BrushMode::Bacteria, "bactéries"),
                    (BrushMode::Stem, "cellule souche"),
                ] {
                    actions.params_changed |= ui
                        .radio_value(&mut s.brush_mode, mode, name)
                        .on_hover_text(help::BRUSH_MODE.text)
                        .changed();
                }
            });
            actions.params_changed |= slider(
                ui,
                &mut s.brush_radius,
                limits::BRUSH_RADIUS,
                &help::BRUSH_RADIUS,
                None,
            );
            ui.checkbox(&mut s.paused, "pause (espace)");
            ui.horizontal(|ui| {
                actions.step = ui.button("pas-à-pas (1 frame de sous-pas)").clicked();
                actions.reset |= ui.button("réinitialiser").clicked();
                if ui.button("aide").clicked() {
                    s.show_help = !s.show_help;
                }
            });
            ui.label("Survoler un réglage affiche son explication.");
            ui.separator();
            ui.label(format!("adaptateur : {}", stats.adapter));
            ui.label(format!("frame : {}", ms(stats.frame_ms)));
            ui.label(format!(
                "GPU milieu : {} pour {} sous-pas",
                ms(stats.gpu_medium_ms),
                stats.gpu_medium_steps
            ));
            if stats.gpu_medium_steps > 0 && !stats.gpu_medium_ms.is_nan() {
                let per_step = stats.gpu_medium_ms / stats.gpu_medium_steps as f32;
                ui.label(format!(
                    "soit {:.3} ms / sous-pas, {:.2} ms pour 16",
                    per_step,
                    per_step * 16.0
                ));
            }
            ui.label(format!(
                "GPU agents : {}, traces : {} (par tick)",
                ms(stats.gpu_agents_ms),
                ms(stats.gpu_trail_ms)
            ));
            ui.label(format!(
                "GPU bactéries : {} (par tick, {} vivantes)",
                ms(stats.gpu_bacteria_ms),
                stats.bacteria_alive
            ));
            let post = stats.gpu_compose_ms + stats.gpu_bloom_ms + stats.gpu_finish_ms;
            ui.label(format!(
                "GPU microscope : {} (composition {}, bloom {}, finition {})",
                ms(post),
                ms(stats.gpu_compose_ms),
                ms(stats.gpu_bloom_ms),
                ms(stats.gpu_finish_ms)
            ));
            ui.label(format!(
                "GPU bâtonnets : {}",
                if stats.gpu_bacilli_ms.is_nan() {
                    "passe sautée".to_string()
                } else {
                    ms(stats.gpu_bacilli_ms)
                }
            ));
            ui.label(format!(
                "GPU tissus : {} (par tick), dessin {}",
                ms(stats.gpu_tissue_ms),
                ms(stats.gpu_tissue_draw_ms)
            ));
        });
    egui::Window::new("Physarum")
        .default_pos([12.0, 440.0])
        .resizable(false)
        .show(ctx, |ui| {
            let mut changed = false;
            changed |= ui
                .checkbox(&mut s.agents_on, help::AGENTS_ON.label)
                .on_hover_text(help::AGENTS_ON.text)
                .changed();
            changed |= slider(
                ui,
                &mut s.sensor_angle_deg,
                limits::SENSOR_ANGLE,
                &help::SENSOR_ANGLE,
                None,
            );
            changed |= slider(
                ui,
                &mut s.sensor_dist,
                limits::SENSOR_DIST,
                &help::SENSOR_DIST,
                None,
            );
            changed |= slider(ui, &mut s.turn_angle_deg, limits::TURN, &help::TURN, None);
            changed |= slider(ui, &mut s.step, limits::STEP, &help::STEP, None);
            changed |= slider(ui, &mut s.deposit, limits::DEPOSIT, &help::DEPOSIT, None);
            changed |= slider(ui, &mut s.decay, limits::DECAY, &help::DECAY, None);
            changed |= slider(ui, &mut s.coupling, limits::COUPLING, &help::COUPLING, None);
            changed |= slider(
                ui,
                &mut s.trail_feed,
                limits::TRAIL_FEED,
                &help::TRAIL_FEED,
                Some(5),
            );
            actions.world_changed |= changed;
            actions.agents_reset = ui
                .button(help::AGENTS_RESET.label)
                .on_hover_text(help::AGENTS_RESET.text)
                .clicked();
        });
    egui::Window::new("Microscope")
        .default_pos([12.0, 760.0])
        .resizable(false)
        .show(ctx, |ui| {
            let mut changed = false;
            ui.label(help::MODE.label).on_hover_text(help::MODE.text);
            ui.horizontal_wrapped(|ui| {
                for (mode, name) in [
                    (optics::BRIGHTFIELD, "1 fond clair"),
                    (optics::PHASE, "2 contraste de phase"),
                    (optics::DARKFIELD, "3 fond noir"),
                    (optics::FLUORESCENCE, "4 fluorescence"),
                ] {
                    changed |= ui
                        .radio_value(&mut s.mode, mode, name)
                        .on_hover_text(help::MODE.text)
                        .changed();
                }
            });
            if s.mode == optics::FLUORESCENCE {
                ui.horizontal(|ui| {
                    ui.label(format!("{} :", help::CHANNELS.label))
                        .on_hover_text(help::CHANNELS.text);
                    for (on, name) in [
                        (&mut s.dapi, "DAPI"),
                        (&mut s.gfp, "GFP"),
                        (&mut s.rfp, "RFP"),
                        (&mut s.bact_fluo, "bactéries"),
                        (&mut s.tissue_fluo, "tissus"),
                    ] {
                        changed |= ui
                            .checkbox(on, name)
                            .on_hover_text(help::CHANNELS.text)
                            .changed();
                    }
                });
            }
            changed |= slider(ui, &mut s.exposure, limits::EXPOSURE, &help::EXPOSURE, None);
            changed |= slider(
                ui,
                &mut s.bloom_threshold,
                limits::BLOOM_THRESHOLD,
                &help::BLOOM_THRESHOLD,
                None,
            );
            changed |= slider(
                ui,
                &mut s.bloom_intensity,
                limits::BLOOM_INTENSITY,
                &help::BLOOM_INTENSITY,
                None,
            );
            changed |= slider(ui, &mut s.vignette, limits::VIGNETTE, &help::VIGNETTE, None);
            changed |= slider(
                ui,
                &mut s.trail_weight,
                limits::TRAIL_WEIGHT,
                &help::TRAIL_WEIGHT,
                Some(4),
            );
            ui.horizontal(|ui| {
                ui.label(format!("{} : x{:.1}", help::VIEW.label, stats.zoom))
                    .on_hover_text(help::VIEW.text);
                actions.reset_view = ui
                    .button(help::VIEW_RESET.label)
                    .on_hover_text(help::VIEW_RESET.text)
                    .clicked();
            });
            changed |= slider(
                ui,
                &mut s.bacilli_zoom,
                limits::BACILLI_ZOOM,
                &help::BACILLI_ZOOM,
                Some(1),
            );
            changed |= ui
                .checkbox(&mut s.raw, help::RAW.label)
                .on_hover_text(help::RAW.text)
                .changed();
            actions.world_changed |= changed;
        });
    egui::Window::new("Bactéries")
        .default_pos([340.0, 260.0])
        .resizable(false)
        .show(ctx, |ui| {
            let mut changed = false;
            changed |= ui
                .checkbox(&mut s.bacteria_on, help::BACTERIA_ON.label)
                .on_hover_text(help::BACTERIA_ON.text)
                .changed();
            changed |= slider(
                ui,
                &mut s.mutation,
                limits::MUTATION,
                &help::MUTATION,
                Some(3),
            );
            changed |= slider(
                ui,
                &mut s.move_cost,
                limits::MOVE_COST,
                &help::MOVE_COST,
                Some(3),
            );
            changed |= slider(
                ui,
                &mut s.bact_stiffness,
                limits::BACT_STIFFNESS,
                &help::BACT_STIFFNESS,
                Some(2),
            );
            ui.label(format!("population : {}", stats.bacteria_alive));
            if stats.bacteria_alive >= BACTERIA_CAPACITY {
                ui.label("capacité atteinte : plus aucune naissance ni ensemencement");
            }
            actions.bacteria_reset = ui
                .button(help::BACTERIA_RESET.label)
                .on_hover_text(help::BACTERIA_RESET.text)
                .clicked();
            actions.world_changed |= changed;
        });
    egui::Window::new("Tissus")
        .default_pos([340.0, 470.0])
        .resizable(false)
        .show(ctx, |ui| {
            let mut changed = false;
            changed |= ui
                .checkbox(&mut s.tissue_on, help::TISSUE_ON.label)
                .on_hover_text(help::TISSUE_ON.text)
                .changed();
            for (value, range, h, decimals) in [
                (
                    &mut s.tissue_stiffness,
                    limits::TISSUE_STIFFNESS,
                    &help::TISSUE_STIFFNESS,
                    2,
                ),
                (
                    &mut s.tissue_adhesion,
                    limits::TISSUE_ADHESION,
                    &help::TISSUE_ADHESION,
                    2,
                ),
                (
                    &mut s.tissue_growth,
                    limits::TISSUE_GROWTH,
                    &help::TISSUE_GROWTH,
                    3,
                ),
                (
                    &mut s.tissue_secretion,
                    limits::TISSUE_SECRETION,
                    &help::TISSUE_SECRETION,
                    3,
                ),
                (&mut s.tissue_low, limits::TISSUE_LOW, &help::TISSUE_LOW, 3),
                (
                    &mut s.tissue_high,
                    limits::TISSUE_HIGH,
                    &help::TISSUE_HIGH,
                    3,
                ),
                (
                    &mut s.tissue_upkeep,
                    limits::TISSUE_UPKEEP,
                    &help::TISSUE_UPKEEP,
                    4,
                ),
            ] {
                changed |= slider(ui, value, range, h, Some(decimals));
            }
            // Seuils jamais inversés (le preset refuse aussi ce cas) : le seuil bas suit le haut.
            s.tissue_low = s.tissue_low.min(s.tissue_high);
            ui.label(format!("cellules : {}", stats.tissue_alive));
            if stats.tissue_alive >= TISSUE_CAPACITY {
                ui.label("capacité atteinte : plus aucune division");
            }
            actions.tissue_reset = ui
                .button(help::TISSUE_RESET.label)
                .on_hover_text(help::TISSUE_RESET.text)
                .clicked();
            actions.world_changed |= changed;
        });
    egui::Window::new("Expérience")
        .default_pos([340.0, 12.0])
        .resizable(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("{} : {}", help::SEED.label, s.seed))
                    .on_hover_text(help::SEED.text);
                actions.new_seed = ui
                    .button(help::NEW_SEED.label)
                    .on_hover_text(help::NEW_SEED.text)
                    .clicked();
            });
            ui.horizontal(|ui| {
                ui.label(help::PRESET_NAME.label)
                    .on_hover_text(help::PRESET_NAME.text);
                ui.add(egui::TextEdit::singleline(&mut exp.name).desired_width(140.0))
                    .on_hover_text(help::PRESET_NAME.text);
                actions.save = ui
                    .button(help::SAVE.label)
                    .on_hover_text(help::SAVE.text)
                    .clicked();
            });
            ui.horizontal(|ui| {
                // Emprunt à chaque frame ; le nom n'est copié qu'au clic sur « charger ».
                let current = exp.presets.get(exp.selected).map(String::as_str);
                egui::ComboBox::from_id_salt("presets")
                    .selected_text(current.unwrap_or("(aucun)"))
                    .show_ui(ui, |ui| {
                        for (i, name) in exp.presets.iter().enumerate() {
                            ui.selectable_value(&mut exp.selected, i, name);
                        }
                    });
                if ui
                    .button(help::LOAD.label)
                    .on_hover_text(help::LOAD.text)
                    .clicked()
                {
                    actions.load = current.map(str::to_owned);
                }
                actions.refresh_presets = ui.button("actualiser").clicked();
            });
            actions.capture = ui
                .add_enabled(
                    exp.capture_available,
                    egui::Button::new(help::CAPTURE.label),
                )
                .on_hover_text(help::CAPTURE.text)
                .on_disabled_hover_text(
                    "La surface de cette carte ne permet pas la copie de l'image.",
                )
                .clicked();
            if !exp.status.is_empty() {
                ui.label(&exp.status);
            }
        });
    help::show(ctx, &mut s.show_help);
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn un_preset_charge_garde_l_etat_de_l_interface() {
        let current = Settings {
            paused: true,
            show_help: true,
            raw: true,
            brush_mode: BrushMode::Toxin,
            brush_radius: 40.0,
            f: 0.05,
            ..Settings::default()
        };
        let loaded = Settings {
            f: 0.03,
            seed: 9,
            ..Settings::default()
        };
        let merged = loaded.clone().with_ui_of(&current);
        assert_eq!((merged.f, merged.seed), (0.03, 9));
        assert!(merged.paused && merged.show_help && merged.raw);
        assert_eq!(
            (merged.brush_mode, merged.brush_radius),
            (BrushMode::Toxin, 40.0)
        );
    }

    #[test]
    fn un_curseur_ne_modifie_pas_une_valeur_dans_sa_plage() {
        // egui arrondit la valeur affichée si un nombre de décimales est imposé : une valeur chargée
        // (0.031234) ne doit pas être réécrite (0.0312) sans que l'uniform le sache.
        let ctx = egui::Context::default();
        let mut s = Settings {
            f: 0.031_234,
            trail_feed: 0.000_123_4,
            trail_weight: 0.001_234_5,
            ..Settings::default()
        };
        let before = s.clone();
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let mut exp = ExperimentUi {
                name: String::new(),
                presets: Vec::new(),
                selected: 0,
                status: String::new(),
                capture_available: false,
            };
            let stats = Stats {
                adapter: String::new(),
                frame_ms: 0.0,
                gpu_medium_ms: 0.0,
                gpu_medium_steps: 0,
                gpu_agents_ms: 0.0,
                gpu_trail_ms: 0.0,
                gpu_bacteria_ms: 0.0,
                bacteria_alive: 0,
                gpu_compose_ms: 0.0,
                gpu_bloom_ms: 0.0,
                gpu_finish_ms: 0.0,
                gpu_bacilli_ms: f32::NAN,
                gpu_tissue_ms: f32::NAN,
                gpu_tissue_draw_ms: f32::NAN,
                tissue_alive: 0,
                zoom: 1.0,
            };
            let _ = show(ui.ctx(), &mut s, &stats, &mut exp);
        });
        output.textures_delta.clear();
        assert_eq!(s, before);
    }

    #[test]
    fn nouvelle_graine_change_la_graine() {
        let mut s = Settings::default();
        let before = s.seed;
        s.next_seed();
        assert_ne!(s.seed, before);
    }

    #[test]
    fn le_mode_brut_l_emporte_et_le_masque_suit_les_cases() {
        let mut s = Settings {
            mode: optics::PHASE,
            ..Settings::default()
        };
        assert_eq!(s.render_mode(), optics::PHASE);
        s.raw = true;
        assert_eq!(s.render_mode(), optics::RAW);
        let all = optics::DAPI | optics::GFP | optics::RFP | optics::BACT | optics::TISSUE;
        assert_eq!(s.fluo_mask(), all);
        s.gfp = false;
        assert_eq!(s.fluo_mask(), all & !optics::GFP);
        s.tissue_fluo = false;
        assert_eq!(s.fluo_mask(), optics::DAPI | optics::RFP | optics::BACT);
        s.bact_fluo = false;
        assert_eq!(s.fluo_mask(), optics::DAPI | optics::RFP);
        (s.dapi, s.rfp) = (false, false);
        assert_eq!(s.fluo_mask(), 0);
    }

    #[test]
    fn reglages_par_defaut_egaux_aux_valeurs_de_jones() {
        let p = Settings::default().agent_params();
        for (got, want) in [
            (p.sensor_angle, JONES.sensor_angle),
            (p.turn_angle, JONES.turn_angle),
            (p.sensor_dist, JONES.sensor_dist),
            (p.step, JONES.step),
            (p.deposit, JONES.deposit),
            (p.decay, JONES.decay),
        ] {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
    }

    #[test]
    fn angles_du_panneau_en_degres_vers_radians() {
        let s = Settings {
            sensor_angle_deg: 90.0,
            turn_angle_deg: 180.0,
            ..Settings::default()
        };
        let p = s.agent_params();
        assert!((p.sensor_angle - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((p.turn_angle - std::f32::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn les_polices_du_panneau_contiennent_les_lettres_accentuees() {
        // Sans la fonctionnalité `default_fonts` d'egui, aucun glyphe : le texte s'affiche en rectangles.
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(egui::RawInput::default(), |_| {});
        output.textures_delta.clear();
        let font = egui::FontId::proportional(14.0);
        let help: String = crate::ui::help::SECTIONS
            .iter()
            .flat_map(|(title, items)| {
                std::iter::once(*title).chain(items.iter().flat_map(|h| [h.label, h.text]))
            })
            .collect();
        for c in "Morphogen : réinitialiser, pas-à-pas"
            .chars()
            .chain(help.chars())
            .filter(|c| !c.is_whitespace())
        {
            assert!(
                ctx.fonts_mut(|f| f.has_glyph(&font, c)),
                "glyphe manquant : {c:?}"
            );
        }
    }
}
