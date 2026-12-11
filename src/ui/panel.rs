//! Panneau egui. Les réglages ne recompilent rien : ils mettent à jour des uniforms.

use crate::sim::medium::presets::PRESETS;
use crate::sim::microbes::physarum::{AgentParams, JONES, MAX_DEPOSIT};
use crate::sim::world::BrushMode;
use crate::ui::help::{self, Help};

pub struct Settings {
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
    pub trail_gain: f32,
    pub show_help: bool,
}

impl Settings {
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
            trail_gain: 0.03,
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
    pub gpu_display_ms: f32,
}

#[derive(Default)]
pub struct Actions {
    pub params_changed: bool,
    pub reset: bool,
    pub step: bool,
    /// Réglages Physarum ou affichage modifiés : l'uniform est à réécrire.
    pub world_changed: bool,
    pub agents_reset: bool,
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
    if let Some(d) = decimals {
        widget = widget.fixed_decimals(d);
    }
    ui.add(widget).on_hover_text(h.text).changed()
}

pub fn show(ctx: &egui::Context, s: &mut Settings, stats: &Stats) -> Actions {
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
            actions.params_changed |= slider(ui, &mut s.f, 0.01..=0.1, &help::F, Some(4));
            actions.params_changed |= slider(ui, &mut s.k, 0.03..=0.08, &help::K, Some(4));
            slider(ui, &mut s.substeps, 1..=32, &help::SUBSTEPS, None);
            actions.params_changed |= slider(
                ui,
                &mut s.brush_radius,
                2.0..=64.0,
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
            ui.label(format!("GPU affichage : {}", ms(stats.gpu_display_ms)));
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
            ui.horizontal(|ui| {
                ui.label(format!("{} :", help::BRUSH_MODE.label))
                    .on_hover_text(help::BRUSH_MODE.text);
                changed |= ui
                    .radio_value(&mut s.brush_mode, BrushMode::Morphogen, "morphogène B")
                    .on_hover_text(help::BRUSH_MODE.text)
                    .changed();
                changed |= ui
                    .radio_value(&mut s.brush_mode, BrushMode::Agents, "ensemencer")
                    .on_hover_text(help::BRUSH_MODE.text)
                    .changed();
            });
            changed |= slider(
                ui,
                &mut s.sensor_angle_deg,
                5.0..=90.0,
                &help::SENSOR_ANGLE,
                None,
            );
            changed |= slider(ui, &mut s.sensor_dist, 1.0..=40.0, &help::SENSOR_DIST, None);
            changed |= slider(ui, &mut s.turn_angle_deg, 5.0..=90.0, &help::TURN, None);
            changed |= slider(ui, &mut s.step, 0.2..=4.0, &help::STEP, None);
            changed |= slider(ui, &mut s.deposit, 0.5..=MAX_DEPOSIT, &help::DEPOSIT, None);
            changed |= slider(ui, &mut s.decay, 0.01..=0.5, &help::DECAY, None);
            changed |= slider(ui, &mut s.coupling, 0.0..=200.0, &help::COUPLING, None);
            changed |= slider(
                ui,
                &mut s.trail_feed,
                0.0..=0.001,
                &help::TRAIL_FEED,
                Some(5),
            );
            changed |= slider(ui, &mut s.trail_gain, 0.001..=0.2, &help::TRAIL_GAIN, None);
            actions.world_changed |= changed;
            actions.agents_reset = ui
                .button(help::AGENTS_RESET.label)
                .on_hover_text(help::AGENTS_RESET.text)
                .clicked();
        });
    help::show(ctx, &mut s.show_help);
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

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
