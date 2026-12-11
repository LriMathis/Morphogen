//! Panneau egui. Les réglages ne recompilent rien : ils mettent à jour des uniforms.

use crate::sim::medium::presets::PRESETS;

pub struct Settings {
    pub preset: usize,
    pub f: f32,
    pub k: f32,
    pub substeps: u32,
    pub brush_radius: f32,
    pub paused: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            preset: 0,
            f: PRESETS[0].f,
            k: PRESETS[0].k,
            substeps: 16,
            brush_radius: 12.0,
            paused: false,
        }
    }
}

pub struct Stats {
    pub adapter: String,
    pub frame_ms: f32,
    pub gpu_medium_ms: f32,
    pub gpu_medium_steps: u32,
    pub gpu_display_ms: f32,
}

#[derive(Default)]
pub struct Actions {
    pub params_changed: bool,
    pub reset: bool,
    pub step: bool,
}

fn ms(value: f32) -> String {
    if value.is_nan() {
        "indisponible".to_string()
    } else {
        format!("{value:.3} ms")
    }
}

pub fn show(ctx: &egui::Context, s: &mut Settings, stats: &Stats) -> Actions {
    let mut actions = Actions::default();
    egui::Window::new("Morphogen : milieu")
        .default_pos([12.0, 12.0])
        .resizable(false)
        .show(ctx, |ui| {
            egui::ComboBox::from_label("preset")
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
                });
            actions.params_changed |= ui
                .add(
                    egui::Slider::new(&mut s.f, 0.01..=0.1)
                        .text("f")
                        .fixed_decimals(4),
                )
                .changed();
            actions.params_changed |= ui
                .add(
                    egui::Slider::new(&mut s.k, 0.03..=0.08)
                        .text("k")
                        .fixed_decimals(4),
                )
                .changed();
            ui.add(egui::Slider::new(&mut s.substeps, 1..=32).text("sous-pas / frame"));
            actions.params_changed |= ui
                .add(egui::Slider::new(&mut s.brush_radius, 2.0..=64.0).text("rayon du pinceau"))
                .changed();
            ui.checkbox(&mut s.paused, "pause (espace)");
            ui.horizontal(|ui| {
                actions.step = ui.button("pas-à-pas (1 frame de sous-pas)").clicked();
                actions.reset |= ui.button("réinitialiser").clicked();
            });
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
            ui.label(format!("GPU affichage : {}", ms(stats.gpu_display_ms)));
        });
    actions
}

#[cfg(test)]
mod tests {
    #[test]
    fn les_polices_du_panneau_contiennent_les_lettres_accentuees() {
        // Sans la fonctionnalité `default_fonts` d'egui, aucun glyphe : le texte s'affiche en rectangles.
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(egui::RawInput::default(), |_| {});
        output.textures_delta.clear();
        let font = egui::FontId::proportional(14.0);
        for c in "Morphogen : réinitialiser, pas-à-pas".chars() {
            assert!(
                ctx.fonts_mut(|f| f.has_glyph(&font, c)),
                "glyphe manquant : {c:?}"
            );
        }
    }
}
