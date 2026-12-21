//! L'expérimentateur : presets reproductibles et captures PNG.

pub mod capture;
pub mod limits;
pub mod png;
pub mod preset;

use crate::sim::medium::gray_scott::Params;
use crate::sim::medium::presets::{DA, DB};
use crate::sim::world::WorldParams;
use crate::ui::panel::Settings;

/// Recopie les réglages du panneau dans l'uniform (milieu, Physarum, pinceau, affichage).
pub fn apply_settings(w: &mut WorldParams, s: &Settings) {
    w.set_medium(&Params {
        f: s.f,
        k: s.k,
        da: DA,
        db: DB,
        dt: 1.0,
    });
    w.set_agents(&s.agent_params());
    w.coupling = s.coupling;
    w.trail_feed = s.trail_feed;
    w.trail_weight = s.trail_weight;
    w.mode = s.render_mode();
    w.fluo_mask = s.fluo_mask();
    w.exposure = s.exposure;
    w.bloom_threshold = s.bloom_threshold;
    w.bloom_knee = s.bloom_knee;
    w.bloom_intensity = s.bloom_intensity;
    w.vignette = s.vignette;
    w.bacilli_zoom = s.bacilli_zoom;
    w.substeps = s.substeps;
    w.bact_mutation = s.mutation;
    w.bact_move_cost = s.move_cost;
    w.bact_stiffness = s.bact_stiffness;
    w.set_tissue(&s.tissue_params());
    w.brush_mode = s.brush_mode as u32;
    w.brush_radius = s.brush_radius;
}
