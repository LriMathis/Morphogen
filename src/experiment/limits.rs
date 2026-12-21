//! Plages des réglages : une seule source pour les curseurs du panneau et la validation des presets.
//! Un preset hors de ces plages est refusé, ce qui garantit aussi qu'un curseur ne modifie jamais une
//! valeur chargée (egui borne la valeur à sa plage à l'affichage).

use std::ops::RangeInclusive;

use crate::sim::microbes::physarum::MAX_DEPOSIT;

pub const F: RangeInclusive<f32> = 0.01..=0.1;
pub const K: RangeInclusive<f32> = 0.03..=0.08;
pub const SUBSTEPS: RangeInclusive<u32> = 1..=32;
pub const SENSOR_ANGLE: RangeInclusive<f32> = 5.0..=90.0;
pub const SENSOR_DIST: RangeInclusive<f32> = 1.0..=40.0;
pub const TURN: RangeInclusive<f32> = 5.0..=90.0;
pub const STEP: RangeInclusive<f32> = 0.2..=4.0;
pub const DEPOSIT: RangeInclusive<f32> = 0.5..=MAX_DEPOSIT;
pub const DECAY: RangeInclusive<f32> = 0.01..=0.5;
pub const COUPLING: RangeInclusive<f32> = 0.0..=200.0;
pub const TRAIL_FEED: RangeInclusive<f32> = 0.0..=0.001;
pub const EXPOSURE: RangeInclusive<f32> = 0.1..=8.0;
pub const BLOOM_THRESHOLD: RangeInclusive<f32> = 0.0..=4.0;
pub const BLOOM_KNEE: RangeInclusive<f32> = 0.0..=2.0;
pub const BLOOM_INTENSITY: RangeInclusive<f32> = 0.0..=2.0;
pub const VIGNETTE: RangeInclusive<f32> = 0.0..=1.0;
pub const TRAIL_WEIGHT: RangeInclusive<f32> = 0.0005..=0.05;
pub const BRUSH_RADIUS: RangeInclusive<f32> = 2.0..=64.0;
pub const MUTATION: RangeInclusive<f32> = 0.0..=0.2;
/// Au moins 4 : le fondu commence à la moitié, et sous x2 presque toute la boîte serait dessinée en bâtonnets.
pub const BACILLI_ZOOM: RangeInclusive<f32> = 4.0..=32.0;
pub const MOVE_COST: RangeInclusive<f32> = 0.0..=0.05;
pub const BACT_STIFFNESS: RangeInclusive<f32> = 0.0..=1.0;
pub const TISSUE_STIFFNESS: RangeInclusive<f32> = 0.05..=1.0;
pub const TISSUE_ADHESION: RangeInclusive<f32> = 0.0..=0.5;
pub const TISSUE_GROWTH: RangeInclusive<f32> = 0.0..=0.05;
pub const TISSUE_SECRETION: RangeInclusive<f32> = 0.0..=0.1;
pub const TISSUE_LOW: RangeInclusive<f32> = 0.0..=0.1;
pub const TISSUE_HIGH: RangeInclusive<f32> = 0.0..=0.2;
pub const TISSUE_UPKEEP: RangeInclusive<f32> = 0.0..=0.02;
