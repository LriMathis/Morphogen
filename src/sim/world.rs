//! `WorldParams` : le seul uniform de la simulation (règle du CLAUDE.md), réécrit au plus une fois par frame.
//! Toutes les passes l'incluent par `world.wgsl`, préfixé à leur source au démarrage.

use super::medium::gray_scott::Params;
use super::microbes::physarum::AgentParams;
use super::tissue::model::TissueParams;

/// Source WGSL de la structure, à préfixer aux shaders qui lisent `world`.
pub const WORLD_WGSL: &str = include_str!("world.wgsl");

/// Pinceau : dépose du morphogène B ou ensemence des agents.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BrushMode {
    #[default]
    Morphogen = 0,
    Agents = 1,
    Nutrient = 2,
    Toxin = 3,
    Eraser = 4,
    Bacteria = 5,
    /// Une cellule souche de tissu par clic (nouvel organisme).
    Stem = 6,
}

/// Miroir de `struct World` (world.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldParams {
    // milieu
    pub f: f32,
    pub k: f32,
    pub da: f32,
    pub db: f32,
    pub dt: f32,
    pub brush_x: f32,
    pub brush_y: f32,
    pub brush_radius: f32,
    pub brush_active: u32,
    pub brush_mode: u32,
    pub seed: u32,
    pub init_mode: u32,
    // Physarum
    pub sensor_angle: f32,
    pub sensor_dist: f32,
    pub turn_angle: f32,
    pub step_len: f32,
    pub deposit: f32,
    pub decay: f32,
    /// Poids du morphogène B dans le champ perçu par les agents.
    pub coupling: f32,
    /// Apport des traces au morphogène B (couplage inverse, 0 par défaut).
    pub trail_feed: f32,
    pub agent_count: u32,
    pub seed_offset: u32,
    pub seed_count: u32,
    /// Sous-pas du milieu par tick : la consommation des bactéries y est répartie.
    pub substeps: u32,
    // microscope
    pub aspect_x: f32,
    pub aspect_y: f32,
    /// Poids des traces dans la densité observée et le canal GFP.
    pub trail_weight: f32,
    /// Mode d'observation (`optics::BRIGHTFIELD` à `optics::RAW`).
    pub mode: u32,
    pub fluo_mask: u32,
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_intensity: f32,
    /// Largeur du bord doux de l'oculaire, en fraction de son rayon.
    pub vignette: f32,
    /// Taille de la cible de rendu en pixels.
    pub screen_w: f32,
    pub screen_h: f32,
    // bactéries
    /// Naissances d'ensemencement de ce tick (pinceau « bactéries »).
    pub bact_seed_count: u32,
    /// Change à chaque frame : les bactéries ensemencées ne se ressemblent pas d'une frame à l'autre.
    pub bact_seed_salt: u32,
    pub bact_mutation: f32,
    pub bact_move_cost: f32,
    // vue (zoom et déplacement, `ui::view`)
    /// Centre de la vue, en fraction de la boîte.
    pub view_x: f32,
    pub view_y: f32,
    pub view_zoom: f32,
    /// Zoom à partir duquel les bactéries sont entièrement dessinées en bâtonnets (fondu depuis la moitié).
    pub bacilli_zoom: f32,
    // répulsion des bactéries et tissus (étape 6)
    /// Raideur de la répulsion entre bactéries (0 : coupée).
    pub bact_stiffness: f32,
    /// Cellules souches posées à ce tick (0 ou 1, au pinceau).
    pub tissue_seed: u32,
    /// Numéro d'organisme de la prochaine cellule souche.
    pub tissue_organism: u32,
    pub tissue_stiffness: f32,
    pub tissue_adhesion: f32,
    pub tissue_growth: f32,
    pub tissue_secretion: f32,
    /// Seuils du drapeau français sur B.
    pub tissue_low: f32,
    pub tissue_high: f32,
    pub tissue_upkeep: f32,
    /// Point cliqué avec le pinceau « cellule souche » (cellules) : la souche y naît, même si le curseur a
    /// bougé avant le tick qui la pose.
    pub stem_x: f32,
    pub stem_y: f32,
}

impl WorldParams {
    pub fn set_medium(&mut self, p: &Params) {
        self.f = p.f;
        self.k = p.k;
        self.da = p.da;
        self.db = p.db;
        self.dt = p.dt;
    }

    pub fn set_tissue(&mut self, p: &TissueParams) {
        self.tissue_stiffness = p.stiffness;
        self.tissue_adhesion = p.adhesion;
        self.tissue_growth = p.growth;
        self.tissue_secretion = p.secretion;
        self.tissue_low = p.low;
        self.tissue_high = p.high;
        self.tissue_upkeep = p.upkeep;
    }

    pub fn set_agents(&mut self, p: &AgentParams) {
        self.sensor_angle = p.sensor_angle;
        self.sensor_dist = p.sensor_dist;
        self.turn_angle = p.turn_angle;
        self.step_len = p.step;
        self.deposit = p.deposit;
        self.decay = p.decay;
    }
}

/// L'uniform et sa copie CPU ; `upload` l'écrit au plus une fois par frame, et seulement s'il a changé.
pub struct World {
    params: WorldParams,
    buffer: wgpu::Buffer,
    dirty: bool,
}

impl World {
    pub fn new(device: &wgpu::Device) -> Self {
        // Vue entière par défaut : un zoom nul diviserait par zéro dans la composition.
        let params = WorldParams {
            view_x: 0.5,
            view_y: 0.5,
            view_zoom: 1.0,
            bacilli_zoom: 8.0,
            ..WorldParams::default()
        };
        Self {
            params,
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("world"),
                size: std::mem::size_of::<WorldParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            dirty: true,
        }
    }

    pub fn params(&self) -> &WorldParams {
        &self.params
    }

    /// Accès en écriture : marque l'uniform à renvoyer.
    pub fn edit(&mut self) -> &mut WorldParams {
        self.dirty = true;
        &mut self.params
    }

    pub fn upload(&mut self, queue: &wgpu::Queue) {
        if self.dirty {
            queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&self.params));
            self.dirty = false;
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// Module WGSL précédé de la structure `World` (au démarrage seulement).
pub fn shader_module(device: &wgpu::Device, label: &str, body: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{WORLD_WGSL}\n{body}").into()),
    })
}

/// Entrée de layout pour l'uniform du monde (binding 0 de chaque passe).
pub fn world_layout_entry(visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_structure_rust_a_la_taille_de_la_structure_wgsl() {
        // Un champ de 4 octets par ligne « nom: type, » dans le bloc `struct World`.
        let body = WORLD_WGSL
            .split("struct World {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("struct World introuvable");
        let fields = body
            .lines()
            .map(str::trim)
            .filter(|l| l.ends_with("f32,") || l.ends_with("u32,"))
            .count();
        assert_eq!(fields * 4, std::mem::size_of::<WorldParams>());
    }

    #[test]
    fn taille_multiple_de_16_octets() {
        let size = std::mem::size_of::<WorldParams>();
        assert!(size >= 16 && size.is_multiple_of(16), "{size}");
    }
}
