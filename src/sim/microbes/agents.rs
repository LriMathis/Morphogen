//! Physarum sur GPU : agents en SoA (position, angle, état du générateur), dépôt en virgule fixe par
//! `atomicAdd`, puis traces floutées et décroissantes. Population fixe : pas de naissance ni de mort.
//! Bind groups créés une fois, un par texture d'état du milieu (lue pour le couplage).

use crate::sim::medium::gpu::Medium;
use crate::sim::world::{World, shader_module, world_layout_entry};

const AGENT_WORKGROUP: u32 = 256;
const GRID_WORKGROUP: u32 = 8;

/// Cartes par cellule des microbes et des tissus (`size` x `size`), créées avant le milieu et le microscope qui
/// les lisent : traces de Physarum et leur dépôt, nutriment consommé et couleur de lignée des bactéries, B
/// sécrété par les tissus.
pub struct Trail {
    pub map: wgpu::Buffer,
    tmp: wgpu::Buffer,
    pub deposit: wgpu::Buffer,
    /// Nutriment consommé par les bactéries pendant le tick (virgule fixe), retranché de R par le milieu.
    pub consumed: wgpu::Buffer,
    /// Couleur de lignée des bactéries, 3 u32 par cellule (virgule fixe), lue par le microscope.
    pub bact_color: wgpu::Buffer,
    /// B sécrété par les tissus pendant le tick (virgule fixe), ajouté à B par le milieu.
    pub secreted: wgpu::Buffer,
    pub size: u32,
}

impl Trail {
    /// Efface les traces et le dépôt. Indépendant des agents : même arrêtés, leurs anciennes traces ne
    /// doivent ni s'afficher ni nourrir B après une réinitialisation.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.map, 0, None);
        encoder.clear_buffer(&self.deposit, 0, None);
    }

    /// Début de tick des bactéries : consommation et couleur ne valent que pour le tick en cours.
    pub fn clear_bacteria(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.consumed, 0, None);
        encoder.clear_buffer(&self.bact_color, 0, None);
    }

    /// Début de tick des tissus : la sécrétion ne vaut que pour le tick en cours.
    pub fn clear_tissue(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.secreted, 0, None);
    }

    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        let bytes = u64::from(size) * u64::from(size) * 4;
        let make_sized = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let make = |label: &str| make_sized(label, bytes);
        Self {
            map: make("trail"),
            tmp: make("trail-tmp"),
            deposit: make("trail-deposit"),
            consumed: make("bacteria-consumed"),
            bact_color: make_sized("bacteria-color", bytes * 3),
            secreted: make("tissue-secreted"),
            size,
        }
    }
}

pub struct Agents {
    pub pos: wgpu::Buffer,
    pub angle: wgpu::Buffer,
    pub rng: wgpu::Buffer,
    pub count: u32,
    bind_groups: [wgpu::BindGroup; 2],
    update_pipeline: wgpu::ComputePipeline,
    init_pipeline: wgpu::ComputePipeline,
    blur_pipeline: wgpu::ComputePipeline,
    commit_pipeline: wgpu::ComputePipeline,
    grid_groups: u32,
    pending_init: bool,
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Agents {
    /// Écrit aussi `agent_count` dans l'uniform : la borne du shader et le nombre de workgroups
    /// viennent ainsi de la même valeur.
    pub fn new(
        device: &wgpu::Device,
        world: &mut World,
        medium: &Medium,
        trail: &Trail,
        count: u32,
    ) -> Self {
        world.edit().agent_count = count;
        let module = shader_module(device, "agents", include_str!("agents.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agents"),
            entries: &[
                world_layout_entry(wgpu::ShaderStages::COMPUTE),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(7),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("agents"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let make_buffer = |label: &str, stride: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(count) * stride,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let pos = make_buffer("agents-pos", 8);
        let angle = make_buffer("agents-angle", 4);
        let rng = make_buffer("agents-rng", 4);

        let make_group = |state: usize| {
            let view = medium.textures[state].create_view(&Default::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("agents"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: world.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pos.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: angle.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: rng.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: trail.deposit.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: trail.map.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: trail.tmp.as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [make_group(0), make_group(1)];

        Self {
            update_pipeline: make_pipeline("update_agents"),
            init_pipeline: make_pipeline("init_agents"),
            blur_pipeline: make_pipeline("trail_blur"),
            commit_pipeline: make_pipeline("trail_commit"),
            pos,
            angle,
            rng,
            count,
            bind_groups,
            grid_groups: trail.size.div_ceil(GRID_WORKGROUP),
            pending_init: true,
        }
    }

    /// Replace les agents en disque central au prochain `encode_update` (les traces : `Trail::clear`).
    pub fn reset(&mut self) {
        self.pending_init = true;
    }

    /// Agents placés par le CPU (self-test) : annule la réinitialisation en attente.
    pub fn skip_init(&mut self) {
        self.pending_init = false;
    }

    /// Un pas d'agents : réinitialisation éventuelle, perception, rotation, déplacement, dépôt.
    /// `medium_state` : indice de la texture courante du milieu.
    pub fn encode_update(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        medium_state: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("agents"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bind_groups[medium_state], &[]);
        let groups = self.count.div_ceil(AGENT_WORKGROUP);
        if self.pending_init {
            pass.set_pipeline(&self.init_pipeline);
            pass.dispatch_workgroups(groups, 1, 1);
            self.pending_init = false;
        }
        pass.set_pipeline(&self.update_pipeline);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Traces : flou et décroissance vers `tmp`, puis recopie et remise à zéro du dépôt.
    pub fn encode_trail(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        medium_state: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("trail"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bind_groups[medium_state], &[]);
        pass.set_pipeline(&self.blur_pipeline);
        pass.dispatch_workgroups(self.grid_groups, self.grid_groups, 1);
        pass.set_pipeline(&self.commit_pipeline);
        pass.dispatch_workgroups(self.grid_groups, self.grid_groups, 1);
    }
}
