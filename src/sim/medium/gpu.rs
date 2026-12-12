//! Milieu de Gray-Scott sur GPU : deux textures Rgba16Float en ping-pong.
//! `bind_groups[i]` lit `textures[i]` et écrit `textures[1 - i]` ; tout est créé une seule fois.
//! Paramètres lus dans l'uniform `World` ; les traces de Physarum peuvent nourrir B (`trail_feed`).

use crate::sim::microbes::agents::Trail;
use crate::sim::world::{World, shader_module, world_layout_entry};

const WORKGROUP: u32 = 8;
/// Format de l'état affiché : demi-précision, filtrable (règle 6 du CLAUDE.md).
pub const STATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InitMode {
    /// Carré central (motif du self-test).
    CenterSquare = 0,
    /// Graines réparties au hasard.
    RandomSeeds = 1,
    /// Carré central, gradient de nutriment et carré de toxine (vérification de la chimie).
    Chemistry = 2,
}

pub struct Medium {
    pub textures: [wgpu::Texture; 2],
    /// Indice de la texture qui contient l'état le plus récent.
    pub current: usize,
    bind_groups: [wgpu::BindGroup; 2],
    step_pipeline: wgpu::ComputePipeline,
    nutrient_pipeline: wgpu::ComputePipeline,
    init_pipeline: wgpu::ComputePipeline,
    groups: u32,
    pending_init: bool,
}

impl Medium {
    /// `trail` : cartes des microbes ; le milieu lit les traces (si `trail_feed` est non nul) et la
    /// consommation de nutriment des bactéries.
    pub fn new(device: &wgpu::Device, size: u32, world: &World, trail: &Trail) -> Self {
        Self::with_format(device, size, STATE_FORMAT, world, trail)
    }

    /// `Rgba32Float` sert au self-test de parité exacte ; il n'est pas filtrable, donc pas affichable tel quel.
    pub fn with_format(
        device: &wgpu::Device,
        size: u32,
        format: wgpu::TextureFormat,
        world: &World,
        trail: &Trail,
    ) -> Self {
        let source = match format {
            wgpu::TextureFormat::Rgba16Float => include_str!("medium.wgsl").to_string(),
            wgpu::TextureFormat::Rgba32Float => {
                include_str!("medium.wgsl").replace("rgba16float", "rgba32float")
            }
            other => panic!("format d'état non pris en charge : {other:?}"),
        };
        let module = shader_module(device, "medium", &source);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("medium"),
            entries: &[
                world_layout_entry(wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                crate::gpu::binding::storage(5, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("medium"),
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
        let step_pipeline = make_pipeline("step_main");
        let nutrient_pipeline = make_pipeline("nutrient_main");
        let init_pipeline = make_pipeline("init_main");

        let make_texture = || {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("medium-state"),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let textures = [make_texture(), make_texture()];
        let views = [
            textures[0].create_view(&Default::default()),
            textures[1].create_view(&Default::default()),
        ];
        let make_group = |read: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("medium"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: world.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&views[read]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&views[1 - read]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: trail.map.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: trail.consumed.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: trail.secreted.as_entire_binding(),
                    },
                ],
            })
        };
        let bind_groups = [make_group(0), make_group(1)];

        Self {
            textures,
            current: 0,
            bind_groups,
            step_pipeline,
            nutrient_pipeline,
            init_pipeline,
            groups: size.div_ceil(WORKGROUP),
            pending_init: true,
        }
    }

    /// Réinitialise l'état au prochain `encode`, selon `init_mode` et `seed` de l'uniform.
    pub fn reset(&mut self) {
        self.pending_init = true;
    }

    pub fn current_texture(&self) -> &wgpu::Texture {
        &self.textures[self.current]
    }

    /// Un tick : réinitialisation éventuelle, passe nutriment (si `steps` > 0), puis `steps` sous-pas, dans une
    /// seule passe de calcul.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("medium"),
            timestamp_writes,
        });
        if self.pending_init {
            pass.set_pipeline(&self.init_pipeline);
            pass.set_bind_group(0, &self.bind_groups[1], &[]); // écrit textures[0]
            pass.dispatch_workgroups(self.groups, self.groups, 1);
            self.current = 0;
            self.pending_init = false;
        }
        if steps > 0 {
            // Passe nutriment du tick, puis les sous-pas.
            pass.set_pipeline(&self.nutrient_pipeline);
            pass.set_bind_group(0, &self.bind_groups[self.current], &[]);
            pass.dispatch_workgroups(self.groups, self.groups, 1);
            self.current = 1 - self.current;
            pass.set_pipeline(&self.step_pipeline);
            for _ in 0..steps {
                pass.set_bind_group(0, &self.bind_groups[self.current], &[]);
                pass.dispatch_workgroups(self.groups, self.groups, 1);
                self.current = 1 - self.current;
            }
        }
    }
}
