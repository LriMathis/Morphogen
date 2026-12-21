//! Microscope : bactéries en bâtonnets (au fort zoom), composition HDR (`rgba16float`), bloom par chaîne
//! de mips, finition (ACES, oculaire, sRGB).
//! Pipelines et layouts créés au démarrage ; textures et bind groups dépendant de la taille recréés
//! seulement au redimensionnement, jamais par frame.

pub mod optics;

use crate::gpu::profiler::{Pass, Profiler};
use crate::sim::medium::gpu::Medium;
use crate::sim::microbes::agents::Trail;
use crate::sim::microbes::bacteria::CAPACITY;
use crate::sim::microbes::bacteria_gpu::Bacteria;
use crate::sim::tissue::gpu::Tissue;
use crate::sim::world::{World, shader_module};

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Carte de densité : f32 pour garder la parité exacte avec `optics::density`.
const DENSITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
use optics::{BLOOM_LEVELS, bloom_sizes};

const FULLSCREEN: &str = include_str!("fullscreen.wgsl");

fn module(device: &wgpu::Device, label: &str, body: &str) -> wgpu::ShaderModule {
    shader_module(device, label, &format!("{FULLSCREEN}\n{body}"))
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(layout)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Une passe plein écran : cible effacée (`clear`) ou conservée (mélange additif de la remontée).
fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    clear: bool,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("microscope"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if clear {
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                } else {
                    wgpu::LoadOp::Load
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

/// Ressources qui dépendent de la taille de la cible.
struct SizeDependent {
    scene_view: wgpu::TextureView,
    /// Bâtonnets à la taille de l'écran, lus par la composition.
    bacilli: wgpu::Texture,
    bacilli_view: wgpu::TextureView,
    /// Cellules de tissu à la taille de l'écran, lues par la composition.
    tissue: wgpu::Texture,
    tissue_view: wgpu::TextureView,
    /// Un bind group de composition par texture d'état du milieu.
    compose: [wgpu::BindGroup; 2],
    mip_views: Vec<wgpu::TextureView>,
    /// Niveau 0 du bloom après remontée, relu par le self-test.
    bloom0: wgpu::Texture,
    /// Descente : `down[0]` lit la scène, `down[i]` lit le niveau i - 1.
    down: Vec<wgpu::BindGroup>,
    /// Remontée : `up[i]` lit le niveau i + 1 et s'ajoute au niveau i.
    up: Vec<wgpu::BindGroup>,
    finish: wgpu::BindGroup,
}

/// Ce qu'il faut pour recréer `SizeDependent` au redimensionnement.
struct SizedInputs {
    world: wgpu::Buffer,
    /// ClampToEdge : le bloom ne doit pas ramener la lumière du bord opposé de l'écran.
    clamp: wgpu::Sampler,
    /// Repeat pour la composition : la boîte est torique, comme la simulation.
    repeat: wgpu::Sampler,
    compose_layout: wgpu::BindGroupLayout,
    medium: [wgpu::Texture; 2],
    trail: wgpu::Buffer,
    bact_color: wgpu::Buffer,
    density: wgpu::TextureView,
    nearest: wgpu::Sampler,
    bloom_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,
}

pub struct Microscope {
    inputs: SizedInputs,
    compose_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
    finish_pipeline: wgpu::RenderPipeline,
    bacilli_pipeline: wgpu::RenderPipeline,
    bacilli_group: wgpu::BindGroup,
    tissue_pipeline: wgpu::RenderPipeline,
    tissue_group: wgpu::BindGroup,
    tissue_draw_args: wgpu::Buffer,
    density_pipeline: wgpu::ComputePipeline,
    density_groups: [wgpu::BindGroup; 2],
    sim_size: u32,
    cull_reset_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    cull_group: wgpu::BindGroup,
    /// Arguments de la mise à jour des bactéries (groupes de 256 jusqu'à `high_water`), réutilisés par le tri.
    cull_args: wgpu::Buffer,
    draw_args: wgpu::Buffer,
    sized: SizeDependent,
}

/// Passe des bâtonnets dans une frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bacilli {
    /// Zoom sous le fondu : la composition ne lit pas la texture, la passe est sautée (aucun coût).
    Skip,
    /// Bactéries arrêtées : texture vidée seulement.
    Clear,
    Draw,
}

/// Ce que le microscope observe : l'uniform et les ressources GPU de la simulation.
#[derive(Clone, Copy)]
pub struct Sources<'a> {
    pub world: &'a World,
    pub medium: &'a Medium,
    pub trail: &'a Trail,
    pub bacteria: &'a Bacteria,
    pub tissue: &'a Tissue,
}

impl Microscope {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        sources: Sources<'_>,
        width: u32,
        height: u32,
    ) -> Self {
        let Sources {
            world,
            medium,
            trail,
            bacteria,
            tissue,
        } = sources;
        // Côté de la boîte en cellules.
        let sim_size = medium.textures[0].width();
        let compose_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compose"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                sampler_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(5),
                sampler_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                texture_entry(9),
            ],
        });
        // Carte de densité (density.wgsl) : à la taille de la simulation, recalculée à chaque frame.
        let density = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("microscope-density"),
            size: wgpu::Extent3d {
                width: sim_size,
                height: sim_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DENSITY_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let compute_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let read_storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let density_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("density"),
            entries: &[
                crate::sim::world::world_layout_entry(wgpu::ShaderStages::COMPUTE),
                compute_entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                compute_entry(2, read_storage),
                compute_entry(3, read_storage),
                compute_entry(
                    4,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: DENSITY_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
            ],
        });
        let density_view = density.create_view(&Default::default());
        let density_group = |state: usize| {
            let view = medium.textures[state].create_view(&Default::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("density"),
                layout: &density_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: world.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: trail.map.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: trail.bact_color.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&density_view),
                    },
                ],
            })
        };
        let density_groups = [density_group(0), density_group(1)];
        let density_module = shader_module(device, "density", include_str!("density.wgsl"));
        let density_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("density"),
                bind_group_layouts: &[Some(&density_layout)],
                ..Default::default()
            });
        let density_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("density"),
            layout: Some(&density_pipeline_layout),
            module: &density_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let vertex_storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bacilli_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bacilli"),
            entries: &[
                uniform_entry(0),
                vertex_storage(1),
                vertex_storage(2),
                vertex_storage(3),
            ],
        });
        // Tri des bâtonnets (bacilli_cull.wgsl) : liste des visibles et arguments du dessin indirect.
        let visible = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bacilli-visible"),
            size: u64::from(CAPACITY) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let draw_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bacilli-draw-args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cull_storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bacilli-cull"),
            entries: &[
                crate::sim::world::world_layout_entry(wgpu::ShaderStages::COMPUTE),
                cull_storage(1, true),
                cull_storage(2, true),
                cull_storage(3, true),
                cull_storage(4, false),
                cull_storage(5, false),
            ],
        });
        let cull_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bacilli-cull"),
            layout: &cull_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: world.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bacteria.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bacteria.genes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bacteria.counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: visible.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: draw_args.as_entire_binding(),
                },
            ],
        });
        let cull_module = shader_module(device, "bacilli-cull", include_str!("bacilli_cull.wgsl"));
        let cull_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bacilli-cull"),
            bind_group_layouts: &[Some(&cull_layout)],
            ..Default::default()
        });
        let sim_constant = [("SIM_SIZE", f64::from(sim_size))];
        let cull_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&cull_pipeline_layout),
                module: &cull_module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &sim_constant,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let cull_reset_pipeline = cull_pipeline("cull_reset");
        let cull_pipeline = cull_pipeline("cull");
        let bloom_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                sampler_entry(2),
                uniform_entry(3),
            ],
        });
        let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("finish"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                texture_entry(2),
                sampler_entry(3),
            ],
        });

        let compose = module(device, "compose", include_str!("compose.wgsl"));
        let bloom = module(device, "bloom", include_str!("bloom.wgsl"));
        let finish = module(device, "finish", include_str!("finish.wgsl"));
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };

        // Repeat pour la composition : la boîte est torique, comme la simulation.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("microscope"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let compose_pipeline = pipeline(
            device,
            &compose_layout,
            &compose,
            "fs_main",
            HDR_FORMAT,
            None,
        );
        let prefilter_pipeline = pipeline(
            device,
            &bloom_layout,
            &bloom,
            "fs_prefilter",
            HDR_FORMAT,
            None,
        );
        let down_pipeline = pipeline(device, &bloom_layout, &bloom, "fs_down", HDR_FORMAT, None);
        let up_pipeline = pipeline(
            device,
            &bloom_layout,
            &bloom,
            "fs_up",
            HDR_FORMAT,
            Some(additive),
        );
        let finish_pipeline = pipeline(
            device,
            &finish_layout,
            &finish,
            "fs_main",
            target_format,
            None,
        );
        let bacilli_module = shader_module(device, "bacilli", include_str!("bacilli.wgsl"));
        let bacilli_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bacilli"),
                bind_group_layouts: &[Some(&bacilli_layout)],
                ..Default::default()
            });
        let constants = [("SIM_SIZE", f64::from(sim_size))];
        let bacilli_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bacilli"),
            layout: Some(&bacilli_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &bacilli_module,
                entry_point: Some("vs_bacilli"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &bacilli_module,
                entry_point: Some("fs_bacilli"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: additive.color,
                        alpha: additive.color,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let bacilli_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bacilli"),
            layout: &bacilli_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: world.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bacteria.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bacteria.genes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: visible.as_entire_binding(),
                },
            ],
        });
        // Cellules de tissu (tissue_draw.wgsl) : même cible et même mélange additif que les bâtonnets.
        let tissue_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tissue-draw"),
            entries: &[uniform_entry(0), vertex_storage(1), vertex_storage(2)],
        });
        let tissue_module = shader_module(device, "tissue-draw", include_str!("tissue_draw.wgsl"));
        let tissue_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tissue-draw"),
                bind_group_layouts: &[Some(&tissue_layout)],
                ..Default::default()
            });
        let tissue_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tissue-draw"),
            layout: Some(&tissue_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &tissue_module,
                entry_point: Some("vs_tissue"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &tissue_module,
                entry_point: Some("fs_tissue"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: additive.color,
                        alpha: additive.color,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let tissue_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tissue-draw"),
            layout: &tissue_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: world.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tissue.body.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tissue.info.as_entire_binding(),
                },
            ],
        });
        let inputs = SizedInputs {
            world: world.buffer().clone(),
            clamp: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("microscope-clamp"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            repeat: sampler,
            compose_layout,
            medium: medium.textures.clone(),
            trail: trail.map.clone(),
            bact_color: trail.bact_color.clone(),
            density: density_view,
            nearest: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("microscope-nearest"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                ..Default::default()
            }),
            bloom_layout,
            finish_layout,
        };
        let sized = inputs.build(device, width, height);
        Self {
            inputs,
            compose_pipeline,
            prefilter_pipeline,
            down_pipeline,
            up_pipeline,
            finish_pipeline,
            bacilli_pipeline,
            bacilli_group,
            tissue_pipeline,
            tissue_group,
            tissue_draw_args: tissue.draw_args.clone(),
            density_pipeline,
            density_groups,
            sim_size,
            cull_reset_pipeline,
            cull_pipeline,
            cull_group,
            cull_args: bacteria.update_args().clone(),
            draw_args,
            sized,
        }
    }

    /// Recrée la scène, la chaîne de bloom et leurs bind groups (au redimensionnement seulement).
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.sized = self.inputs.build(device, width, height);
    }

    /// Niveau 0 de la chaîne de bloom (demi-résolution), après remontée.
    pub fn bloom_level0(&self) -> &wgpu::Texture {
        &self.sized.bloom0
    }

    /// Arguments du dessin indirect des bâtonnets, écrits par le tri (relus par le self-test).
    pub fn bacilli_draw_args(&self) -> &wgpu::Buffer {
        &self.draw_args
    }

    /// Texture des bâtonnets (relue par le self-test).
    pub fn bacilli_texture(&self) -> &wgpu::Texture {
        &self.sized.bacilli
    }

    /// Texture des tissus (relue par le self-test).
    pub fn tissue_texture(&self) -> &wgpu::Texture {
        &self.sized.tissue
    }

    /// Cellules de tissu : quads instanciés jusqu'au plus haut emplacement (`draw_indirect`), à chaque frame
    /// et à tout zoom ; sans cellule, le dessin est vide et la texture seulement vidée.
    pub fn encode_tissue(&self, encoder: &mut wgpu::CommandEncoder, profiler: &Profiler) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tissue-draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.sized.tissue_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: profiler.render_writes(Pass::TissueDraw, true, true),
            ..Default::default()
        });
        pass.set_pipeline(&self.tissue_pipeline);
        pass.set_bind_group(0, &self.tissue_group, &[]);
        pass.draw_indirect(&self.tissue_draw_args, 0);
    }

    /// Bâtonnets : quads instanciés, nombre d'instances écrit par le GPU (`draw_indirect`).
    pub fn encode_bacilli(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bacilli: Bacilli,
        profiler: &Profiler,
    ) {
        if bacilli == Bacilli::Skip {
            return;
        }
        let draw = bacilli == Bacilli::Draw;
        if draw {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bacilli-cull"),
                timestamp_writes: profiler.compute_begin(Pass::Bacilli),
            });
            pass.set_bind_group(0, &self.cull_group, &[]);
            pass.set_pipeline(&self.cull_reset_pipeline);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cull_pipeline);
            pass.dispatch_workgroups_indirect(&self.cull_args, 0);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bacilli"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.sized.bacilli_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            // Mesure du tri (s'il a lieu) à la fin du dessin.
            timestamp_writes: profiler.render_writes(Pass::Bacilli, !draw, true),
            ..Default::default()
        });
        if draw {
            pass.set_pipeline(&self.bacilli_pipeline);
            pass.set_bind_group(0, &self.bacilli_group, &[]);
            pass.draw_indirect(&self.draw_args, 0);
        }
    }

    /// Bâtonnets, composition, bloom et finition vers `target`. `medium_state` : texture courante du milieu.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        medium_state: usize,
        bacilli: Bacilli,
        profiler: &Profiler,
    ) {
        self.encode_bacilli(encoder, bacilli, profiler);
        self.encode_tissue(encoder, profiler);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("density"),
                timestamp_writes: profiler.compute_begin(Pass::Compose),
            });
            pass.set_pipeline(&self.density_pipeline);
            pass.set_bind_group(0, &self.density_groups[medium_state], &[]);
            let groups = self.sim_size.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, 1);
        }
        let s = &self.sized;
        // La composition mesurée inclut la passe de densité qui la précède.
        fullscreen_pass(
            encoder,
            &s.scene_view,
            true,
            &self.compose_pipeline,
            &s.compose[medium_state],
            profiler.render_writes(Pass::Compose, false, true),
        );
        // Bloom : horodaté du début de la première descente à la fin de la dernière remontée.
        for (i, group) in s.down.iter().enumerate() {
            let pipeline = if i == 0 {
                &self.prefilter_pipeline
            } else {
                &self.down_pipeline
            };
            let ts = profiler.render_writes(Pass::Bloom, i == 0, false);
            fullscreen_pass(encoder, &s.mip_views[i], true, pipeline, group, ts);
        }
        for i in (0..BLOOM_LEVELS - 1).rev() {
            let ts = profiler.render_writes(Pass::Bloom, false, i == 0);
            fullscreen_pass(
                encoder,
                &s.mip_views[i],
                false,
                &self.up_pipeline,
                &s.up[i],
                ts,
            );
        }
        fullscreen_pass(
            encoder,
            target,
            true,
            &self.finish_pipeline,
            &s.finish,
            profiler.render_writes(Pass::Finish, true, true),
        );
    }
}

fn hdr_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("microscope-hdr"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl SizedInputs {
    fn build(&self, device: &wgpu::Device, width: u32, height: u32) -> SizeDependent {
        let scene_view = hdr_texture(device, width, height).create_view(&Default::default());
        let bacilli = hdr_texture(device, width, height);
        let bacilli_view = bacilli.create_view(&Default::default());
        let tissue = hdr_texture(device, width, height);
        let tissue_view = tissue.create_view(&Default::default());
        let compose_group = |state: usize| {
            let view = self.medium[state].create_view(&Default::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compose"),
                layout: &self.compose_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.world.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.repeat),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.trail.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.bact_color.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&bacilli_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.clamp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&self.density),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&self.nearest),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&tissue_view),
                    },
                ],
            })
        };
        let compose = [compose_group(0), compose_group(1)];
        // Taille impaire : la cible fait floor(src / 2), l'échantillonnage se décale d'au plus un
        // demi-texel source, invisible sur un halo.
        let sizes = bloom_sizes(width, height);
        let mips: Vec<wgpu::Texture> = sizes
            .iter()
            .map(|&(w, h)| hdr_texture(device, w, h))
            .collect();
        let mip_views: Vec<wgpu::TextureView> = mips
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();

        // Bind group de bloom : source, et `info` = taille de la cible, taille d'un texel de la source.
        let bloom_group = |source: &wgpu::TextureView, src: (u32, u32), dst: (u32, u32)| {
            let info = [
                dst.0 as f32,
                dst.1 as f32,
                1.0 / src.0 as f32,
                1.0 / src.1 as f32,
            ];
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom-info"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .expect("tampon d'info du bloom projeté")
                .copy_from_slice(bytemuck::cast_slice(&info));
            buffer.unmap();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom"),
                layout: &self.bloom_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.world.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.clamp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffer.as_entire_binding(),
                    },
                ],
            })
        };
        let full = (width.max(1), height.max(1));
        let mut down = Vec::with_capacity(BLOOM_LEVELS);
        down.push(bloom_group(&scene_view, full, sizes[0]));
        for i in 1..BLOOM_LEVELS {
            down.push(bloom_group(&mip_views[i - 1], sizes[i - 1], sizes[i]));
        }
        let up = (0..BLOOM_LEVELS - 1)
            .map(|i| bloom_group(&mip_views[i + 1], sizes[i + 1], sizes[i]))
            .collect();
        let finish = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("finish"),
            layout: &self.finish_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.world.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mip_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.clamp),
                },
            ],
        });
        SizeDependent {
            scene_view,
            bacilli,
            bacilli_view,
            tissue,
            tissue_view,
            compose,
            mip_views,
            bloom0: mips[0].clone(),
            down,
            up,
            finish,
        }
    }
}
