//! Microscope : composition HDR (`rgba16float`), bloom par chaîne de mips, finition (ACES, oculaire, sRGB).
//! Pipelines et layouts créés au démarrage ; textures et bind groups dépendant de la taille recréés
//! seulement au redimensionnement, jamais par frame.

pub mod optics;

use crate::gpu::profiler::{Pass, Profiler};
use crate::sim::medium::gpu::Medium;
use crate::sim::microbes::agents::Trail;
use crate::sim::world::{World, shader_module};

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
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
    /// Un bind group de composition par texture d'état du milieu.
    compose_groups: [wgpu::BindGroup; 2],
    sized: SizeDependent,
}

impl Microscope {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        world: &World,
        medium: &Medium,
        trail: &Trail,
        width: u32,
        height: u32,
    ) -> Self {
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
            ],
        });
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
        let compose_group = |state: usize| {
            let view = medium.textures[state].create_view(&Default::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compose"),
                layout: &compose_layout,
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
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: trail.map.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: trail.bact_color.as_entire_binding(),
                    },
                ],
            })
        };
        let compose_groups = [compose_group(0), compose_group(1)];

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
        let inputs = SizedInputs {
            world: world.buffer().clone(),
            clamp: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("microscope-clamp"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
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
            compose_groups,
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

    /// Composition, bloom et finition vers `target`. `medium_state` : texture courante du milieu.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        medium_state: usize,
        profiler: &Profiler,
    ) {
        let s = &self.sized;
        fullscreen_pass(
            encoder,
            &s.scene_view,
            true,
            &self.compose_pipeline,
            &self.compose_groups[medium_state],
            profiler.render_writes(Pass::Compose, true, true),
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
            mip_views,
            bloom0: mips[0].clone(),
            down,
            up,
            finish,
        }
    }
}
