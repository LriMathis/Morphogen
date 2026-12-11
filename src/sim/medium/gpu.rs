//! Milieu de Gray-Scott sur GPU : deux textures Rgba16Float en ping-pong.
//! `bind_groups[i]` lit `textures[i]` et écrit `textures[1 - i]` ; tout est créé une seule fois.

use super::gray_scott::Params;

const WORKGROUP: u32 = 8;
/// Format de l'état affiché : demi-précision, filtrable (règle 4 du CLAUDE.md).
pub const STATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InitMode {
    /// Carré central (motif du self-test).
    CenterSquare = 0,
    /// Graines réparties au hasard.
    RandomSeeds = 1,
}

/// Miroir de `struct Params` dans medium.wgsl (12 f32).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    f: f32,
    k: f32,
    da: f32,
    db: f32,
    dt: f32,
    brush_radius: f32,
    brush_x: f32,
    brush_y: f32,
    brush_active: f32,
    seed: f32,
    init_mode: f32,
    _pad: f32,
}

pub struct Medium {
    pub size: u32,
    pub textures: [wgpu::Texture; 2],
    /// Indice de la texture qui contient l'état le plus récent.
    pub current: usize,
    params: GpuParams,
    param_buffer: wgpu::Buffer,
    bind_groups: [wgpu::BindGroup; 2],
    step_pipeline: wgpu::ComputePipeline,
    init_pipeline: wgpu::ComputePipeline,
    groups: u32,
    dirty: bool,
    pending_init: bool,
}

impl Medium {
    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        Self::with_format(device, size, STATE_FORMAT)
    }

    /// `Rgba32Float` sert au self-test de parité exacte ; il n'est pas filtrable, donc pas affichable tel quel.
    pub fn with_format(device: &wgpu::Device, size: u32, format: wgpu::TextureFormat) -> Self {
        let source = match format {
            wgpu::TextureFormat::Rgba16Float => include_str!("medium.wgsl").to_string(),
            wgpu::TextureFormat::Rgba32Float => {
                include_str!("medium.wgsl").replace("rgba16float", "rgba32float")
            }
            other => panic!("format d'état non pris en charge : {other:?}"),
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("medium"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("medium"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
        let param_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("medium-params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
                        resource: param_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&views[read]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&views[1 - read]),
                    },
                ],
            })
        };
        let bind_groups = [make_group(0), make_group(1)];

        Self {
            size,
            textures,
            current: 0,
            params: GpuParams {
                init_mode: InitMode::RandomSeeds as u32 as f32,
                ..bytemuck::Zeroable::zeroed()
            },
            param_buffer,
            bind_groups,
            step_pipeline,
            init_pipeline,
            groups: size.div_ceil(WORKGROUP),
            dirty: true,
            pending_init: true,
        }
    }

    pub fn set_params(&mut self, p: &Params) {
        self.params.f = p.f;
        self.params.k = p.k;
        self.params.da = p.da;
        self.params.db = p.db;
        self.params.dt = p.dt;
        self.dirty = true;
    }

    pub fn set_brush(&mut self, x: f32, y: f32, radius: f32, active: bool) {
        self.params.brush_x = x;
        self.params.brush_y = y;
        self.params.brush_radius = radius;
        self.params.brush_active = if active { 1.0 } else { 0.0 };
        self.dirty = true;
    }

    pub fn reset(&mut self, mode: InitMode, seed: u32) {
        self.params.init_mode = mode as u32 as f32;
        self.params.seed = seed as f32;
        self.dirty = true;
        self.pending_init = true;
    }

    pub fn current_texture(&self) -> &wgpu::Texture {
        &self.textures[self.current]
    }

    /// Enregistre la réinitialisation éventuelle puis `steps` pas, dans une seule passe de calcul.
    pub fn encode(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        if self.dirty {
            queue.write_buffer(&self.param_buffer, 0, bytemuck::bytes_of(&self.params));
            self.dirty = false;
        }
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
            pass.set_pipeline(&self.step_pipeline);
            for _ in 0..steps {
                pass.set_bind_group(0, &self.bind_groups[self.current], &[]);
                pass.dispatch_workgroups(self.groups, self.groups, 1);
                self.current = 1 - self.current;
            }
        }
    }
}
