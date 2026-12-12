//! Bactéries sur GPU : état en SoA (`state`, `genes`), liste libre, compteurs atomiques et dispatch
//! indirect écrit par le GPU. Tous les buffers, pipelines et bind groups sont créés une seule fois.
//! Le compteur `alive` est relu de manière asynchrone, sans jamais attendre (comme le profileur).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use super::agents::Trail;
use super::bacteria::{Bacterium, CAPACITY};
use crate::sim::medium::gpu::Medium;
use crate::sim::world::{World, shader_module, world_layout_entry};

const UPDATE_WORKGROUP: u32 = 256;
/// Octets du tampon de compteurs : alive, free_top, divide, high_water.
const COUNTERS_BYTES: u64 = 16;
/// Arguments indirects : mise à jour (3 u32) puis naissances (3 u32).
const ARGS_BYTES: u64 = 24;
const BIRTH_ARGS_OFFSET: u64 = 12;
const READ_EVERY: u32 = 15;
const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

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

pub struct Bacteria {
    pub state: wgpu::Buffer,
    pub genes: wgpu::Buffer,
    pub free_list: wgpu::Buffer,
    pub divide_list: wgpu::Buffer,
    pub counters: wgpu::Buffer,
    args: wgpu::Buffer,
    groups: [wgpu::BindGroup; 2],
    args_group: wgpu::BindGroup,
    update: wgpu::ComputePipeline,
    birth: wgpu::ComputePipeline,
    reset_pipeline: wgpu::ComputePipeline,
    args_birth: wgpu::ComputePipeline,
    args_update: wgpu::ComputePipeline,
    pending_reset: bool,
    // Relecture asynchrone du compteur `alive`.
    read: wgpu::Buffer,
    read_state: Arc<AtomicU8>,
    frame: u32,
    copied: bool,
    /// Dernière population relue (peut avoir quelques frames de retard).
    pub alive: u32,
    read_error_logged: bool,
}

impl Bacteria {
    pub fn new(device: &wgpu::Device, world: &World, medium: &Medium, trail: &Trail) -> Self {
        let capacity = u64::from(CAPACITY);
        let make = |label: &str, bytes: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | extra,
                mapped_at_creation: false,
            })
        };
        let none = wgpu::BufferUsages::empty();
        let state = make("bacteria-state", capacity * 16, none);
        let genes = make("bacteria-genes", capacity * 16, none);
        let free_list = make("bacteria-free", capacity * 4, none);
        let divide_list = make("bacteria-divide", capacity * 4, none);
        let counters = make("bacteria-counters", COUNTERS_BYTES, none);
        let args = make("bacteria-args", ARGS_BYTES, wgpu::BufferUsages::INDIRECT);
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bacteria-counters-read"),
            size: COUNTERS_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bacteria"),
            entries: &[
                world_layout_entry(wgpu::ShaderStages::COMPUTE),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                storage_entry(6),
                storage_entry(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let args_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bacteria-args"),
            entries: &[
                world_layout_entry(wgpu::ShaderStages::COMPUTE),
                storage_entry(1),
                storage_entry(2),
            ],
        });
        let module = shader_module(device, "bacteria", include_str!("bacteria.wgsl"));
        let args_module =
            shader_module(device, "bacteria-args", include_str!("bacteria_args.wgsl"));
        let pipeline = |layout: &wgpu::BindGroupLayout,
                        module: &wgpu::ShaderModule,
                        entry: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(layout)],
                ..Default::default()
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let group = |medium_state: usize| {
            let view = medium.textures[medium_state].create_view(&Default::default());
            let entries = [
                world.buffer(),
                &state,
                &genes,
                &free_list,
                &divide_list,
                &counters,
                &trail.consumed,
                &trail.bact_color,
            ];
            let mut bindings: Vec<wgpu::BindGroupEntry> = entries
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            bindings.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&view),
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bacteria"),
                layout: &layout,
                entries: &bindings,
            })
        };
        let groups = [group(0), group(1)];
        let args_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bacteria-args"),
            layout: &args_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: world.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: args.as_entire_binding(),
                },
            ],
        });

        Self {
            update: pipeline(&layout, &module, "update"),
            birth: pipeline(&layout, &module, "birth"),
            reset_pipeline: pipeline(&layout, &module, "reset"),
            args_birth: pipeline(&args_layout, &args_module, "args_birth"),
            args_update: pipeline(&args_layout, &args_module, "args_update"),
            state,
            genes,
            free_list,
            divide_list,
            counters,
            args,
            groups,
            args_group,
            pending_reset: true,
            read,
            read_state: Arc::new(AtomicU8::new(IDLE)),
            frame: 0,
            copied: false,
            alive: 0,
            read_error_logged: false,
        }
    }

    /// Arguments du dispatch indirect de la mise à jour (groupes de 256 jusqu'à `high_water`), écrits par
    /// le GPU à la fin de chaque tick : la passe de tri des bâtonnets les réutilise.
    pub fn update_args(&self) -> &wgpu::Buffer {
        &self.args
    }

    /// Vide la population au prochain `encode`.
    pub fn reset(&mut self) {
        self.pending_reset = true;
    }

    /// Population fournie par le CPU (self-test) : `n` bactéries aux emplacements 0..n, les autres libres.
    pub fn upload(&mut self, queue: &wgpu::Queue, population: &[Bacterium], rngs: &[u32]) {
        let n = population.len() as u32;
        let state: Vec<[f32; 4]> = population
            .iter()
            .map(|b| [b.pos[0], b.pos[1], b.angle, b.energy])
            .collect();
        let genes: Vec<[u32; 4]> = population
            .iter()
            .zip(rngs)
            .map(|(b, &rng)| [b.genome, b.memory.to_bits(), rng, 1])
            .collect();
        let free: Vec<u32> = (n..CAPACITY).rev().collect();
        queue.write_buffer(&self.state, 0, bytemuck::cast_slice(&state));
        queue.write_buffer(&self.genes, 0, bytemuck::cast_slice(&genes));
        queue.write_buffer(&self.free_list, 0, bytemuck::cast_slice(&free));
        let counters = [n, CAPACITY - n, 0, n];
        queue.write_buffer(&self.counters, 0, bytemuck::cast_slice(&counters));
        let args = [n.div_ceil(UPDATE_WORKGROUP), 1, 1, 0, 1, 1];
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&args));
        self.pending_reset = false;
    }

    /// Une seule passe de mise à jour (self-test : parité d'un tick, sans naissances).
    pub fn encode_update_only(&self, encoder: &mut wgpu::CommandEncoder, medium_state: usize) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &self.groups[medium_state], &[]);
        pass.set_pipeline(&self.update);
        pass.dispatch_workgroups_indirect(&self.args, 0);
    }

    /// Un tick : mise à jour, arguments des naissances, naissances (divisions puis ensemencement),
    /// arguments de la mise à jour suivante. Toutes les tailles de dispatch viennent du GPU.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        medium_state: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bacteria"),
            timestamp_writes,
        });
        if self.pending_reset {
            pass.set_bind_group(0, &self.groups[medium_state], &[]);
            pass.set_pipeline(&self.reset_pipeline);
            pass.dispatch_workgroups(CAPACITY.div_ceil(UPDATE_WORKGROUP), 1, 1);
            pass.set_bind_group(0, &self.args_group, &[]);
            pass.set_pipeline(&self.args_update);
            pass.dispatch_workgroups(1, 1, 1);
            self.pending_reset = false;
        }
        pass.set_bind_group(0, &self.groups[medium_state], &[]);
        pass.set_pipeline(&self.update);
        pass.dispatch_workgroups_indirect(&self.args, 0);
        pass.set_bind_group(0, &self.args_group, &[]);
        pass.set_pipeline(&self.args_birth);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(0, &self.groups[medium_state], &[]);
        pass.set_pipeline(&self.birth);
        pass.dispatch_workgroups_indirect(&self.args, BIRTH_ARGS_OFFSET);
        pass.set_bind_group(0, &self.args_group, &[]);
        pass.set_pipeline(&self.args_update);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Avant `finish()` : copie les compteurs tous les READ_EVERY frames si la relecture précédente est finie.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.frame += 1;
        if self.frame < READ_EVERY || self.read_state.load(Ordering::Acquire) != IDLE {
            return;
        }
        self.frame = 0;
        encoder.copy_buffer_to_buffer(&self.counters, 0, &self.read, 0, COUNTERS_BYTES);
        self.copied = true;
    }

    /// Après `submit()` : lance la relecture, récupère la précédente si elle est prête, sans attendre.
    pub fn after_submit(&mut self, device: &wgpu::Device) {
        if self.copied {
            self.copied = false;
            self.read_state.store(MAPPING, Ordering::Release);
            let state = Arc::clone(&self.read_state);
            self.read
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    state.store(
                        if result.is_ok() { READY } else { FAILED },
                        Ordering::Release,
                    );
                });
        }
        let _ = device.poll(wgpu::PollType::Poll);
        if self.read_state.load(Ordering::Acquire) == FAILED {
            if !self.read_error_logged {
                eprintln!(
                    "Relecture de la population des bactéries impossible (signalé une seule fois)"
                );
                self.read_error_logged = true;
            }
            self.read_state.store(IDLE, Ordering::Release);
        }
        if self.read_state.load(Ordering::Acquire) == READY {
            if let Ok(data) = self.read.slice(..).get_mapped_range() {
                self.alive = bytemuck::cast_slice::<u8, u32>(&data)[0];
            }
            self.read.unmap();
            self.read_state.store(IDLE, Ordering::Release);
        }
    }
}
