//! Tissus sur GPU (`tissue.wgsl`) : état en SoA (`body`, `info`), liste libre, compteurs atomiques, grille
//! spatiale et dispatch indirect écrit par le GPU, comme les bactéries. Tout est créé une seule fois ; le
//! compteur `alive` est relu de manière asynchrone, sans jamais attendre.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use super::model::{CAPACITY, Cell, GRID_CASE};
use crate::gpu::binding::{self, Res};
use crate::sim::grid::Spec;
use crate::sim::grid_gpu::GridGpu;
use crate::sim::medium::gpu::Medium;
use crate::sim::microbes::agents::Trail;
use crate::sim::world::{World, shader_module, world_layout_entry};

const UPDATE_WORKGROUP: u32 = 256;
/// Octets du tampon de compteurs : alive, free_top, divide, high_water, seed_now, last_organism.
const COUNTERS_BYTES: u64 = 24;
/// Arguments indirects : mise à jour (3 u32) puis naissances (3 u32).
const ARGS_BYTES: u64 = 24;
const BIRTH_ARGS_OFFSET: u64 = 12;
/// Type d'une place libre (= FREE de tissue.wgsl).
pub const FREE: u32 = 255;
const READ_EVERY: u32 = 15;
const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

pub struct Tissue {
    pub body: wgpu::Buffer,
    pub info: wgpu::Buffer,
    pub free_list: wgpu::Buffer,
    pub divide_list: wgpu::Buffer,
    pub counters: wgpu::Buffer,
    /// Gardé pour la durée de vie du tampon (lié aux bind groups).
    _motion: wgpu::Buffer,
    /// Arguments du dessin indirect des disques (4 sommets, une instance par emplacement).
    pub draw_args: wgpu::Buffer,
    pub grid: GridGpu,
    args: wgpu::Buffer,
    sim_groups: [wgpu::BindGroup; 2],
    force_group: wgpu::BindGroup,
    args_group: wgpu::BindGroup,
    keys: wgpu::ComputePipeline,
    motion_pipeline: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    birth: wgpu::ComputePipeline,
    reset_pipeline: wgpu::ComputePipeline,
    args_birth: wgpu::ComputePipeline,
    args_update: wgpu::ComputePipeline,
    pending_reset: bool,
    read: wgpu::Buffer,
    read_state: Arc<AtomicU8>,
    frame: u32,
    copied: bool,
    /// Dernière population relue (peut avoir quelques frames de retard).
    pub alive: u32,
    read_error_logged: bool,
}

impl Tissue {
    pub fn new(device: &wgpu::Device, world: &World, medium: &Medium, trail: &Trail) -> Self {
        let capacity = u64::from(CAPACITY);
        let none = wgpu::BufferUsages::empty();
        let body = binding::buffer(device, "tissue-body", capacity * 16, none);
        let info = binding::buffer(device, "tissue-info", capacity * 16, none);
        let free_list = binding::buffer(device, "tissue-free", capacity * 4, none);
        let divide_list = binding::buffer(device, "tissue-divide", capacity * 4, none);
        let counters = binding::buffer(device, "tissue-counters", COUNTERS_BYTES, none);
        let motion = binding::buffer(device, "tissue-motion", capacity * 16, none);
        let indirect = wgpu::BufferUsages::INDIRECT;
        let args = binding::buffer(device, "tissue-args", ARGS_BYTES, indirect);
        let draw_args = binding::buffer(device, "tissue-draw-args", 16, indirect);
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tissue-counters-read"),
            size: COUNTERS_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sim_size = medium.textures[0].width();
        let grid = GridGpu::new(
            device,
            "tissue-grid",
            Spec::new(sim_size, GRID_CASE),
            CAPACITY,
        );

        let c = wgpu::ShaderStages::COMPUTE;
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let rw = |b| binding::storage(b, c, false);
        let sim_layout = layout(
            "tissue-sim",
            &[
                world_layout_entry(c),
                rw(1),
                rw(2),
                rw(3),
                rw(4),
                rw(5),
                rw(6),
                rw(7),
                binding::texture(8, c),
            ],
        );
        let force_layout = layout(
            "tissue-forces",
            &[
                world_layout_entry(c),
                rw(1),
                rw(2),
                rw(3),
                rw(6),
                rw(9),
                rw(10),
                rw(11),
            ],
        );
        let args_layout = layout(
            "tissue-args",
            &[world_layout_entry(c), rw(3), rw(12), rw(13)],
        );
        let views = [
            medium.textures[0].create_view(&Default::default()),
            medium.textures[1].create_view(&Default::default()),
        ];
        let sim_group = |m: usize| {
            binding::group(
                device,
                "tissue-sim",
                &sim_layout,
                &[
                    (0, Res::Buffer(world.buffer())),
                    (1, Res::Buffer(&body)),
                    (2, Res::Buffer(&info)),
                    (3, Res::Buffer(&counters)),
                    (4, Res::Buffer(&free_list)),
                    (5, Res::Buffer(&divide_list)),
                    (6, Res::Buffer(&motion)),
                    (7, Res::Buffer(&trail.secreted)),
                    (8, Res::View(&views[m])),
                ],
            )
        };
        let sim_groups = [sim_group(0), sim_group(1)];
        let force_group = binding::group(
            device,
            "tissue-forces",
            &force_layout,
            &[
                (0, Res::Buffer(world.buffer())),
                (1, Res::Buffer(&body)),
                (2, Res::Buffer(&info)),
                (3, Res::Buffer(&counters)),
                (6, Res::Buffer(&motion)),
                (9, Res::Buffer(&grid.keys)),
                (10, Res::Buffer(&grid.start)),
                (11, Res::Buffer(&grid.sorted)),
            ],
        );
        let args_group = binding::group(
            device,
            "tissue-args",
            &args_layout,
            &[
                (0, Res::Buffer(world.buffer())),
                (3, Res::Buffer(&counters)),
                (12, Res::Buffer(&args)),
                (13, Res::Buffer(&draw_args)),
            ],
        );
        let module = shader_module(device, "tissue", include_str!("tissue.wgsl"));
        let constants = [
            ("SIM_SIZE", f64::from(sim_size)),
            ("GRID_SIDE", f64::from(grid.spec.side)),
        ];
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str| {
            binding::compute(device, layout, &module, entry, &constants)
        };
        Self {
            keys: pipeline(&force_layout, "tissue_keys"),
            motion_pipeline: pipeline(&force_layout, "tissue_motion"),
            update: pipeline(&sim_layout, "tissue_update"),
            birth: pipeline(&sim_layout, "tissue_birth"),
            reset_pipeline: pipeline(&sim_layout, "tissue_reset"),
            args_birth: pipeline(&args_layout, "tissue_args_birth"),
            args_update: pipeline(&args_layout, "tissue_args_update"),
            body,
            info,
            free_list,
            divide_list,
            counters,
            _motion: motion,
            draw_args,
            grid,
            args,
            sim_groups,
            force_group,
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

    /// Réinitialisation demandée, appliquée tout de suite, même en pause ou tissus arrêtés : la population
    /// et les arguments du dessin sont vides dès la frame qui suit le clic.
    pub fn encode_pending_reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.pending_reset {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tissue-reset"),
            timestamp_writes: None,
        });
        // Le reset n'échantillonne pas le milieu : n'importe quelle texture d'état convient.
        pass.set_bind_group(0, &self.sim_groups[0], &[]);
        pass.set_pipeline(&self.reset_pipeline);
        pass.dispatch_workgroups(CAPACITY.div_ceil(UPDATE_WORKGROUP), 1, 1);
        pass.set_bind_group(0, &self.args_group, &[]);
        pass.set_pipeline(&self.args_update);
        pass.dispatch_workgroups(1, 1, 1);
        self.pending_reset = false;
    }

    /// Vide la population au prochain `encode`.
    pub fn reset(&mut self) {
        self.pending_reset = true;
    }

    /// Population fournie par le CPU (self-test) : `n` cellules aux emplacements 0..n, les autres libres.
    pub fn upload(&mut self, queue: &wgpu::Queue, cells: &[Cell], rngs: &[u32]) {
        let n = cells.len() as u32;
        let body: Vec<[f32; 4]> = cells
            .iter()
            .map(|c| [c.pos[0], c.pos[1], c.radius, c.energy])
            .collect();
        let info: Vec<[u32; 4]> = cells
            .iter()
            .zip(rngs)
            .map(|(c, &rng)| [c.kind, c.organism, rng, c.signal.to_bits()])
            .collect();
        let free: Vec<u32> = (n..CAPACITY).rev().collect();
        let mut all_info = info;
        all_info.resize(CAPACITY as usize, [FREE, 0, 0, 0]);
        queue.write_buffer(&self.body, 0, bytemuck::cast_slice(&body));
        queue.write_buffer(&self.info, 0, bytemuck::cast_slice(&all_info));
        queue.write_buffer(&self.free_list, 0, bytemuck::cast_slice(&free));
        queue.write_buffer(
            &self.counters,
            0,
            bytemuck::cast_slice(&[n, CAPACITY - n, 0, n, 0, 0]),
        );
        let args = [n.div_ceil(UPDATE_WORKGROUP), 1, 1, 0, 1, 1];
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&args));
        queue.write_buffer(&self.draw_args, 0, bytemuck::cast_slice(&[4u32, n, 0, 0]));
        self.pending_reset = false;
    }

    /// Clés, grille, mouvements et mise à jour, sans naissances (self-test : parité d'un tick).
    pub fn encode_update_only(&self, encoder: &mut wgpu::CommandEncoder, medium_state: usize) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        self.encode_motion(&mut pass);
        pass.set_bind_group(0, &self.sim_groups[medium_state], &[]);
        pass.set_pipeline(&self.update);
        pass.dispatch_workgroups_indirect(&self.args, 0);
    }

    fn encode_motion(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.force_group, &[]);
        pass.set_pipeline(&self.keys);
        pass.dispatch_workgroups_indirect(&self.args, 0);
        self.grid.encode(pass, &self.args, 0);
        pass.set_bind_group(0, &self.force_group, &[]);
        pass.set_pipeline(&self.motion_pipeline);
        pass.dispatch_workgroups_indirect(&self.args, 0);
    }

    /// Un tick : réinitialisation éventuelle, clés, grille, mouvements, mise à jour, arguments des naissances,
    /// naissances (divisions puis cellule souche), arguments de la mise à jour suivante et du dessin.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        medium_state: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tissue"),
            timestamp_writes,
        });
        if self.pending_reset {
            pass.set_bind_group(0, &self.sim_groups[medium_state], &[]);
            pass.set_pipeline(&self.reset_pipeline);
            pass.dispatch_workgroups(CAPACITY.div_ceil(UPDATE_WORKGROUP), 1, 1);
            pass.set_bind_group(0, &self.args_group, &[]);
            pass.set_pipeline(&self.args_update);
            pass.dispatch_workgroups(1, 1, 1);
            self.pending_reset = false;
        }
        self.encode_motion(&mut pass);
        pass.set_bind_group(0, &self.sim_groups[medium_state], &[]);
        pass.set_pipeline(&self.update);
        pass.dispatch_workgroups_indirect(&self.args, 0);
        pass.set_bind_group(0, &self.args_group, &[]);
        pass.set_pipeline(&self.args_birth);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(0, &self.sim_groups[medium_state], &[]);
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
                    "Relecture de la population des tissus impossible (signalé une seule fois)"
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
