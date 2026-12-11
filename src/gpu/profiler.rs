//! Temps GPU par passe (TIMESTAMP_QUERY). Relecture tous les READ_EVERY frames, jamais attendue :
//! `map_async` puis `device.poll(Poll)` non bloquant. Sans la feature, les temps restent NaN.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const QUERY_COUNT: u32 = 4; // début/fin du calcul, début/fin de l'affichage
const READ_EVERY: u32 = 15;
const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;

struct Queries {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
}

pub struct Profiler {
    queries: Option<Queries>,
    period_ns: f32,
    frame: u32,
    copied: bool,
    state: Arc<AtomicU8>,
    pending_steps: u32,
    pub compute_ms: f32,
    /// Nombre de sous-pas de la frame mesurée par `compute_ms`.
    pub compute_steps: u32,
    pub display_ms: f32,
}

impl Profiler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, enabled: bool) -> Self {
        let size = u64::from(QUERY_COUNT) * 8;
        let queries = enabled.then(|| Queries {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("profiler"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERY_COUNT,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("profiler-resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("profiler-read"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        });
        Self {
            queries,
            period_ns: queue.get_timestamp_period(),
            frame: 0,
            copied: false,
            state: Arc::new(AtomicU8::new(IDLE)),
            pending_steps: 0,
            compute_ms: f32::NAN,
            compute_steps: 0,
            display_ms: f32::NAN,
        }
    }

    pub fn compute_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.queries
            .as_ref()
            .map(|q| wgpu::ComputePassTimestampWrites {
                query_set: &q.set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            })
    }

    pub fn render_writes(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.queries
            .as_ref()
            .map(|q| wgpu::RenderPassTimestampWrites {
                query_set: &q.set,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            })
    }

    /// Après les passes, avant `finish()` : copie les horodatages si le tampon de lecture est libre.
    /// Seules les frames qui calculent (`steps > 0`) sont échantillonnées, pour que la mesure ait un sens.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder, steps: u32) {
        self.frame = self.frame.wrapping_add(1);
        let Some(q) = &self.queries else { return };
        let due = self.frame >= READ_EVERY;
        if self.state.load(Ordering::Acquire) != IDLE || !due || steps == 0 {
            return;
        }
        self.frame = 0;
        self.pending_steps = steps;
        encoder.resolve_query_set(&q.set, 0..QUERY_COUNT, &q.resolve, 0);
        encoder.copy_buffer_to_buffer(&q.resolve, 0, &q.read, 0, u64::from(QUERY_COUNT) * 8);
        self.copied = true;
    }

    /// Après `submit()` : lance la relecture et récupère la précédente si elle est prête, sans attendre.
    pub fn after_submit(&mut self, device: &wgpu::Device) {
        let Some(q) = &self.queries else { return };
        if self.copied {
            self.copied = false;
            self.state.store(MAPPING, Ordering::Release);
            let state = Arc::clone(&self.state);
            q.read
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    state.store(if result.is_ok() { READY } else { IDLE }, Ordering::Release);
                });
        }
        let _ = device.poll(wgpu::PollType::Poll);
        if self.state.load(Ordering::Acquire) == READY {
            if let Ok(data) = q.read.slice(..).get_mapped_range() {
                let t: &[u64] = bytemuck::cast_slice(&data);
                let ms = |begin: u64, end: u64| {
                    // Certains pilotes ne garantissent pas la monotonie : une durée négative est ignorée.
                    if end >= begin {
                        (end - begin) as f32 * self.period_ns / 1e6
                    } else {
                        f32::NAN
                    }
                };
                self.compute_ms = ms(t[0], t[1]);
                self.compute_steps = self.pending_steps;
                self.display_ms = ms(t[2], t[3]);
            }
            q.read.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
    }
}
