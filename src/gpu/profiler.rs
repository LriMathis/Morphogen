//! Temps GPU par passe (TIMESTAMP_QUERY). Relecture tous les READ_EVERY frames, jamais attendue :
//! `map_async` puis `device.poll(Poll)` non bloquant. Sans la feature, les temps restent NaN.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Début et fin de chaque passe mesurée, dans l'ordre de `Pass`.
const QUERY_COUNT: u32 = 20;

/// Passes mesurées. Seul le premier tick de la frame est horodaté : les temps sont par tick.
#[derive(Clone, Copy)]
pub enum Pass {
    Medium = 0,
    Agents = 1,
    Trail = 2,
    Compose = 3,
    /// Plusieurs passes : début de la première descente, fin de la dernière remontée.
    Bloom = 4,
    Finish = 5,
    Bacteria = 6,
    /// Bâtonnets (bactéries dessinées au fort zoom).
    Bacilli = 7,
    /// Simulation des tissus (grille comprise).
    Tissue = 8,
    /// Dessin des cellules de tissu.
    TissueDraw = 9,
}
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
    pending_agents: bool,
    pending_bacteria: bool,
    pending_bacilli: bool,
    pending_tissue: bool,
    /// Milieu, pour `compute_steps` sous-pas (un tick).
    pub compute_ms: f32,
    pub compute_steps: u32,
    pub agents_ms: f32,
    pub trail_ms: f32,
    pub bacteria_ms: f32,
    pub compose_ms: f32,
    pub bloom_ms: f32,
    pub finish_ms: f32,
    /// NaN quand la passe est sautée (vue sous le seuil des bâtonnets).
    pub bacilli_ms: f32,
    /// NaN quand les tissus sont arrêtés.
    pub tissue_ms: f32,
    pub tissue_draw_ms: f32,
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
            pending_agents: false,
            pending_bacteria: false,
            pending_bacilli: false,
            pending_tissue: false,
            compute_ms: f32::NAN,
            compute_steps: 0,
            agents_ms: f32::NAN,
            trail_ms: f32::NAN,
            bacteria_ms: f32::NAN,
            compose_ms: f32::NAN,
            bloom_ms: f32::NAN,
            finish_ms: f32::NAN,
            bacilli_ms: f32::NAN,
            tissue_ms: f32::NAN,
            tissue_draw_ms: f32::NAN,
        }
    }

    pub fn compute_writes(&self, pass: Pass) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let first = pass as u32 * 2;
        self.queries
            .as_ref()
            .map(|q| wgpu::ComputePassTimestampWrites {
                query_set: &q.set,
                beginning_of_pass_write_index: Some(first),
                end_of_pass_write_index: Some(first + 1),
            })
    }

    /// Début seulement d'une mesure qui s'achève dans une passe de rendu (densité puis composition).
    pub fn compute_begin(&self, pass: Pass) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.queries
            .as_ref()
            .map(|q| wgpu::ComputePassTimestampWrites {
                query_set: &q.set,
                beginning_of_pass_write_index: Some(pass as u32 * 2),
                end_of_pass_write_index: None,
            })
    }

    /// `begin` / `end` : horodater le début ou la fin de cette passe (une mesure peut couvrir plusieurs passes).
    pub fn render_writes(
        &self,
        pass: Pass,
        begin: bool,
        end: bool,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let first = pass as u32 * 2;
        self.queries
            .as_ref()
            .filter(|_| begin || end)
            .map(|q| wgpu::RenderPassTimestampWrites {
                query_set: &q.set,
                beginning_of_pass_write_index: begin.then_some(first),
                end_of_pass_write_index: end.then_some(first + 1),
            })
    }

    /// Après les passes, avant `finish()` : copie les horodatages si le tampon de lecture est libre.
    /// Seules les frames qui calculent (`steps` : sous-pas du tick mesuré, > 0) sont échantillonnées.
    /// `agents` : vrai si les passes agents et traces ont été horodatées ; sinon leurs temps valent NaN
    /// (une requête non écrite dans la frame ne contient rien de fiable).
    /// `bacteria` : idem pour la passe des bactéries, `bacilli` pour celle des bâtonnets, `tissue` pour la
    /// simulation des tissus (leur dessin est horodaté à chaque frame).
    pub fn resolve(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
        agents: bool,
        bacteria: bool,
        bacilli: bool,
        tissue: bool,
    ) {
        self.frame = self.frame.wrapping_add(1);
        let Some(q) = &self.queries else { return };
        let due = self.frame >= READ_EVERY;
        if self.state.load(Ordering::Acquire) != IDLE || !due || steps == 0 {
            return;
        }
        self.frame = 0;
        self.pending_steps = steps;
        self.pending_agents = agents;
        self.pending_bacteria = bacteria;
        self.pending_bacilli = bacilli;
        self.pending_tissue = tissue;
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
                let agents = |begin, end| {
                    if self.pending_agents {
                        ms(begin, end)
                    } else {
                        f32::NAN
                    }
                };
                self.agents_ms = agents(t[2], t[3]);
                self.trail_ms = agents(t[4], t[5]);
                self.compose_ms = ms(t[6], t[7]);
                self.bloom_ms = ms(t[8], t[9]);
                self.finish_ms = ms(t[10], t[11]);
                self.bacteria_ms = if self.pending_bacteria {
                    ms(t[12], t[13])
                } else {
                    f32::NAN
                };
                self.bacilli_ms = if self.pending_bacilli {
                    ms(t[14], t[15])
                } else {
                    f32::NAN
                };
                self.tissue_ms = if self.pending_tissue {
                    ms(t[16], t[17])
                } else {
                    f32::NAN
                };
                self.tissue_draw_ms = ms(t[18], t[19]);
            }
            q.read.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
    }
}
