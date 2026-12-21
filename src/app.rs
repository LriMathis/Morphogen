//! Application fenêtrée : winit pour la fenêtre et les entrées, wgpu pour le calcul et le rendu, egui pour le panneau.

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::experiment::capture::Capture;
use crate::experiment::{apply_settings, preset};
use crate::gpu::context::{Gpu, create_instance};
use crate::gpu::profiler::{Pass, Profiler};
use crate::render::post::{Bacilli, Microscope, Sources};
use crate::sim::clock::FixedClock;
use crate::sim::medium::gpu::{InitMode, Medium};
use crate::sim::microbes::agents::{Agents, Trail};
use crate::sim::microbes::bacteria_gpu::Bacteria;
use crate::sim::tissue::gpu::Tissue;
use crate::sim::world::{BrushMode, World, WorldParams};
use crate::ui::brush::{Brush, contain_aspect};
use crate::ui::panel::{self, ExperimentUi, Settings, Stats};
use crate::ui::view::{self, View};

const SIM_SIZE: u32 = 1024;
/// Population fixe de Physarum (étape 2 : 1 M d'agents).
const AGENT_COUNT: u32 = 1 << 20;
/// Agents replacés par frame sous le pinceau d'ensemencement.
const SEED_PER_FRAME: u32 = 2048;
/// Bactéries semées par frame sous le pinceau « bactéries ».
const BACTERIA_SEED_PER_FRAME: u32 = 1024;
const STATS_EVERY: u32 = 15;
/// Facteur de zoom par cran de molette.
const ZOOM_STEP: f32 = 1.25;
/// Pixels de défilement fin (pavé tactile) qui valent un cran de molette.
const PIXELS_PER_NOTCH: f32 = 40.0;

pub fn run() -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("boucle d'événements : {e}"))?;
    let mut app = App::default();
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("boucle d'événements : {e}"))?;
    app.error.map_or(Ok(()), Err)
}

#[derive(Default)]
struct App {
    state: Option<State>,
    error: Option<String>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match State::new(event_loop) {
            Ok(state) => self.state = Some(state),
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(state) = &mut self.state
            && !state.handle(event)
        {
            event_loop.exit();
        }
    }
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    world: World,
    trail: Trail,
    medium: Medium,
    agents: Agents,
    bacteria: Bacteria,
    /// Change à chaque frame d'ensemencement : les bactéries semées ne se ressemblent pas.
    bacteria_salt: u32,
    tissue: Tissue,
    /// Point cliqué avec le pinceau « cellule souche », en attente d'un tick (une souche par clic, même en
    /// pause). Ignoré si les tissus sont arrêtés au moment du clic.
    pending_stem: Option<[f32; 2]>,
    /// Numéro du dernier organisme fondé : l'adhésion ne joue qu'à l'intérieur d'un organisme.
    organisms: u32,
    /// Sécrétion des tissus à vider une fois (tissus arrêtés ou vidés).
    clear_tissue_map: bool,
    microscope: Microscope,
    profiler: Profiler,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    clock: FixedClock,
    settings: Settings,
    stats: Stats,
    brush: Brush,
    /// Zoom et déplacement de l'observation (pas de la simulation).
    view: View,
    /// Dernière position du curseur, en pixels de fenêtre.
    cursor: [f32; 2],
    /// Glisser au clic droit en cours : la vue suit la souris.
    panning: bool,
    /// Maj enfoncée : la molette est réservée au plan focal (étape 8).
    shift: bool,
    experiment: ExperimentUi,
    capture: Capture,
    /// Traces à effacer dans la prochaine frame encodée, que les agents tournent ou non.
    clear_trail: bool,
    /// Cartes des bactéries à vider une fois (bactéries arrêtées ou vidées).
    clear_bacteria_maps: bool,
    seed_offset: u32,
    last: Instant,
    frames: u32,
    frame_accum_ms: f64,
    /// Taille nulle (réduite sous X11) ou fenêtre masquée (Wayland) : on ne dessine pas.
    zero_size: bool,
    occluded: bool,
    surface_error_logged: bool,
}

impl State {
    fn new(event_loop: &ActiveEventLoop) -> Result<Self, String> {
        let attributes = Window::default_attributes()
            .with_title("Morphogen")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|e| format!("création de la fenêtre : {e}"))?,
        );
        let instance = create_instance(Some(Box::new(Arc::clone(&window))));
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| format!("création de la surface : {e}"))?;
        let gpu = Gpu::new(&instance, Some(&surface))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("surface incompatible avec l'adaptateur")?;
        // Format 8 bits non sRGB : finish.wgsl encode lui-même le sRGB (courbe exacte).
        let caps = surface.get_capabilities(&gpu.adapter);
        let preferred = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        if let Some(format) = preferred
            .iter()
            .find(|f| caps.formats.contains(f))
            .or_else(|| caps.formats.iter().find(|f| !f.is_srgb()))
        {
            config.format = *format;
        }
        if config.format.is_srgb() {
            eprintln!(
                "Morphogen : seule une surface sRGB est disponible ({:?}) ; l'image sera encodée deux fois \
                 et paraîtra délavée.",
                config.format
            );
        }
        // Capture PNG : la surface doit pouvoir être copiée ; sinon le bouton est désactivé.
        // Il faut aussi un format 8 bits RGBA ou BGRA : la relecture suppose 4 octets par pixel.
        let capture_available = caps.usages.contains(wgpu::TextureUsages::COPY_SRC)
            && crate::experiment::capture::capturable(config.format);
        if capture_available {
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&gpu.device, &config);

        let settings = Settings::default();
        let mut world = World::new(&gpu.device);
        {
            let w = world.edit();
            apply_settings(w, &settings);
            w.init_mode = InitMode::RandomSeeds as u32;
            w.seed = settings.seed;
            set_screen(w, config.width, config.height);
        }
        let trail = Trail::new(&gpu.device, SIM_SIZE);
        let medium = Medium::new(&gpu.device, SIM_SIZE, &world, &trail);
        let agents = Agents::new(&gpu.device, &mut world, &medium, &trail, AGENT_COUNT);
        let bacteria = Bacteria::new(&gpu.device, &world, &medium, &trail);
        let tissue = Tissue::new(&gpu.device, &world, &medium, &trail);
        let microscope = Microscope::new(
            &gpu.device,
            config.format,
            Sources {
                world: &world,
                medium: &medium,
                trail: &trail,
                bacteria: &bacteria,
                tissue: &tissue,
            },
            config.width,
            config.height,
        );
        let profiler = Profiler::new(&gpu.device, &gpu.queue, gpu.timestamps);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, config.format, Default::default());

        let stats = Stats {
            adapter: gpu.adapter_name(),
            frame_ms: f32::NAN,
            gpu_medium_ms: f32::NAN,
            gpu_medium_steps: 0,
            gpu_agents_ms: f32::NAN,
            gpu_trail_ms: f32::NAN,
            gpu_bacteria_ms: f32::NAN,
            bacteria_alive: 0,
            gpu_compose_ms: f32::NAN,
            gpu_bloom_ms: f32::NAN,
            gpu_finish_ms: f32::NAN,
            gpu_bacilli_ms: f32::NAN,
            gpu_tissue_ms: f32::NAN,
            gpu_tissue_draw_ms: f32::NAN,
            tissue_alive: 0,
            zoom: 1.0,
        };
        println!("Morphogen : {}", stats.adapter);
        window.request_redraw();

        let cursor = [config.width as f32 / 2.0, config.height as f32 / 2.0];
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            world,
            trail,
            medium,
            agents,
            bacteria,
            bacteria_salt: 0,
            tissue,
            pending_stem: None,
            organisms: 0,
            clear_tissue_map: false,
            microscope,
            profiler,
            egui_ctx,
            egui_state,
            egui_renderer,
            clock: FixedClock::new(1000.0 / 60.0, 4),
            settings,
            stats,
            brush: Brush::default(),
            view: View::default(),
            // Centre de la fenêtre : une molette avant tout mouvement zoome au centre, pas dans un coin.
            cursor,
            panning: false,
            shift: false,
            capture: Capture::default(),
            clear_trail: false,
            clear_bacteria_maps: false,
            experiment: ExperimentUi {
                name: "essai".to_string(),
                presets: preset::list(),
                selected: 0,
                status: String::new(),
                capture_available,
            },
            seed_offset: 0,
            last: Instant::now(),
            frames: 0,
            frame_accum_ms: 0.0,
            zero_size: false,
            occluded: false,
            surface_error_logged: false,
        })
    }

    /// Traite un événement ; renvoie false pour quitter.
    fn handle(&mut self, event: WindowEvent) -> bool {
        let response = self.egui_state.on_window_event(&self.window, &event);
        match event {
            WindowEvent::CloseRequested => return false,
            WindowEvent::Resized(size) => {
                self.zero_size = size.width == 0 || size.height == 0;
                if !self.zero_size {
                    self.config.width = size.width;
                    self.config.height = size.height;
                    self.surface.configure(&self.gpu.device, &self.config);
                    self.microscope
                        .resize(&self.gpu.device, size.width, size.height);
                    set_screen(self.world.edit(), size.width, size.height);
                    // Le rapport d'aspect change ce que la vue couvre : on la garde dans la boîte.
                    self.set_view(view::clamp_view(self.view, size.width, size.height));
                    self.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Space),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } if !response.consumed => self.settings.paused = !self.settings.paused,
            // Touches 1 à 4 : mode d'observation. Seul un champ d'uniform change, aucune recompilation.
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } if !response.consumed => {
                if matches!(code, KeyCode::Digit0 | KeyCode::Numpad0) {
                    self.set_view(View::default());
                } else if let Some(mode) = mode_for_key(code) {
                    self.settings.mode = mode;
                    self.settings.raw = false;
                    apply_settings(self.world.edit(), &self.settings);
                } else if code == KeyCode::KeyP
                    && self.experiment.capture_available
                    && let Some(message) = self.capture.request()
                {
                    self.experiment.status = message;
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => match state {
                ElementState::Pressed
                    if !response.consumed && !self.egui_ctx.egui_wants_pointer_input() =>
                {
                    self.brush.set_active(true);
                    if self.settings.brush_mode == BrushMode::Stem && self.settings.tissue_on {
                        self.pending_stem = Some([self.brush.x, self.brush.y]);
                    }
                }
                ElementState::Released => self.brush.set_active(false),
                _ => {}
            },
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state,
                ..
            } => match state {
                ElementState::Pressed
                    if !response.consumed && !self.egui_ctx.egui_wants_pointer_input() =>
                {
                    self.panning = true
                }
                ElementState::Released => self.panning = false,
                _ => {}
            },
            WindowEvent::ModifiersChanged(modifiers) => self.shift = modifiers.state().shift_key(),
            WindowEvent::MouseWheel { delta, .. }
                if !response.consumed
                    && !self.egui_ctx.egui_wants_pointer_input()
                    && !self.shift =>
            {
                let notches = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / PIXELS_PER_NOTCH,
                };
                let [px, py] = self.cursor;
                let (w, h) = (self.config.width, self.config.height);
                self.set_view(view::zoom_at(
                    self.view,
                    px,
                    py,
                    w,
                    h,
                    ZOOM_STEP.powf(notches),
                ));
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = [position.x as f32, position.y as f32];
                let [dx, dy] = [p[0] - self.cursor[0], p[1] - self.cursor[1]];
                self.cursor = p;
                if self.panning {
                    let (w, h) = (self.config.width, self.config.height);
                    self.set_view(view::pan(self.view, dx, dy, w, h));
                } else {
                    self.update_brush();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if !occluded {
                    self.last = Instant::now(); // pas de rattrapage du temps passé masqué
                    self.window.request_redraw();
                }
            }
            // Bouton relâché hors de la fenêtre ou perte de focus : le pinceau ne doit pas rester actif.
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.brush.set_active(false);
                self.panning = false;
            }
            WindowEvent::RedrawRequested if !self.zero_size && !self.occluded => {
                if self.gpu.is_lost() {
                    eprintln!("Morphogen : le GPU a été perdu, fermeture. Relancer l'application.");
                    return false;
                }
                if self.frame() {
                    self.window.request_redraw();
                }
            }
            _ => {}
        }
        true
    }

    /// Nouvelle vue : uniform, et position du pinceau sous le curseur immobile.
    fn set_view(&mut self, v: View) {
        self.view = v;
        let w = self.world.edit();
        [w.view_x, w.view_y] = v.center;
        w.view_zoom = v.zoom;
        self.stats.zoom = v.zoom;
        self.update_brush();
    }

    fn update_brush(&mut self) {
        let [px, py] = self.cursor;
        self.brush.on_cursor(
            px,
            py,
            self.config.width,
            self.config.height,
            SIM_SIZE,
            self.view,
        );
    }

    /// Actions de la fenêtre Expérience. Les fichiers ne sont lus ou écrits qu'au clic, jamais par frame.
    /// Une nouvelle graine ou un preset chargé demandent une réinitialisation complète (`reset` des deux).
    fn handle_experiment(&mut self, actions: &mut panel::Actions) {
        if actions.new_seed {
            self.settings.next_seed();
            self.experiment.status = format!("graine {}", self.settings.seed);
            actions.reset = true;
            actions.agents_reset = true;
            actions.bacteria_reset = true;
            actions.tissue_reset = true;
        }
        if actions.capture
            && let Some(message) = self.capture.request()
        {
            self.experiment.status = message;
        }
        if actions.save {
            self.experiment.status = match preset::save(&self.experiment.name, &self.settings) {
                Ok(path) => {
                    self.experiment.presets = preset::list();
                    // La liste est triée : on la recale sur le preset qui vient d'être écrit.
                    if let Some(i) = self
                        .experiment
                        .presets
                        .iter()
                        .position(|n| *n == self.experiment.name)
                    {
                        self.experiment.selected = i;
                    }
                    format!("preset écrit : {}", path.display())
                }
                Err(e) => e,
            };
        }
        if actions.refresh_presets {
            self.experiment.presets = preset::list();
        }
        if let Some(name) = actions.load.take() {
            match preset::load(&name) {
                Ok((loaded, warnings)) => {
                    // L'état de l'interface n'est pas dans le preset : on garde celui en cours.
                    self.settings = loaded.with_ui_of(&self.settings);
                    apply_settings(self.world.edit(), &self.settings);
                    actions.reset = true;
                    actions.agents_reset = true;
                    actions.bacteria_reset = true;
                    actions.tissue_reset = true;
                    self.experiment.name = name.clone();
                    self.experiment.status = if warnings.is_empty() {
                        format!("preset « {name} » chargé (graine {})", self.settings.seed)
                    } else {
                        format!(
                            "preset « {name} » chargé, {} avertissement(s) : {}",
                            warnings.len(),
                            warnings.join(" ; ")
                        )
                    };
                }
                Err(e) => self.experiment.status = e,
            }
        }
    }

    /// Calcule et affiche une frame ; renvoie false s'il ne faut pas redemander de redraw tout de suite.
    fn frame(&mut self) -> bool {
        let now = Instant::now();
        let elapsed_ms = now.duration_since(self.last).as_secs_f64() * 1000.0;
        self.last = now;

        // Panneau d'abord : ses actions s'appliquent à ce frame.
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut actions = panel::Actions::default();
        let mut output = self.egui_ctx.run_ui(raw_input, |ui| {
            actions = panel::show(
                ui.ctx(),
                &mut self.settings,
                &self.stats,
                &mut self.experiment,
            );
        });
        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);
        if actions.params_changed || actions.world_changed {
            apply_settings(self.world.edit(), &self.settings);
        }
        self.handle_experiment(&mut actions);
        if actions.reset_view {
            self.set_view(View::default());
        }
        // La graine est fixe : réinitialiser rejoue le même tirage ; seule « nouvelle graine » la change.
        if actions.reset || actions.agents_reset {
            let w = self.world.edit();
            w.init_mode = InitMode::RandomSeeds as u32;
            w.seed = self.settings.seed;
            if actions.reset {
                self.medium.reset();
            }
            if actions.agents_reset {
                self.agents.reset();
                self.clear_trail = true;
            }
        }
        if actions.bacteria_reset {
            self.bacteria.reset();
            self.clear_bacteria_maps = true;
        }
        if actions.world_changed && !self.settings.bacteria_on {
            self.clear_bacteria_maps = true;
        }
        if actions.tissue_reset {
            self.tissue.reset();
            self.clear_tissue_map = true;
        }
        if actions.world_changed && !self.settings.tissue_on {
            self.clear_tissue_map = true;
        }
        if actions.step {
            self.settings.paused = true;
            self.clock.request_step();
        }
        if self.brush.changed {
            let w = self.world.edit();
            w.brush_x = self.brush.x;
            w.brush_y = self.brush.y;
            w.brush_active = u32::from(self.brush.active);
            self.brush.changed = false;
        }
        self.clock.paused = self.settings.paused;
        let ticks = self.clock.advance(elapsed_ms);
        // Ensemencement : les SEED_PER_FRAME agents suivants du tampon circulaire vont sous le pinceau.
        // Seulement si la simulation avance (en pause, le tampon n'avance pas) et si le pinceau est dans
        // le carré : hors du carré, le repli torique ensemencerait de l'autre côté de la carte.
        let inside = (0.0..SIM_SIZE as f32).contains(&self.brush.x)
            && (0.0..SIM_SIZE as f32).contains(&self.brush.y);
        let seeding = ticks > 0
            && inside
            && self.brush.active
            && self.settings.agents_on
            && self.settings.brush_mode == BrushMode::Agents;
        if seeding {
            let w = self.world.edit();
            w.seed_count = SEED_PER_FRAME;
            w.seed_offset = self.seed_offset;
            self.seed_offset = (self.seed_offset + SEED_PER_FRAME) % AGENT_COUNT;
        } else if self.world.params().seed_count != 0 {
            self.world.edit().seed_count = 0;
        }
        // Bactéries : naissances sous le pinceau, passées par la passe des naissances (liste libre).
        let seeding_bacteria = ticks > 0
            && inside
            && self.brush.active
            && self.settings.bacteria_on
            && self.settings.brush_mode == BrushMode::Bacteria;
        if seeding_bacteria {
            self.bacteria_salt = self.bacteria_salt.wrapping_add(1);
            let w = self.world.edit();
            w.bact_seed_count = BACTERIA_SEED_PER_FRAME;
            w.bact_seed_salt = self.bacteria_salt;
        } else if self.world.params().bact_seed_count != 0 {
            self.world.edit().bact_seed_count = 0;
        }
        // Cellule souche : une par clic, posée au premier tick qui suit ; le GPU n'en pose qu'une par
        // numéro d'organisme, même si la frame compte plusieurs ticks.
        if !self.settings.tissue_on {
            self.pending_stem = None;
        }
        let in_box = |p: [f32; 2]| p.iter().all(|v| (0.0..SIM_SIZE as f32).contains(v));
        let stem = if ticks > 0 {
            self.pending_stem.take()
        } else {
            None
        };
        if let Some(at) = stem.filter(|p| in_box(*p)) {
            self.organisms = self.organisms.wrapping_add(1).max(1);
            let w = self.world.edit();
            w.tissue_seed = 1;
            w.tissue_organism = self.organisms;
            [w.stem_x, w.stem_y] = at;
        } else if self.world.params().tissue_seed != 0 {
            self.world.edit().tissue_seed = 0;
        }

        // Textures d'egui appliquées avant l'image : si l'acquisition échoue, l'atlas de polices
        // ne doit pas être perdu (une mise à jour partielle sans allocation fait paniquer egui-wgpu).
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
            }
        }
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        // Mises à jour appliquées : à vider, sinon egui signale en debug des deltas perdus (panic).
        output.textures_delta.clear();

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                return true;
            }
            wgpu::CurrentSurfaceTexture::Timeout => return true,
            // Masquée : on attend l'événement Occluded(false) au lieu de boucler à vide.
            wgpu::CurrentSurfaceTexture::Occluded => {
                self.occluded = true;
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                if !self.surface_error_logged {
                    eprintln!("Erreur de validation de la surface (signalée une seule fois)");
                    self.surface_error_logged = true;
                }
                return true;
            }
        };
        let target = frame.texture.create_view(&Default::default());

        let paint_jobs = self
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: output.pixels_per_point,
        };

        // Uniform écrit une seule fois, avant l'encodage de toutes les passes de la frame.
        self.world.upload(&self.gpu.queue);
        let substeps = if ticks > 0 { self.settings.substeps } else { 0 };
        // Agents arrêtés : les traces continuent de décroître (sinon elles resteraient figées à l'écran
        // et continueraient de nourrir B).
        let agents_on = ticks > 0 && self.settings.agents_on;
        let trail_on = ticks > 0;
        let bacteria_on = ticks > 0 && self.settings.bacteria_on;
        let tissue_on = ticks > 0 && self.settings.tissue_on;
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        // Tissus vidés (bouton, preset, graine) : appliqué dès cette frame, même en pause ou arrêtés.
        self.tissue.encode_pending_reset(&mut encoder);
        if std::mem::take(&mut self.clear_trail) {
            self.trail.clear(&mut encoder);
        }
        // Par tick : agents, traces, puis milieu. Seul le premier tick est horodaté.
        for tick in 0..ticks.max(1) {
            let ts = |pass| {
                if tick == 0 {
                    self.profiler.compute_writes(pass)
                } else {
                    None
                }
            };
            if agents_on {
                self.agents
                    .encode_update(&mut encoder, self.medium.current, ts(Pass::Agents));
            }
            if trail_on {
                self.agents
                    .encode_trail(&mut encoder, self.medium.current, ts(Pass::Trail));
            }
            // Bactéries : la consommation et la couleur ne valent que pour ce tick. Arrêtées, leurs cartes
            // restent vides (sinon le milieu continuerait de retirer du nutriment).
            if bacteria_on
                || (ticks > 0 && tick == 0 && std::mem::take(&mut self.clear_bacteria_maps))
            {
                self.trail.clear_bacteria(&mut encoder);
            }
            if bacteria_on {
                let repulsion = self.world.params().bact_stiffness > 0.0;
                self.bacteria.encode(
                    &mut encoder,
                    self.medium.current,
                    repulsion,
                    ts(Pass::Bacteria),
                );
            }
            // Tissus : la sécrétion ne vaut que pour ce tick (arrêtés, elle reste vide).
            if tissue_on || (ticks > 0 && tick == 0 && std::mem::take(&mut self.clear_tissue_map)) {
                self.trail.clear_tissue(&mut encoder);
            }
            if tissue_on {
                self.tissue
                    .encode(&mut encoder, self.medium.current, ts(Pass::Tissue));
            }
            self.medium.encode(&mut encoder, substeps, ts(Pass::Medium));
        }
        // Bâtonnets : seulement quand la composition les lit (zoom au-delà du début du fondu).
        let bacilli = if self.view.zoom <= 0.5 * self.settings.bacilli_zoom {
            Bacilli::Skip
        } else if self.settings.bacteria_on {
            Bacilli::Draw
        } else {
            Bacilli::Clear
        };
        self.microscope.encode(
            &mut encoder,
            &target,
            self.medium.current,
            bacilli,
            &self.profiler,
        );
        // Capture avant egui : l'image du microscope, sans le panneau.
        self.capture
            .encode(&self.gpu.device, &mut encoder, &frame.texture);
        let egui_commands = self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        self.profiler.resolve(
            &mut encoder,
            substeps,
            agents_on,
            bacteria_on,
            bacilli != Bacilli::Skip,
            tissue_on,
        );
        self.bacteria.resolve(&mut encoder);
        self.tissue.resolve(&mut encoder);
        // Un seul submit par frame (les tampons d'egui passent dans le même appel).
        self.gpu.queue.submit(
            egui_commands
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
        self.profiler.after_submit(&self.gpu.device);
        self.bacteria.after_submit(&self.gpu.device);
        self.tissue.after_submit(&self.gpu.device);
        if let Some(message) = self.capture.after_submit(&self.gpu.device) {
            self.experiment.status = message;
        }

        self.frames += 1;
        self.frame_accum_ms += elapsed_ms;
        if self.frames == STATS_EVERY {
            self.stats.frame_ms = (self.frame_accum_ms / f64::from(self.frames)) as f32;
            self.stats.gpu_medium_ms = self.profiler.compute_ms;
            self.stats.gpu_medium_steps = self.profiler.compute_steps;
            self.stats.gpu_agents_ms = self.profiler.agents_ms;
            self.stats.gpu_trail_ms = self.profiler.trail_ms;
            self.stats.gpu_bacteria_ms = self.profiler.bacteria_ms;
            self.stats.bacteria_alive = self.bacteria.alive;
            self.stats.gpu_compose_ms = self.profiler.compose_ms;
            self.stats.gpu_bloom_ms = self.profiler.bloom_ms;
            self.stats.gpu_finish_ms = self.profiler.finish_ms;
            self.stats.gpu_bacilli_ms = self.profiler.bacilli_ms;
            self.stats.gpu_tissue_ms = self.profiler.tissue_ms;
            self.stats.gpu_tissue_draw_ms = self.profiler.tissue_draw_ms;
            self.stats.tissue_alive = self.tissue.alive;
            self.frames = 0;
            self.frame_accum_ms = 0.0;
        }
        true
    }
}

/// Taille de la cible de rendu et cadrage du carré de simulation.
fn set_screen(w: &mut WorldParams, width: u32, height: u32) {
    [w.aspect_x, w.aspect_y] = contain_aspect(width, height);
    w.screen_w = width as f32;
    w.screen_h = height as f32;
}

/// Touches 1 à 4 vers les modes d'observation.
fn mode_for_key(code: KeyCode) -> Option<u32> {
    use crate::render::post::optics;
    match code {
        KeyCode::Digit1 | KeyCode::Numpad1 => Some(optics::BRIGHTFIELD),
        KeyCode::Digit2 | KeyCode::Numpad2 => Some(optics::PHASE),
        KeyCode::Digit3 | KeyCode::Numpad3 => Some(optics::DARKFIELD),
        KeyCode::Digit4 | KeyCode::Numpad4 => Some(optics::FLUORESCENCE),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::post::optics;

    #[test]
    fn touches_1_a_4_vers_les_modes() {
        assert_eq!(mode_for_key(KeyCode::Digit1), Some(optics::BRIGHTFIELD));
        assert_eq!(mode_for_key(KeyCode::Digit2), Some(optics::PHASE));
        assert_eq!(mode_for_key(KeyCode::Digit3), Some(optics::DARKFIELD));
        assert_eq!(mode_for_key(KeyCode::Numpad4), Some(optics::FLUORESCENCE));
        assert_eq!(mode_for_key(KeyCode::Digit5), None);
        assert_eq!(mode_for_key(KeyCode::Space), None);
    }

    #[test]
    fn taille_d_ecran_et_cadrage() {
        let mut w = WorldParams::default();
        set_screen(&mut w, 1600, 800);
        assert_eq!([w.aspect_x, w.aspect_y], [2.0, 1.0]);
        assert_eq!([w.screen_w, w.screen_h], [1600.0, 800.0]);
    }
}
