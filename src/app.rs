//! Application fenêtrée : winit pour la fenêtre et les entrées, wgpu pour le calcul et le rendu, egui pour le panneau.

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::gpu::context::{Gpu, create_instance};
use crate::gpu::profiler::Profiler;
use crate::render::display::Display;
use crate::sim::clock::FixedClock;
use crate::sim::medium::gpu::{InitMode, Medium};
use crate::sim::medium::gray_scott::Params;
use crate::sim::medium::presets::{DA, DB};
use crate::ui::brush::Brush;
use crate::ui::panel::{self, Settings, Stats};

const SIM_SIZE: u32 = 1024;
const STATS_EVERY: u32 = 15;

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
    medium: Medium,
    display: Display,
    profiler: Profiler,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    clock: FixedClock,
    settings: Settings,
    stats: Stats,
    brush: Brush,
    seed: u32,
    last: Instant,
    frames: u32,
    frame_accum_ms: f64,
    minimized: bool,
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
        // Format non sRGB : la palette est définie en valeurs d'affichage directes.
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(format) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = *format;
        }
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&gpu.device, &config);

        let settings = Settings::default();
        let mut medium = Medium::new(&gpu.device, SIM_SIZE);
        medium.set_params(&params_of(&settings));
        medium.reset(InitMode::RandomSeeds, 1);
        let display = Display::new(&gpu.device, config.format, &medium);
        display.resize(&gpu.queue, config.width, config.height);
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
            gpu_display_ms: f32::NAN,
        };
        println!("Morphogen : {}", stats.adapter);
        window.request_redraw();

        Ok(Self {
            window,
            surface,
            config,
            gpu,
            medium,
            display,
            profiler,
            egui_ctx,
            egui_state,
            egui_renderer,
            clock: FixedClock::new(1000.0 / 60.0, 4),
            settings,
            stats,
            brush: Brush::default(),
            seed: 2,
            last: Instant::now(),
            frames: 0,
            frame_accum_ms: 0.0,
            minimized: false,
        })
    }

    /// Traite un événement ; renvoie false pour quitter.
    fn handle(&mut self, event: WindowEvent) -> bool {
        let response = self.egui_state.on_window_event(&self.window, &event);
        match event {
            WindowEvent::CloseRequested => return false,
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if !self.minimized {
                    self.config.width = size.width;
                    self.config.height = size.height;
                    self.surface.configure(&self.gpu.device, &self.config);
                    self.display
                        .resize(&self.gpu.queue, size.width, size.height);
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
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => match state {
                ElementState::Pressed
                    if !response.consumed && !self.egui_ctx.egui_wants_pointer_input() =>
                {
                    self.brush.set_active(true)
                }
                ElementState::Released => self.brush.set_active(false),
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                self.brush.on_cursor(
                    position.x as f32,
                    position.y as f32,
                    self.config.width,
                    self.config.height,
                    SIM_SIZE,
                );
            }
            WindowEvent::RedrawRequested if !self.minimized => {
                self.frame();
                self.window.request_redraw();
            }
            _ => {}
        }
        true
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let elapsed_ms = now.duration_since(self.last).as_secs_f64() * 1000.0;
        self.last = now;

        // Panneau d'abord : ses actions s'appliquent à ce frame.
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut actions = panel::Actions::default();
        let output = self.egui_ctx.run_ui(raw_input, |ui| {
            actions = panel::show(ui.ctx(), &mut self.settings, &self.stats);
        });
        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);
        if actions.params_changed {
            self.medium.set_params(&params_of(&self.settings));
            self.brush.changed = true; // le rayon du pinceau passe par les mêmes uniforms
        }
        if actions.reset {
            self.medium.reset(InitMode::RandomSeeds, self.seed);
            self.seed = self.seed.wrapping_add(1);
        }
        if actions.step {
            self.settings.paused = true;
            self.clock.request_step();
        }
        if self.brush.changed {
            self.medium.set_brush(
                self.brush.x,
                self.brush.y,
                self.settings.brush_radius,
                self.brush.active,
            );
            self.brush.changed = false;
        }
        self.clock.paused = self.settings.paused;
        let ticks = self.clock.advance(elapsed_ms);

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                eprintln!("Erreur de validation de la surface");
                return;
            }
        };
        let target = frame.texture.create_view(&Default::default());

        let paint_jobs = self
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
            }
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: output.pixels_per_point,
        };

        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.medium.encode(
            &self.gpu.queue,
            &mut encoder,
            ticks * self.settings.substeps,
            self.profiler.compute_writes(),
        );
        self.display.encode(
            &mut encoder,
            &target,
            self.medium.current,
            self.profiler.render_writes(),
        );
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
        self.profiler.resolve(&mut encoder);
        // Un seul submit par frame (les tampons d'egui passent dans le même appel).
        self.gpu.queue.submit(
            egui_commands
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
        self.profiler.after_submit(&self.gpu.device);
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.frames += 1;
        self.frame_accum_ms += elapsed_ms;
        if self.frames == STATS_EVERY {
            self.stats.frame_ms = (self.frame_accum_ms / f64::from(self.frames)) as f32;
            self.stats.gpu_medium_ms = self.profiler.compute_ms;
            self.stats.gpu_display_ms = self.profiler.display_ms;
            self.frames = 0;
            self.frame_accum_ms = 0.0;
        }
    }
}

fn params_of(s: &Settings) -> Params {
    Params {
        f: s.f,
        k: s.k,
        da: DA,
        db: DB,
        dt: 1.0,
    }
}
