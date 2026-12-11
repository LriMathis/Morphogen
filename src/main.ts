import { describeWebGpuSupport } from "./gpu/support";
import { initGpu } from "./gpu/device";
import { GpuProfiler } from "./gpu/profiler";
import { FixedClock } from "./sim/clock";
import { InitMode, Medium } from "./sim/medium/medium";
import { DIFFUSION, PRESETS } from "./sim/medium/presets";
import { Display } from "./render/display";
import { BrushInput } from "./ui/input";
import { createGui, type Settings, type Stats } from "./ui/gui";

const SIM_SIZE = 1024;
const STATS_EVERY = 15;
const MAX_RESTARTS = 3;
let restarts = 0;

const canvas = document.querySelector<HTMLCanvasElement>("#view")!;
const messageEl = document.querySelector<HTMLDivElement>("#message")!;

function showMessage(text: string): void {
  messageEl.textContent = text;
  messageEl.style.display = "grid";
}

async function start(): Promise<void> {
  const unsupported = describeWebGpuSupport(navigator);
  if (unsupported) return showMessage(unsupported);

  const gpu = await initGpu(canvas);
  const { device } = gpu;

  if (new URLSearchParams(location.search).has("selftest")) {
    const { runSelfTest } = await import("./dev/self-test");
    return showMessage(await runSelfTest(device));
  }

  const medium = await Medium.create(device, SIM_SIZE);
  const display = await Display.create(device, gpu.context, gpu.format, medium);
  const profiler = new GpuProfiler(device, gpu.timestamps);
  const clock = new FixedClock(1000 / 60, 4);
  const brush = new BrushInput(canvas, display.aspect, SIM_SIZE);

  const settings: Settings = { preset: "mitosis", ...PRESETS.mitosis, substeps: 16, brushRadius: 12, paused: false };
  const stats: Stats = { frameMs: "-", gpuMedium: "-", gpuDisplay: "-" };
  const gp = { ...DIFFUSION, f: settings.f, k: settings.k, dt: 1 };
  let seed = 1;

  const applyParams = (): void => {
    gp.f = settings.f;
    gp.k = settings.k;
    medium.setParams(gp);
  };
  const gui = createGui(settings, stats, {
    onParams: () => {
      applyParams();
      brush.changed = true; // le rayon du pinceau est transmis au prochain frame
    },
    onReset: () => medium.reset(InitMode.RandomSeeds, seed++),
    onStep: () => {
      settings.paused = true;
      clock.requestStep();
    },
  });
  applyParams();
  medium.reset(InitMode.RandomSeeds, seed++);

  const resize = (): void => {
    const dpr = Math.min(window.devicePixelRatio, 2);
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    display.resize(canvas.width, canvas.height);
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  const onKey = (e: KeyboardEvent): void => {
    if (e.code === "Space") {
      e.preventDefault();
      settings.paused = !settings.paused;
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
    }
  };
  window.addEventListener("keydown", onKey);

  const commands: GPUCommandBuffer[] = [];
  let last = performance.now();
  let frameAccum = 0;
  let frames = 0;
  let rafId = 0;
  let running = true;

  const frame = (now: number): void => {
    const elapsed = now - last;
    last = now;
    clock.paused = settings.paused;
    const ticks = clock.advance(elapsed);

    if (brush.changed) {
      medium.setBrush(brush.x, brush.y, settings.brushRadius, brush.active);
      brush.changed = false;
    }

    const encoder = device.createCommandEncoder();
    medium.encode(encoder, ticks * settings.substeps, profiler.computeWrites);
    display.encode(encoder, profiler.renderWrites);
    profiler.resolve(encoder);
    commands[0] = encoder.finish();
    device.queue.submit(commands);
    profiler.afterSubmit();

    frameAccum += elapsed;
    if (++frames === STATS_EVERY) {
      stats.frameMs = (frameAccum / frames).toFixed(2);
      stats.gpuMedium = Number.isNaN(profiler.computeMs) ? "indisponible" : profiler.computeMs.toFixed(3);
      stats.gpuDisplay = Number.isNaN(profiler.renderMs) ? "indisponible" : profiler.renderMs.toFixed(3);
      frames = 0;
      frameAccum = 0;
    }
    if (running) rafId = requestAnimationFrame(frame);
  };

  const onVisibility = (): void => {
    if (document.hidden) {
      running = false;
      cancelAnimationFrame(rafId);
    } else if (!running) {
      running = true;
      last = performance.now();
      rafId = requestAnimationFrame(frame);
    }
  };
  document.addEventListener("visibilitychange", onVisibility);

  const dispose = (): void => {
    running = false;
    cancelAnimationFrame(rafId);
    document.removeEventListener("visibilitychange", onVisibility);
    window.removeEventListener("keydown", onKey);
    observer.disconnect();
    brush.dispose();
    gui.destroy();
    profiler.destroy();
    display.destroy();
    medium.destroy();
  };

  device.lost.then((info) => {
    dispose();
    if (info.reason === "destroyed") return;
    console.warn("Device WebGPU perdu :", info.message);
    if (++restarts > MAX_RESTARTS) {
      showMessage(`Le GPU a été perdu ${restarts} fois (${info.message}).\nRecharger la page.`);
      return;
    }
    start().catch((err: unknown) => showMessage(String(err)));
  });

  rafId = requestAnimationFrame(frame);
}

start().catch((err: unknown) => showMessage(err instanceof Error ? err.message : String(err)));
