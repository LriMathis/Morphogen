import GUI from "lil-gui";
import { PRESETS, type PresetName } from "../sim/medium/presets";

export interface Settings {
  preset: PresetName;
  f: number;
  k: number;
  substeps: number;
  brushRadius: number;
  paused: boolean;
}

export interface Stats {
  frameMs: string;
  gpuMedium: string;
  gpuDisplay: string;
}

export interface GuiHandlers {
  onParams(): void;
  onReset(): void;
  onStep(): void;
}

/** Panneau de paramètres. Les rappels ne recompilent rien : ils mettent à jour des uniforms. */
export function createGui(settings: Settings, stats: Stats, handlers: GuiHandlers): GUI {
  const gui = new GUI({ title: "Morphogen — milieu" });
  const fCtrl = gui.add(settings, "f", 0.01, 0.1, 0.0001).onChange(handlers.onParams);
  const kCtrl = gui.add(settings, "k", 0.03, 0.08, 0.0001).onChange(handlers.onParams);
  gui
    .add(settings, "preset", Object.keys(PRESETS))
    .name("preset")
    .onChange((name: PresetName) => {
      settings.f = PRESETS[name].f;
      settings.k = PRESETS[name].k;
      fCtrl.updateDisplay();
      kCtrl.updateDisplay();
      handlers.onParams();
      handlers.onReset();
    });
  gui.add(settings, "substeps", 1, 32, 1).name("sous-pas / frame");
  gui.add(settings, "brushRadius", 2, 64, 1).name("rayon du pinceau").onChange(handlers.onParams);
  gui.add(settings, "paused").name("pause (espace)");
  gui.add({ step: handlers.onStep }, "step").name("pas-à-pas (1 frame de sous-pas)");
  gui.add({ reset: handlers.onReset }, "reset").name("réinitialiser");
  const perf = gui.addFolder("Mesures");
  perf.add(stats, "frameMs").name("ms / frame").listen().disable();
  perf.add(stats, "gpuMedium").name("GPU milieu (ms)").listen().disable();
  perf.add(stats, "gpuDisplay").name("GPU affichage (ms)").listen().disable();
  return gui;
}
