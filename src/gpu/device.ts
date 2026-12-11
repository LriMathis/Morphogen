export interface Gpu {
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  timestamps: boolean;
}

/** Initialise adapter, device et contexte du canvas. Lève une erreur au message lisible si un maillon manque. */
export async function initGpu(canvas: HTMLCanvasElement): Promise<Gpu> {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("Aucun adaptateur WebGPU trouvé.\nVérifier les pilotes graphiques (chrome://gpu ou about:support).");
  }
  const timestamps = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: timestamps ? ["timestamp-query"] : [] });
  // Jamais d'échec silencieux : les erreurs de validation restent journalisées en production.
  device.addEventListener("uncapturederror", (event) => {
    console.error("Erreur WebGPU :", (event as GPUUncapturedErrorEvent).error.message);
  });
  const context = canvas.getContext("webgpu");
  if (!context) throw new Error("Impossible d'obtenir un contexte WebGPU sur le canvas.");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });
  return { device, context, format, timestamps };
}
