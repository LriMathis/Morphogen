import shader from "./display.wgsl?raw";
import type { Medium } from "../sim/medium/medium";

/** Rendu du milieu vers le canvas. Un bind group par texture d'état, créés une seule fois. */
export class Display {
  /** Facteur écran vers simulation, partagé avec l'entrée souris. */
  readonly aspect = new Float32Array(4);
  private readonly viewBuffer: GPUBuffer;
  private readonly bindGroups: [GPUBindGroup, GPUBindGroup];
  private readonly attachment: GPURenderPassColorAttachment;
  private readonly passDesc: GPURenderPassDescriptor;

  private constructor(
    private readonly device: GPUDevice,
    private readonly context: GPUCanvasContext,
    private readonly pipeline: GPURenderPipeline,
    private readonly medium: Medium,
  ) {
    this.viewBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat", addressModeV: "repeat" });
    const layout = pipeline.getBindGroupLayout(0);
    const makeGroup = (i: number) =>
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: medium.textures[i]!.createView() },
          { binding: 1, resource: sampler },
          { binding: 2, resource: { buffer: this.viewBuffer } },
        ],
      });
    this.bindGroups = [makeGroup(0), makeGroup(1)];
    this.attachment = {
      view: context.getCurrentTexture().createView(),
      loadOp: "clear",
      storeOp: "store",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    };
    this.passDesc = { colorAttachments: [this.attachment] };
  }

  static async create(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat, medium: Medium): Promise<Display> {
    const module = device.createShaderModule({ code: shader });
    const pipeline = await device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    return new Display(device, context, pipeline, medium);
  }

  /** À appeler quand la taille du canvas change. */
  resize(width: number, height: number): void {
    const ratio = width / Math.max(height, 1);
    this.aspect[0] = Math.max(ratio, 1);
    this.aspect[1] = Math.max(1 / ratio, 1);
    this.device.queue.writeBuffer(this.viewBuffer, 0, this.aspect);
  }

  encode(encoder: GPUCommandEncoder, timestampWrites?: GPURenderPassTimestampWrites): void {
    // La texture du canvas change à chaque frame : seule allocation imposée par l'API.
    this.attachment.view = this.context.getCurrentTexture().createView();
    this.passDesc.timestampWrites = timestampWrites;
    const pass = encoder.beginRenderPass(this.passDesc);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroups[this.medium.current]);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this.viewBuffer.destroy();
  }
}
