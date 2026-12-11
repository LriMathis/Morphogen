import shader from "./medium.wgsl?raw";
import type { GrayScottParams } from "./gray-scott";

const WORKGROUP = 8;
const PARAM_FLOATS = 12;

export const InitMode = { CenterSquare: 0, RandomSeeds: 1 } as const;
export type InitMode = (typeof InitMode)[keyof typeof InitMode];

/**
 * Milieu de Gray-Scott sur GPU : deux textures rgba16float en ping-pong.
 * bindGroups[i] lit textures[i] et écrit textures[1 - i] ; tout est créé une seule fois.
 */
export class Medium {
  readonly textures: [GPUTexture, GPUTexture];
  current = 0;
  private readonly params = new Float32Array(PARAM_FLOATS);
  private readonly paramBuffer: GPUBuffer;
  private readonly bindGroups: [GPUBindGroup, GPUBindGroup];
  private readonly passDesc: GPUComputePassDescriptor = {};
  private readonly groups: number;
  private dirty = true;
  private pendingInit = true;

  private constructor(
    private readonly device: GPUDevice,
    readonly size: number,
    private readonly stepPipeline: GPUComputePipeline,
    private readonly initPipeline: GPUComputePipeline,
  ) {
    const makeTexture = () =>
      device.createTexture({
        size: [size, size],
        format: "rgba16float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    this.textures = [makeTexture(), makeTexture()];
    this.paramBuffer = device.createBuffer({
      size: PARAM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const layout = stepPipeline.getBindGroupLayout(0);
    const makeGroup = (read: number) =>
      device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: this.paramBuffer } },
          { binding: 1, resource: this.textures[read]!.createView() },
          { binding: 2, resource: this.textures[1 - read]!.createView() },
        ],
      });
    this.bindGroups = [makeGroup(0), makeGroup(1)];
    this.groups = Math.ceil(size / WORKGROUP);
    this.params[10] = InitMode.RandomSeeds;
  }

  static async create(device: GPUDevice, size: number): Promise<Medium> {
    const module = device.createShaderModule({ code: shader });
    // Les deux points d'entrée partagent la même interface : un layout explicite commun.
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { format: "rgba16float", access: "write-only" } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const [stepPipeline, initPipeline] = await Promise.all([
      device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint: "step_main" } }),
      device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint: "init_main" } }),
    ]);
    return new Medium(device, size, stepPipeline, initPipeline);
  }

  get currentTexture(): GPUTexture {
    return this.textures[this.current]!;
  }

  setParams(p: GrayScottParams): void {
    this.params[0] = p.f;
    this.params[1] = p.k;
    this.params[2] = p.da;
    this.params[3] = p.db;
    this.params[4] = p.dt;
    this.dirty = true;
  }

  setBrush(x: number, y: number, radius: number, active: boolean): void {
    this.params[5] = radius;
    this.params[6] = x;
    this.params[7] = y;
    this.params[8] = active ? 1 : 0;
    this.dirty = true;
  }

  reset(mode: InitMode, seed: number): void {
    this.params[9] = seed;
    this.params[10] = mode;
    this.dirty = true;
    this.pendingInit = true;
  }

  /** Enregistre la réinitialisation éventuelle puis `steps` pas, dans une seule passe de calcul. */
  encode(encoder: GPUCommandEncoder, steps: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    if (this.dirty) {
      this.device.queue.writeBuffer(this.paramBuffer, 0, this.params);
      this.dirty = false;
    }
    this.passDesc.timestampWrites = timestampWrites;
    const pass = encoder.beginComputePass(this.passDesc);
    if (this.pendingInit) {
      pass.setPipeline(this.initPipeline);
      pass.setBindGroup(0, this.bindGroups[1]); // écrit textures[0]
      pass.dispatchWorkgroups(this.groups, this.groups);
      this.current = 0;
      this.pendingInit = false;
    }
    if (steps > 0) {
      pass.setPipeline(this.stepPipeline);
      for (let i = 0; i < steps; i++) {
        pass.setBindGroup(0, this.bindGroups[this.current]);
        pass.dispatchWorkgroups(this.groups, this.groups);
        this.current = 1 - this.current;
      }
    }
    pass.end();
  }

  destroy(): void {
    this.textures[0].destroy();
    this.textures[1].destroy();
    this.paramBuffer.destroy();
  }
}
