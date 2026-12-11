const QUERY_COUNT = 4; // début/fin du calcul, début/fin du rendu
const READ_EVERY = 15; // frames entre deux relectures (environ 4 par seconde)

/**
 * Temps GPU par passe avec timestamp-query. Relecture asynchrone, rare, jamais attendue dans la boucle.
 * Sans la feature, les temps restent NaN et l'interface affiche « indisponible ».
 */
export class GpuProfiler {
  computeMs = Number.NaN;
  renderMs = Number.NaN;
  readonly computeWrites?: GPUComputePassTimestampWrites;
  readonly renderWrites?: GPURenderPassTimestampWrites;
  private readonly querySet?: GPUQuerySet;
  private readonly resolveBuffer?: GPUBuffer;
  private readonly readBuffer?: GPUBuffer;
  private frame = 0;
  private copied = false;
  private busy = false;

  constructor(device: GPUDevice, enabled: boolean) {
    if (!enabled) return;
    this.querySet = device.createQuerySet({ type: "timestamp", count: QUERY_COUNT });
    this.resolveBuffer = device.createBuffer({ size: QUERY_COUNT * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readBuffer = device.createBuffer({ size: QUERY_COUNT * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.computeWrites = { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    this.renderWrites = { querySet: this.querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 };
  }

  /** Après les passes, avant finish() : copie les horodatages si le tampon de lecture est libre. */
  resolve(encoder: GPUCommandEncoder): void {
    this.frame++;
    if (!this.querySet || this.busy || this.frame % READ_EVERY !== 0) return;
    encoder.resolveQuerySet(this.querySet, 0, QUERY_COUNT, this.resolveBuffer!, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer!, 0, this.readBuffer!, 0, QUERY_COUNT * 8);
    this.copied = true;
  }

  /** Après submit() : lance la relecture asynchrone. */
  afterSubmit(): void {
    if (!this.copied) return;
    this.copied = false;
    this.busy = true;
    this.readBuffer!.mapAsync(GPUMapMode.READ).then(this.onMapped, this.onFailed);
  }

  private readonly onMapped = (): void => {
    const t = new BigInt64Array(this.readBuffer!.getMappedRange());
    this.computeMs = Number(t[1]! - t[0]!) / 1e6;
    this.renderMs = Number(t[3]! - t[2]!) / 1e6;
    this.readBuffer!.unmap();
    this.busy = false;
  };

  private readonly onFailed = (): void => {
    this.busy = false;
  };

  destroy(): void {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    this.readBuffer?.destroy();
  }
}
