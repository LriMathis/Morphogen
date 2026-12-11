import { stepGrayScott, type GrayScottParams } from "../sim/medium/gray-scott";
import { InitMode, Medium } from "../sim/medium/medium";
import { DIFFUSION, PRESETS } from "../sim/medium/presets";

const SIZE = 128;
const STEPS = 200;
/** Tolérance sur l'écart absolu : l'état GPU est en demi-précision (rgba16float). */
export const TOLERANCE = 0.05;

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

/** Même motif initial que init_main (init_mode 0) dans medium.wgsl. */
function centerSquare(): { a: Float32Array; b: Float32Array } {
  const a = new Float32Array(SIZE * SIZE).fill(1);
  const b = new Float32Array(SIZE * SIZE);
  const half = SIZE / 2;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (Math.abs(x - half) < 8 && Math.abs(y - half) < 8) {
        a[y * SIZE + x] = 0.5;
        b[y * SIZE + x] = 0.25;
      }
    }
  }
  return { a, b };
}

/** Compare STEPS pas GPU et CPU sur SIZE² cellules. Une seule relecture GPU, hors de toute boucle de rendu. */
export async function runSelfTest(device: GPUDevice): Promise<string> {
  const params: GrayScottParams = { ...PRESETS.mitosis, ...DIFFUSION, dt: 1 };
  const medium = await Medium.create(device, SIZE);
  medium.setParams(params);
  medium.reset(InitMode.CenterSquare, 0);

  const bytesPerRow = SIZE * 8;
  const readback = device.createBuffer({ size: bytesPerRow * SIZE, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  medium.encode(encoder, STEPS);
  encoder.copyTextureToBuffer({ texture: medium.currentTexture }, { buffer: readback, bytesPerRow }, [SIZE, SIZE]);
  device.queue.submit([encoder.finish()]);

  const init = centerSquare();
  let a: Float32Array = init.a;
  let b: Float32Array = init.b;
  let na: Float32Array = new Float32Array(SIZE * SIZE);
  let nb: Float32Array = new Float32Array(SIZE * SIZE);
  for (let i = 0; i < STEPS; i++) {
    stepGrayScott(a, b, na, nb, SIZE, SIZE, params);
    const ta = a;
    const tb = b;
    a = na;
    b = nb;
    na = ta;
    nb = tb;
  }

  await readback.mapAsync(GPUMapMode.READ);
  const halves = new Uint16Array(readback.getMappedRange());
  let maxError = 0;
  let maxB = 0;
  for (let i = 0; i < SIZE * SIZE; i++) {
    const ga = halfToFloat(halves[i * 4]!);
    const gb = halfToFloat(halves[i * 4 + 1]!);
    maxError = Math.max(maxError, Math.abs(ga - a[i]!), Math.abs(gb - b[i]!));
    maxB = Math.max(maxB, b[i]!);
  }
  readback.unmap();
  readback.destroy();
  medium.destroy();

  const verdict = maxError < TOLERANCE ? "RÉUSSI" : "ÉCHEC";
  return `Self-test GPU/CPU : ${verdict}\n${STEPS} pas sur ${SIZE}x${SIZE}, preset mitose\n` +
    `écart absolu max : ${maxError.toExponential(3)} (tolérance ${TOLERANCE})\nB max côté CPU : ${maxB.toFixed(4)}`;
}
