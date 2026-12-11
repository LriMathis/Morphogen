import { stepGrayScott } from "../sim/medium/gray-scott";
import { InitMode, Medium } from "../sim/medium/medium";
import { MIN_ALIVE_B, SELF_TEST_SIZE, SELF_TEST_STEPS, selfTestParams, selfTestPattern } from "../sim/medium/patterns";

const SIZE = SELF_TEST_SIZE;
const STEPS = SELF_TEST_STEPS;
/** Bruit f16 mesuré en émulation : environ 1e-3. Un écart plus grand signale une divergence de formule. */
export const TOLERANCE = 5e-3;

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

/** Compare STEPS pas GPU et CPU sur SIZE² cellules. Une seule relecture GPU, hors de toute boucle de rendu. */
export async function runSelfTest(device: GPUDevice): Promise<string> {
  const params = selfTestParams();
  const medium = await Medium.create(device, SIZE);
  medium.setParams(params);
  medium.reset(InitMode.CenterSquare, 0);

  const bytesPerRow = SIZE * 8;
  const readback = device.createBuffer({ size: bytesPerRow * SIZE, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  medium.encode(encoder, STEPS);
  encoder.copyTextureToBuffer({ texture: medium.currentTexture }, { buffer: readback, bytesPerRow }, [SIZE, SIZE]);
  device.queue.submit([encoder.finish()]);

  const init = selfTestPattern(SIZE);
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
    const ga = halfToFloat(halves[i * 4 + 2]!);
    const gb = halfToFloat(halves[i * 4 + 3]!);
    maxError = Math.max(maxError, Math.abs(ga - a[i]!), Math.abs(gb - b[i]!));
    maxB = Math.max(maxB, b[i]!);
  }
  readback.unmap();
  readback.destroy();
  medium.destroy();

  const alive = maxB > MIN_ALIVE_B;
  const verdict = maxError < TOLERANCE && alive ? "RÉUSSI" : "ÉCHEC";
  return `Self-test GPU/CPU : ${verdict}\n${STEPS} pas sur ${SIZE}x${SIZE}, preset mitose\n` +
    `écart absolu max : ${maxError.toExponential(3)} (tolérance ${TOLERANCE})\nB max côté CPU : ${maxB.toFixed(4)} (${alive ? "motif vivant" : "motif mort : comparaison sans valeur"})`;
}
