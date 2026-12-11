import type { GrayScottParams } from "./gray-scott";
import { DIFFUSION, PRESETS } from "./presets";

/** Paramètres du self-test GPU/CPU (page ?selftest). */
export const SELF_TEST_SIZE = 128; // multiple de 32 : bytesPerRow = SIZE * 8 doit être multiple de 256
export const SELF_TEST_STEPS = 200;
/** Si B max retombe sous ce seuil, le motif est mort et la comparaison ne prouve rien. */
export const MIN_ALIVE_B = 0.1;
/** Demi-côté du carré initial (exclu) : 11x11 cellules. Doit rester égal à SEED_HALF dans medium.wgsl. */
export const SEED_HALF = 6;

export function selfTestParams(): GrayScottParams {
  return { ...PRESETS.mitosis, ...DIFFUSION, dt: 1 };
}

/** Carré central A=0.5, B=0.25 sur fond A=1, B=0 : même motif que init_main (init_mode 0). */
export function selfTestPattern(size: number): { a: Float32Array; b: Float32Array } {
  const a = new Float32Array(size * size).fill(1);
  const b = new Float32Array(size * size);
  const half = size / 2;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (Math.abs(x - half) < SEED_HALF && Math.abs(y - half) < SEED_HALF) {
        a[y * size + x] = 0.5;
        b[y * size + x] = 0.25;
      }
    }
  }
  return { a, b };
}
