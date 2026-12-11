import { describe, expect, test } from "vitest";
import { laplacian, stepGrayScott, type GrayScottParams } from "../src/sim/medium/gray-scott";
import { DIFFUSION, PRESETS } from "../src/sim/medium/presets";

const mitosis: GrayScottParams = { ...PRESETS.mitosis, ...DIFFUSION, dt: 1 };

function grid(w: number, h: number, value: number): Float32Array {
  return new Float32Array(w * h).fill(value);
}

function step(a: Float32Array, b: Float32Array, w: number, h: number, p: GrayScottParams) {
  const outA = new Float32Array(w * h);
  const outB = new Float32Array(w * h);
  stepGrayScott(a, b, outA, outB, w, h, p);
  return { outA, outB };
}

describe("laplacien", () => {
  test("vaut 0 sur un champ uniforme", () => {
    const field = grid(4, 4, 0.7);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
      expect(laplacian(field, 4, 4, x, y)).toBeCloseTo(0, 6);
    }
  });
});

describe("pas de Gray-Scott", () => {
  test("A=1, B=0 partout est un point fixe", () => {
    const { outA, outB } = step(grid(8, 8, 1), grid(8, 8, 0), 8, 8, mitosis);
    expect(Array.from(outA).every((v) => Math.abs(v - 1) < 1e-7)).toBe(true);
    expect(Array.from(outB).every((v) => Math.abs(v) < 1e-7)).toBe(true);
  });

  test("grille 3x3 avec B central : valeurs calculées à la main", () => {
    const b = grid(3, 3, 0);
    b[4] = 1; // centre (1,1)
    const { outA, outB } = step(grid(3, 3, 1), b, 3, 3, mitosis);
    // centre : A' = 1 + (0 - 1*1*1 + f*0) = 0 ; B' = 1 + (0.5*(-1) + 1 - (k+f)) = 1.5 - (k+f)
    expect(outA[4]).toBeCloseTo(0, 6);
    expect(outB[4]).toBeCloseTo(1.5 - (mitosis.k + mitosis.f), 6);
    // côté (1,0) : laplacien de B = 0.2 -> B' = 0.5*0.2 = 0.1
    expect(outB[1]).toBeCloseTo(0.1, 6);
    // diagonale (0,0) : laplacien de B = 0.05 -> B' = 0.025
    expect(outB[0]).toBeCloseTo(0.025, 6);
  });

  test("bords toriques : le bord gauche influence le bord droit", () => {
    const w = 5, h = 5;
    const b = grid(w, h, 0);
    b[2 * w + 0] = 1; // (0,2)
    const { outB } = step(grid(w, h, 1), b, w, h, mitosis);
    expect(outB[2 * w + 4]).toBeCloseTo(0.1, 6); // (4,2) voisin par repli
    expect(outB[0 * w + 4]).toBeCloseTo(0, 6); // (4,0) hors voisinage
  });
});

describe("presets", () => {
  test("valeurs exactes du CLAUDE.md", () => {
    expect(PRESETS.mitosis).toEqual({ f: 0.0367, k: 0.0649 });
    expect(PRESETS.coral).toEqual({ f: 0.0545, k: 0.062 });
    expect(PRESETS.solitons).toEqual({ f: 0.03, k: 0.062 });
    expect(DIFFUSION).toEqual({ da: 1.0, db: 0.5 });
  });
});
