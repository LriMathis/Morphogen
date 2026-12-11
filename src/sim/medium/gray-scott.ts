/**
 * Référence CPU du modèle de Gray-Scott. Le shader medium.wgsl doit reproduire exactement ce calcul.
 * Grille torique, laplacien 3x3 : centre -1, côtés 0.2, diagonales 0.05.
 */
export interface GrayScottParams {
  f: number;
  k: number;
  da: number;
  db: number;
  dt: number;
}

export const LAPLACIAN_SIDE = 0.2;
export const LAPLACIAN_DIAGONAL = 0.05;

export function laplacian(field: Float32Array, w: number, h: number, x: number, y: number): number {
  const xl = (x + w - 1) % w;
  const xr = (x + 1) % w;
  const yu = ((y + h - 1) % h) * w;
  const yd = ((y + 1) % h) * w;
  const row = y * w;
  const sides = field[row + xl]! + field[row + xr]! + field[yu + x]! + field[yd + x]!;
  const diagonals = field[yu + xl]! + field[yu + xr]! + field[yd + xl]! + field[yd + xr]!;
  return -field[row + x]! + LAPLACIAN_SIDE * sides + LAPLACIAN_DIAGONAL * diagonals;
}

/** Un pas explicite. Écrit dans outA/outB, sans allocation. */
export function stepGrayScott(
  a: Float32Array,
  b: Float32Array,
  outA: Float32Array,
  outB: Float32Array,
  w: number,
  h: number,
  p: GrayScottParams,
): void {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const av = a[i]!;
      const bv = b[i]!;
      const reaction = av * bv * bv;
      outA[i] = av + p.dt * (p.da * laplacian(a, w, h, x, y) - reaction + p.f * (1 - av));
      outB[i] = bv + p.dt * (p.db * laplacian(b, w, h, x, y) + reaction - (p.k + p.f) * bv);
    }
  }
}
