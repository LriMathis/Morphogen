/** Paramètres de référence de Gray-Scott (valeurs du CLAUDE.md, à ne pas modifier sans décision). */
export const PRESETS = {
  mitosis: { f: 0.0367, k: 0.0649 },
  coral: { f: 0.0545, k: 0.062 },
  solitons: { f: 0.03, k: 0.062 },
} as const satisfies Record<string, { f: number; k: number }>;

export type PresetName = keyof typeof PRESETS;

export const DIFFUSION = { da: 1.0, db: 0.5 } as const;
