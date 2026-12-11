/**
 * Pinceau à la souris, en coordonnées de simulation. État mis à jour par les événements,
 * lu une fois par frame par la boucle (aucune allocation).
 */
export class BrushInput {
  x = 0;
  y = 0;
  active = false;
  changed = false;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly aspect: Float32Array,
    private readonly simSize: number,
  ) {
    canvas.addEventListener("pointerdown", this.onDown);
    canvas.addEventListener("pointermove", this.onMove);
    window.addEventListener("pointerup", this.onUp);
  }

  private readonly onDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    this.active = true;
    this.onMove(e);
    this.changed = true;
  };

  private readonly onMove = (e: PointerEvent): void => {
    const rect = this.canvas.getBoundingClientRect();
    const u = (e.clientX - rect.left) / rect.width;
    const v = (e.clientY - rect.top) / rect.height;
    this.x = ((u - 0.5) * this.aspect[0]! + 0.5) * this.simSize;
    this.y = ((v - 0.5) * this.aspect[1]! + 0.5) * this.simSize;
    if (this.active) this.changed = true;
  };

  private readonly onUp = (): void => {
    if (!this.active) return;
    this.active = false;
    this.changed = true;
  };

  dispose(): void {
    this.canvas.removeEventListener("pointerdown", this.onDown);
    this.canvas.removeEventListener("pointermove", this.onMove);
    window.removeEventListener("pointerup", this.onUp);
  }
}
