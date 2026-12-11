/**
 * Horloge à pas fixe : convertit le temps écoulé en nombre de pas de simulation.
 * Au-delà de maxSteps, le retard est abandonné (pas de spirale de rattrapage).
 */
export class FixedClock {
  paused = false;
  private accumulator = 0;
  private stepRequested = false;

  constructor(
    private readonly stepMs: number,
    private readonly maxSteps: number,
  ) {
    if (!(stepMs > 0)) throw new Error("FixedClock : stepMs doit être strictement positif");
  }

  advance(elapsedMs: number): number {
    // Temps négatif (premier frame) ou NaN : compté comme nul pour ne jamais corrompre l'accumulateur.
    if (!(elapsedMs > 0)) elapsedMs = 0;
    if (this.paused) {
      this.accumulator = 0;
      if (this.stepRequested) {
        this.stepRequested = false;
        return 1;
      }
      return 0;
    }
    this.accumulator += elapsedMs;
    let steps = Math.floor(this.accumulator / this.stepMs);
    if (steps > this.maxSteps) {
      steps = this.maxSteps;
      this.accumulator = 0;
    } else {
      this.accumulator -= steps * this.stepMs;
    }
    return steps;
  }

  requestStep(): void {
    this.stepRequested = true;
  }
}
