export class FixedClock {
  paused = false;
  constructor(_stepMs: number, _maxSteps: number) {}
  advance(_elapsedMs: number): number { return -1; }
  requestStep(): void {}
}
