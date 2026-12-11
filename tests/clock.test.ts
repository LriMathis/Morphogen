import { describe, expect, test } from "vitest";
import { FixedClock } from "../src/sim/clock";

describe("horloge à pas fixe", () => {
  test("16,7 ms au pas de 1/60 s donnent 1 pas", () => {
    const clock = new FixedClock(1000 / 60, 4);
    expect(clock.advance(16.7)).toBe(1);
  });

  test("les restes s'accumulent", () => {
    const clock = new FixedClock(1000 / 60, 4);
    expect(clock.advance(10)).toBe(0);
    expect(clock.advance(10)).toBe(1);
  });

  test("un gros retard est plafonné et le retard est abandonné", () => {
    const clock = new FixedClock(1000 / 60, 4);
    expect(clock.advance(1000)).toBe(4);
    expect(clock.advance(0)).toBe(0);
  });

  test("en pause : 0 pas ; pas-à-pas : exactement 1", () => {
    const clock = new FixedClock(1000 / 60, 4);
    clock.paused = true;
    expect(clock.advance(100)).toBe(0);
    clock.requestStep();
    expect(clock.advance(0)).toBe(1);
    expect(clock.advance(100)).toBe(0);
  });
});

describe("horloge : temps écoulé invalide", () => {
  test("un temps négatif compte pour 0", () => {
    const clock = new FixedClock(1000 / 60, 4);
    expect(clock.advance(-3)).toBe(0);
    expect(clock.advance(16.7)).toBe(1);
  });

  test("NaN ne bloque pas l'horloge", () => {
    const clock = new FixedClock(1000 / 60, 4);
    expect(clock.advance(Number.NaN)).toBe(0);
    expect(clock.advance(16.7)).toBe(1);
  });
});
