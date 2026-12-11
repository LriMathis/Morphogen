import { expect, test } from "vitest";
import { stepGrayScott } from "../src/sim/medium/gray-scott";
import { SELF_TEST_SIZE, SELF_TEST_STEPS, MIN_ALIVE_B, selfTestParams, selfTestPattern } from "../src/sim/medium/patterns";

function run(params = selfTestParams()) {
  const init = selfTestPattern(SELF_TEST_SIZE);
  let a: Float32Array = init.a;
  let b: Float32Array = init.b;
  let na: Float32Array = new Float32Array(a.length);
  let nb: Float32Array = new Float32Array(b.length);
  for (let i = 0; i < SELF_TEST_STEPS; i++) {
    stepGrayScott(a, b, na, nb, SELF_TEST_SIZE, SELF_TEST_SIZE, params);
    const ta = a, tb = b;
    a = na; b = nb; na = ta; nb = tb;
  }
  return b;
}

test("le motif du self-test est encore vivant à la fin (sinon le test ne prouve rien)", () => {
  expect(Math.max(...run())).toBeGreaterThan(MIN_ALIVE_B);
});
