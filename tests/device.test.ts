import { describe, expect, test } from "vitest";
import { describeWebGpuSupport } from "../src/gpu/support";

describe("support WebGPU", () => {
  test("disponible : aucun message", () => {
    expect(describeWebGpuSupport({ gpu: {}, userAgent: "Chrome/140" })).toBeNull();
  });

  test("Firefox sans WebGPU : nomme le navigateur et le réglage", () => {
    const msg = describeWebGpuSupport({ userAgent: "Mozilla/5.0 (X11; Linux x86_64) Firefox/146.0" });
    expect(msg).toContain("Firefox");
    expect(msg).toContain("dom.webgpu.enabled");
  });

  test("Chrome sous Linux sans WebGPU : nomme les drapeaux", () => {
    const msg = describeWebGpuSupport({ userAgent: "Mozilla/5.0 (X11; Linux x86_64) Chrome/140.0" });
    expect(msg).toContain("Chrome");
    expect(msg).toContain("chrome://flags");
    expect(msg).toContain("Vulkan");
  });
});
