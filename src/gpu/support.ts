export interface NavigatorLike {
  gpu?: unknown;
  userAgent: string;
}

/** Renvoie null si WebGPU est exposé, sinon un message qui dit quoi faire dans ce navigateur. */
export function describeWebGpuSupport(nav: NavigatorLike): string | null {
  if (nav.gpu) return null;
  const ua = nav.userAgent;
  if (ua.includes("Firefox")) {
    return "WebGPU n'est pas disponible dans Firefox.\nOuvrir about:config et activer dom.webgpu.enabled, puis recharger la page.";
  }
  if (ua.includes("Chrome") || ua.includes("Chromium")) {
    const linux = ua.includes("Linux")
      ? "\nSous Linux, activer aussi Vulkan (#enable-vulkan) et #enable-unsafe-webgpu dans chrome://flags."
      : "\nVérifier chrome://flags (#enable-unsafe-webgpu) et chrome://gpu.";
    return `WebGPU n'est pas disponible dans Chrome.${linux}`;
  }
  return "WebGPU n'est pas disponible dans ce navigateur.\nUtiliser une version récente de Chrome ou de Firefox.";
}
