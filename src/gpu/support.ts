export interface NavigatorLike { gpu?: unknown; userAgent: string }
export function describeWebGpuSupport(_nav: NavigatorLike): string | null { return ""; }
