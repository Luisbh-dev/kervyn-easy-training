// Formatos de números, tamaños, duraciones y dinero (en el idioma de la interfaz).

import { useStore } from "./store";

const locale = () => (useStore.getState().lang === "en" ? "en-US" : "es-ES");

export function params(n: number | null | undefined): string {
  if (!n) return "—";
  if (n >= 1e9) return `${(n / 1e9).toLocaleString(locale(), { maximumFractionDigits: n >= 1e10 ? 0 : 1 })} B`;
  if (n >= 1e6) return `${Math.round(n / 1e6).toLocaleString(locale())} M`;
  return `${Math.round(n / 1e3)} K`;
}

export function compact(n: number | null | undefined): string {
  if (n == null) return "—";
  return new Intl.NumberFormat(locale(), { notation: "compact", maximumFractionDigits: 1 }).format(n);
}

export function num(n: number | null | undefined, digits = 2): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toLocaleString(locale(), { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function sci(n: number | null | undefined): string {
  if (n == null) return "—";
  if (n === 0) return "0";
  return Math.abs(n) < 1e-3 ? n.toExponential(1).replace("e-", "e−") : num(n, 4);
}

export function gb(n: number | null | undefined, digits = 1): string {
  return n == null ? "—" : `${num(n, digits)} GB`;
}

export function money(n: number | null | undefined): string {
  if (n == null) return "—";
  return new Intl.NumberFormat(locale(), { style: "currency", currency: "USD", maximumFractionDigits: n < 1 ? 3 : 2 }).format(n);
}

export function duration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h) return `${h} h ${m} min`;
  if (m) return `${m} min ${s % 60} s`;
  return `${s} s`;
}

export function when(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  return date.toLocaleString(locale(), { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function elapsedSince(iso: string | null | undefined, until?: string | null): number | null {
  if (!iso) return null;
  const end = until ? new Date(until).getTime() : Date.now();
  return (end - new Date(iso).getTime()) / 1000;
}

/** Nombre del proveedor de la nube para mostrar. */
export function provider(p: string | null | undefined): string {
  return p === "runpod" ? "RunPod" : p === "vast" ? "Vast.ai" : p ?? "";
}

export function basename(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path;
}
