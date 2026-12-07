// Estimación de duración y coste del borrador en curso (para «Entrenamiento», «Dónde» y «Revisar»).

import { dataParts, partKey } from "./parts";
import { useStore } from "./store";
import { estimateTime, targetGpu, type TimeEstimate } from "./presets";
import type { DataStats } from "./types";

/** Caracteres de texto de un valor de la vista previa (sin direcciones ni datos de imagen). */
function textChars(value: unknown): number {
  if (typeof value === "string") return /^(https?:|data:)/.test(value) ? 0 : value.length;
  if (Array.isArray(value)) return value.reduce((n: number, v) => n + textChars(v), 0);
  if (value && typeof value === "object") return Object.values(value as Record<string, unknown>).reduce((n: number, v) => n + textChars(v), 0);
  return 0;
}

/** Revisión aproximada a partir de unas filas de vista previa (≈ 3,6 caracteres por token, como stats.rs): para los conjuntos del
 *  Hub, que el núcleo no revisa. Solo la usa la estimación de tiempo (no la longitud recomendada); null si no hay texto. */
export function sampleStats(rows: Record<string, unknown>[]): DataStats | null {
  const tokens = rows.map((row) => textChars(row) / 3.6).filter((n) => n > 0);
  if (!tokens.length) return null;
  const mean = tokens.reduce((a, b) => a + b, 0) / tokens.length;
  const max = Math.max(...tokens);
  return { rows: tokens.length, complete: false, empty: 0, invalid: 0, duplicates: 0, tokens_mean: mean, tokens_p50: mean, tokens_p95: max, tokens_max: max,
    tokens_total: mean * tokens.length, over: [], no_reply: 0, conversations: 0, turns_mean: 0, labels: [], label_kinds: 0, note: null };
}

export function useEstimate(): TimeEstimate | null {
  const { draft, model, stats, system, envs, rows, partSamples } = useStore();
  const gpu = targetGpu(draft.target, system, envs);
  const cpu = draft.target.kind === "local" && !!system && system.gpus.length === 0;
  const parts = dataParts(draft.data);
  // los conjuntos del Hub no se revisan: sus filas cuentan con lo que mide la revisión de los ficheros y repositorios
  const hub = parts.some((p) => p.source === "hub");
  // con una parte del Hub de tamaño desconocido no se estima: sería contar solo lo local
  if (hub && rows == null) return null;
  // solo conjuntos del Hub: lo de cada fila sale de las filas de su vista previa
  const base = stats ?? (parts.length > 0 && parts.every((p) => p.source === "hub")
    ? sampleStats(parts.flatMap((p) => partSamples[partKey(p)]?.rows ?? []))
    : null);
  return estimateTime(draft, model?.params ?? null, base, gpu, cpu, hub ? rows : null);
}
