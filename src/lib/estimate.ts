// Estimación de duración y coste del borrador en curso (para «Revisar» y el tope de gasto).

import { dataParts } from "./parts";
import { useStore } from "./store";
import { estimateTime, targetGpu, type TimeEstimate } from "./presets";

export function useEstimate(): TimeEstimate | null {
  const { draft, model, stats, system, envs, rows } = useStore();
  const gpu = targetGpu(draft.target, system, envs);
  const cpu = draft.target.kind === "local" && !!system && system.gpus.length === 0;
  // los conjuntos del Hub no se revisan: sus filas cuentan con lo que mide la revisión de los ficheros y repositorios
  const hub = dataParts(draft.data).some((p) => p.source === "hub");
  // con una parte del Hub de tamaño desconocido no se estima: sería contar solo lo local
  if (hub && rows == null) return null;
  return estimateTime(draft, model?.params ?? null, stats, gpu, cpu, hub ? rows : null);
}
