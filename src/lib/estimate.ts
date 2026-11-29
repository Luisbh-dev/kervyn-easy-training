// Estimación de duración y coste del borrador en curso (para «Revisar» y el tope de gasto).

import { useStore } from "./store";
import { estimateTime, targetGpu, type TimeEstimate } from "./presets";

export function useEstimate(): TimeEstimate | null {
  const { draft, model, stats, system, envs } = useStore();
  const gpu = targetGpu(draft.target, system, envs);
  const cpu = draft.target.kind === "local" && !!system && system.gpus.length === 0;
  return estimateTime(draft, model?.params ?? null, stats, gpu, cpu);
}
