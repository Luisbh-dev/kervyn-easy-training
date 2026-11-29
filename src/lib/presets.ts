// Valores de partida por tarea y método, y la estimación de memoria de GPU.

import type { Draft, Method, Task, TrainConfig } from "./types";

export const TASKS: Task[] = ["sft", "cpt", "embeddings", "reranker", "classification"];
export const CAUSAL: Task[] = ["sft", "cpt"];

export function defaultTrain(task: Task, method: Method, params: number | null): TrainConfig {
  const big = (params ?? 1e9) > 3e9;
  const base: TrainConfig = {
    epochs: 2, lr: 2e-4, batch_size: 4, grad_accum: 4, max_length: 2048, warmup_ratio: 0.03, scheduler: "cosine", weight_decay: 0,
    gradient_checkpointing: true, precision: "auto", seed: 42, logging_steps: 5, assistant_only_loss: true, max_steps: -1, eval_steps: null, save_steps: null,
  };
  switch (task) {
    case "sft":
      return { ...base, lr: method === "full" ? 1e-5 : 2e-4, batch_size: big ? 2 : 4, grad_accum: big ? 8 : 4 };
    case "cpt":
      return { ...base, epochs: 1, lr: method === "full" ? 2e-5 : 1e-4, batch_size: big ? 2 : 4, grad_accum: big ? 8 : 4 };
    case "embeddings":
      return { ...base, epochs: 1, lr: 2e-5, batch_size: 32, grad_accum: 1, max_length: 256, gradient_checkpointing: false, weight_decay: 0.01 };
    case "reranker":
      return { ...base, epochs: 1, lr: 2e-5, batch_size: 16, grad_accum: 1, max_length: 512, gradient_checkpointing: false, weight_decay: 0.01 };
    case "classification":
      return { ...base, epochs: 3, lr: 3e-5, batch_size: 16, grad_accum: 1, max_length: 256, gradient_checkpointing: false, weight_decay: 0.01 };
  }
}

export type Preset = "fast" | "balanced" | "quality";

export function applyPreset(train: TrainConfig, task: Task, preset: Preset): TrainConfig {
  const epochs = { fast: 1, balanced: task === "classification" ? 3 : CAUSAL.includes(task) ? 2 : 1, quality: task === "classification" ? 5 : 3 }[preset];
  return { ...train, epochs, max_length: preset === "fast" && CAUSAL.includes(task) ? Math.min(train.max_length, 1024) : train.max_length };
}

export function newDraft(): Draft {
  return {
    name: "",
    task: "sft",
    model: { id: "", revision: null, trust_remote_code: false },
    method: "lora",
    lora: { r: 16, alpha: 32, dropout: 0.05, target_modules: "all-linear" },
    train: defaultTrain("sft", "lora", null),
    data: { source: "local", train: "", eval: "", config: "", split: "train", eval_fraction: 0.05, format: "auto", columns: {}, max_rows: null },
    output: { merge: false, push_to_hub: null },
    target: { kind: "local" },
  };
}

/** Métodos que tienen sentido para una tarea (los modelos pequeños de embeddings y clasificación se entrenan enteros). */
export function methodsFor(task: Task): Method[] {
  return CAUSAL.includes(task) ? ["lora", "qlora", "full"] : ["full"];
}

export interface VramEstimate {
  total: number;
  weights: number;
  optimizer: number;
  activations: number;
  overhead: number;
}

/**
 * Memoria de GPU aproximada (GB). Arquitectura tipo Llama deducida del tamaño (capas ≈ ancho/128, P ≈ 12·capas·ancho²):
 * pesos (bf16, o 4 bits en QLoRA), gradientes y estados del optimizador de lo que se entrena, activaciones (con o sin
 * checkpointing) y los logits del vocabulario. Orientativa: el uso real varía ±25 %.
 */
export function estimateVram(params: number | null, task: Task, method: Method, train: TrainConfig, loraR = 16): VramEstimate | null {
  if (!params) return null;
  const P = params;
  const hidden = Math.cbrt((P * 128) / 12);
  const layers = Math.max(2, hidden / 128);
  const causal = CAUSAL.includes(task);
  const weights = method === "qlora" ? P * 0.56 + 0.3e9 : P * 2;
  const trainable = method === "full" ? P : Math.max(1e6, P * 0.012 * (loraR / 16));
  const optimizer = trainable * (method === "full" ? 12 : 16);
  const tokens = train.batch_size * train.max_length;
  const perToken = train.gradient_checkpointing ? hidden * (2 * layers + 34) : hidden * layers * 34;
  const vocab = causal ? 128_000 : 0;
  const activations = tokens * perToken + tokens * vocab * 6;
  const overhead = 0.9e9;
  const gb = (bytes: number) => bytes / 1024 ** 3;
  return {
    total: gb(weights + optimizer + activations + overhead), weights: gb(weights), optimizer: gb(optimizer), activations: gb(activations), overhead: gb(overhead),
  };
}

export function fit(need: number | null, have: number | null): "ok" | "tight" | "no" | "unknown" {
  if (need == null || have == null || have <= 0) return "unknown";
  if (need <= have * 0.85) return "ok";
  if (need <= have) return "tight";
  return "no";
}

/** Método recomendado según la memoria disponible. */
export function recommendMethod(params: number | null, task: Task, train: TrainConfig, memory: number | null): Method {
  if (!CAUSAL.includes(task)) return "full";
  if (!params || !memory) return "lora";
  for (const method of ["lora", "qlora"] as Method[]) {
    const estimate = estimateVram(params, task, method, train);
    if (estimate && estimate.total <= memory * 0.85) return method;
  }
  return "qlora";
}

/** Pasos y tiempo aproximados (para la estimación de coste en la nube). */
export function estimateSteps(rows: number | null, train: TrainConfig): number | null {
  if (!rows) return null;
  const perStep = Math.max(1, train.batch_size * train.grad_accum);
  const steps = Math.ceil(rows / perStep) * Math.ceil(train.epochs);
  return train.max_steps > 0 ? Math.min(steps, train.max_steps) : steps;
}
