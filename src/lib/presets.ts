// Valores de partida por tarea y método, y la estimación de memoria de GPU.

import type { Draft, LoraConfig, Method, Target, Task, TrainConfig } from "./types";

export const TASKS: Task[] = ["sft", "cpt", "embeddings", "reranker", "classification"];
export const CAUSAL: Task[] = ["sft", "cpt"];

export function defaultTrain(task: Task, method: Method, params: number | null): TrainConfig {
  const big = (params ?? 1e9) > 3e9;
  const base: TrainConfig = {
    epochs: 2, lr: 2e-4, batch_size: 4, grad_accum: 4, max_length: 2048, warmup_ratio: 0.03, scheduler: "cosine", weight_decay: 0,
    gradient_checkpointing: true, precision: "auto", seed: 42, logging_steps: 5, assistant_only_loss: true, max_steps: -1, eval_steps: null, save_steps: null,
    ...ADVANCED_TRAIN,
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

/** Ajustes que solo se ven en el modo avanzado, con los valores que da el motor si no se tocan. */
export const ADVANCED_TRAIN = {
  optimizer: "auto", adam_beta1: 0.9, adam_beta2: 0.999, adam_epsilon: 1e-8, max_grad_norm: 1, min_lr_ratio: 0.1, lr_cycles: 2,
  save_total_limit: 2, early_stopping: 0, best_at_end: false, neftune: 0, label_smoothing: 0, group_by_length: false, workers: 0,
  attention: "auto", embed_loss: "auto", mini_batch_size: 32, matryoshka_dims: "",
} as const satisfies Partial<TrainConfig>;

export const DEFAULT_LORA: LoraConfig = {
  r: 16, alpha: 32, dropout: 0.05, target_modules: "all-linear", rslora: false, dora: false, bias: "none", modules_to_save: "", quant_type: "nf4", double_quant: true,
};

export const OPTIMIZERS = ["auto", "adamw_torch", "adamw_torch_fused", "adamw_8bit", "paged_adamw_8bit", "adafactor", "lion_8bit", "sgd"];
export const SCHEDULERS = ["cosine", "linear", "constant_with_warmup", "constant", "cosine_with_min_lr", "cosine_with_restarts", "polynomial", "inverse_sqrt"];
export const EMBED_LOSSES = ["auto", "mnrl", "cached_mnrl", "symmetric_mnrl", "cosent", "angle"];

/** Qué ajustes del modo avanzado se han cambiado (para avisar en el modo sencillo, donde no se ven). */
export function advancedChanges(draft: Draft, params: number | null): string[] {
  const out: string[] = [];
  const train = draft.train;
  const basic = defaultTrain(draft.task, draft.method, params);
  const advanced = ADVANCED_TRAIN as Record<string, unknown>;
  for (const [key, value] of Object.entries(advanced)) {
    if ((train as unknown as Record<string, unknown>)[key] !== value) out.push(key);
  }
  for (const key of ["lr", "batch_size", "grad_accum", "warmup_ratio", "scheduler", "weight_decay", "gradient_checkpointing", "precision", "seed",
    "max_steps", "eval_steps", "save_steps", "logging_steps"] as const) {
    if (train[key] !== basic[key]) out.push(key);
  }
  if (CAUSAL.includes(draft.task) && draft.method !== "full") {
    for (const [key, value] of Object.entries(DEFAULT_LORA)) {
      if (key === "alpha" ? draft.lora.alpha !== draft.lora.r * 2 : key !== "r" && (draft.lora as unknown as Record<string, unknown>)[key] !== value) out.push(`lora.${key}`);
    }
  }
  if (draft.data.system_prompt.trim()) out.push("system_prompt");
  if (draft.data.eval) out.push("eval");
  if (draft.data.max_rows) out.push("max_rows");
  if (draft.model.revision) out.push("revision");
  if (draft.model.trust_remote_code) out.push("trust_remote_code");
  return out;
}

/** Deja los ajustes del modo avanzado como vienen (lo esencial se queda). */
export function resetAdvanced(draft: Draft, params: number | null): Draft {
  const basic = defaultTrain(draft.task, draft.method, params);
  return {
    ...draft,
    train: { ...basic, epochs: draft.train.epochs, max_length: draft.train.max_length, assistant_only_loss: draft.train.assistant_only_loss },
    lora: { ...DEFAULT_LORA, r: draft.lora.r, alpha: draft.lora.r * 2 },
    data: { ...draft.data, system_prompt: "", eval: "", eval_split: "validation", max_rows: null },
    model: { ...draft.model, revision: null, trust_remote_code: false },
  };
}

export type Preset = "fast" | "balanced" | "quality";

export function applyPreset(train: TrainConfig, task: Task, preset: Preset): TrainConfig {
  const epochs = { fast: 1, balanced: task === "classification" ? 3 : CAUSAL.includes(task) ? 2 : 1, quality: task === "classification" ? 5 : 3 }[preset];
  return { ...train, epochs, max_length: preset === "fast" && CAUSAL.includes(task) ? Math.min(train.max_length, 1024) : train.max_length };
}

export function newDraft(target: Target = { kind: "local" }): Draft {
  return {
    name: "",
    task: "sft",
    model: { id: "", revision: null, trust_remote_code: false },
    method: "lora",
    lora: { ...DEFAULT_LORA },
    train: defaultTrain("sft", "lora", null),
    data: { source: "local", train: "", eval: "", config: "", split: "train", eval_fraction: 0.05, format: "auto", columns: {}, max_rows: null,
      eval_split: "validation", system_prompt: "" },
    output: { merge: false, push_to_hub: null },
    target,
  };
}

/** Rellena con los valores por defecto lo que le falte a un borrador (uno guardado con una versión anterior o pegado a mano). */
export function completeDraft(value: Partial<Draft>, target: Target): Draft {
  const base = newDraft(target);
  const task = (value.task ?? base.task) as Task;
  const method = (value.method ?? (CAUSAL.includes(task) ? "lora" : "full")) as Method;
  return {
    ...base, ...value, task, method,
    model: { ...base.model, ...(value.model ?? {}) },
    lora: { ...DEFAULT_LORA, ...(value.lora ?? {}) },
    train: { ...defaultTrain(task, method, null), ...(value.train ?? {}) },
    data: { ...base.data, ...(value.data ?? {}) },
    output: { ...base.output, ...(value.output ?? {}) },
    target: value.target ?? target,
  };
}

/** El destino de partida para un entorno guardado como predeterminado (`local`, `runpod`, `vast` o `ssh:<id>`). */
export function targetFor(env: string, servers: { id: string; host: string; port: number; user: string; key: string | null; name: string;
  probe: { gpus: { memory_gb: number }[] } | null }[]): Target {
  if (env === "runpod") return { kind: "runpod", gpu: "", cloud: "SECURE", data_centers: [], disk_gb: 60, budget_usd: 5, keep: false, image: null, price_hour: null, memory_gb: null };
  if (env === "vast") return { kind: "vast", offer_id: 0, gpu: "", price_hour: 0, disk_gb: 60, budget_usd: 5, keep: false, image: null, memory_gb: null };
  if (env.startsWith("ssh:")) {
    const server = servers.find((s) => s.id === env.slice(4));
    if (server) return { kind: "ssh", host: server.host, port: server.port, user: server.user, key: server.key, memory_gb: server.probe?.gpus[0]?.memory_gb ?? null,
      env_id: server.id, name: server.name };
  }
  return { kind: "local" };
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
