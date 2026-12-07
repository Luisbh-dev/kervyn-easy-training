// Valores de partida por tarea y método, y la estimación de memoria de GPU.

import type { DataStats, Draft, LoraConfig, Method, ModelDetail, SshEnv, SystemInfo, Target, Task, TrainConfig } from "./types";

export const TASKS: Task[] = ["sft", "cpt", "embeddings", "reranker", "classification", "ocr"];
export const CAUSAL: Task[] = ["sft", "cpt"];

/** Familia de un modelo de OCR (como en engine/ket/ocr.py): el OCR propio de Kervyn, un codificador–decodificador de
 *  visión (TrOCR, Donut…) o un modelo de chat con imagen (Qwen2-VL, olmOCR…). */
export type OcrFamily = "kervyn" | "seq2seq" | "vlm";

export function ocrFamily(model: Pick<ModelDetail, "model_type"> | null | undefined): OcrFamily | null {
  if (!model) return null;
  if (model.model_type === "kervyn-ocr") return "kervyn";
  if (model.model_type === "vision-encoder-decoder") return "seq2seq";
  return "vlm";
}

/** ¿Se entrena con adaptador (LoRA, QLoRA)? Los modelos de lenguaje y los OCR de chat con imagen; Kervyn OCR y los
 *  codificador–decodificador, pequeños, se entrenan enteros. */
export function usesAdapters(task: Task, model?: Pick<ModelDetail, "model_type"> | null): boolean {
  if (CAUSAL.includes(task)) return true;
  if (task !== "ocr") return false;
  const family = ocrFamily(model);
  return family === null || family === "vlm";
}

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
    case "ocr": {
      // pequeños y enteros (Kervyn OCR, TrOCR): tasa baja, lotes de 8; de chat con imagen: como un modelo de lenguaje
      const small = (params ?? 1e9) < 6e8;
      if (method === "full" && small) return { ...base, epochs: 3, lr: 5e-5, batch_size: 8, grad_accum: 2, max_length: 1024, gradient_checkpointing: false, weight_decay: 0.01 };
      return { ...base, epochs: 3, lr: method === "full" ? 1e-5 : 1e-4, batch_size: method === "full" ? 1 : 2, grad_accum: method === "full" ? 16 : 8, max_length: 1024 };
    }
  }
}

/** Ajustes que solo se ven en el modo avanzado, con los valores que da el motor si no se tocan. */
export const ADVANCED_TRAIN = {
  optimizer: "auto", adam_beta1: 0.9, adam_beta2: 0.999, adam_epsilon: 1e-8, max_grad_norm: 1, min_lr_ratio: 0.1, lr_cycles: 2,
  save_total_limit: 2, early_stopping: 0, best_at_end: false, neftune: 0, label_smoothing: 0, group_by_length: false, workers: 0,
  attention: "auto", embed_loss: "auto", mini_batch_size: 32, matryoshka_dims: "",
  ocr_task: "auto", ocr_prompt: "", ocr_augment: true, ocr_eval_samples: 32, ocr_max_side: 1280,
} as const satisfies Partial<TrainConfig>;

/** Ajustes de ADVANCED_TRAIN que también se ven en el modo sencillo (qué hay en las imágenes, en «Datos»). */
const VISIBLE_IN_SIMPLE = ["ocr_task"];

export const DEFAULT_LORA: LoraConfig = {
  r: 16, alpha: 32, dropout: 0.05, target_modules: "all-linear", rslora: false, dora: false, bias: "none", modules_to_save: "", quant_type: "nf4", double_quant: true,
};

export const OPTIMIZERS = ["auto", "adamw_torch", "adamw_torch_fused", "adamw_8bit", "paged_adamw_8bit", "adafactor", "lion_8bit", "sgd"];
export const SCHEDULERS = ["cosine", "linear", "constant_with_warmup", "constant", "cosine_with_min_lr", "cosine_with_restarts", "polynomial", "inverse_sqrt"];
export const EMBED_LOSSES = ["auto", "mnrl", "cached_mnrl", "symmetric_mnrl", "cosent", "angle"];

/** Qué ajustes del modo avanzado se han cambiado (para avisar en el modo sencillo, donde no se ven). */
export function advancedChanges(draft: Draft, params: number | null, model?: Pick<ModelDetail, "model_type"> | null): string[] {
  const out: string[] = [];
  const train = draft.train;
  const basic = defaultTrain(draft.task, draft.method, params);
  const advanced = ADVANCED_TRAIN as Record<string, unknown>;
  for (const [key, value] of Object.entries(advanced)) {
    if (!VISIBLE_IN_SIMPLE.includes(key) && (train as unknown as Record<string, unknown>)[key] !== value) out.push(key);
  }
  for (const key of ["lr", "batch_size", "grad_accum", "warmup_ratio", "scheduler", "weight_decay", "gradient_checkpointing", "precision", "seed",
    "max_steps", "eval_steps", "save_steps", "logging_steps"] as const) {
    if (train[key] !== basic[key]) out.push(key);
  }
  if (usesAdapters(draft.task, model) && draft.method !== "full") {
    for (const [key, value] of Object.entries(DEFAULT_LORA)) {
      if (key === "alpha" ? draft.lora.alpha !== draft.lora.r * 2 : key !== "r" && (draft.lora as unknown as Record<string, unknown>)[key] !== value) out.push(`lora.${key}`);
    }
  }
  if (draft.data.system_prompt.trim()) out.push("system_prompt");
  if (draft.data.eval) out.push("eval");
  if (draft.model.revision) out.push("revision");
  if (draft.model.trust_remote_code) out.push("trust_remote_code");
  return out;
}

/** Deja los ajustes del modo avanzado como vienen (lo esencial se queda). */
export function resetAdvanced(draft: Draft, params: number | null): Draft {
  const basic = defaultTrain(draft.task, draft.method, params);
  return {
    ...draft,
    train: { ...basic, epochs: draft.train.epochs, max_length: draft.train.max_length, assistant_only_loss: draft.train.assistant_only_loss,
      ocr_task: draft.train.ocr_task },
    lora: { ...DEFAULT_LORA, r: draft.lora.r, alpha: draft.lora.r * 2 },
    data: { ...draft.data, system_prompt: "", eval: "", eval_split: "validation", max_rows: draft.data.max_rows },
    model: { ...draft.model, revision: null, trust_remote_code: false },
  };
}

export type Preset = "fast" | "balanced" | "quality";

export function applyPreset(train: TrainConfig, task: Task, preset: Preset, baseLength: number | null = null): TrainConfig {
  // OCR: los conjuntos suelen ser pequeños (cientos de recortes) y aguantan más pasadas
  const epochs = task === "ocr" ? { fast: 1, balanced: 3, quality: 5 }[preset]
    : { fast: 1, balanced: task === "classification" ? 3 : CAUSAL.includes(task) ? 2 : 1, quality: task === "classification" ? 5 : 3 }[preset];
  let max_length = train.max_length;
  if (CAUSAL.includes(task)) {
    if (preset === "fast") max_length = Math.min(train.max_length, 1024);
    // al volver de la prueba rápida se recupera la longitud de antes (la de serie o la que piden los datos)
    else if (baseLength && baseLength > 1024 && train.max_length === 1024) max_length = baseLength;
  }
  return { ...train, epochs, max_length };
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
      eval_split: "validation", system_prompt: "", extensions: [], repo: null, parts: [] },
    output: { merge: false, push_to_hub: null },
    target,
  };
}

/** Rellena con los valores por defecto lo que le falte a un borrador (uno guardado con una versión anterior o pegado a mano). */
export function completeDraft(value: Partial<Draft>, target: Target): Draft {
  const base = newDraft(target);
  const task = (value.task ?? base.task) as Task;
  const method = (value.method ?? (usesAdapters(task) ? "lora" : "full")) as Method;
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

/** Métodos que tienen sentido para una tarea y un modelo (los modelos pequeños de embeddings y clasificación, Kervyn
 *  OCR y los codificador–decodificador de visión se entrenan enteros). */
export function methodsFor(task: Task, model?: Pick<ModelDetail, "model_type"> | null): Method[] {
  return usesAdapters(task, model) ? ["lora", "qlora", "full"] : ["full"];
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
  const causal = CAUSAL.includes(task) || task === "ocr"; // un OCR escribe texto: también lleva los logits del vocabulario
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

/** Método recomendado según la memoria disponible (sin QLoRA si donde se entrena no la admite). */
export function recommendMethod(params: number | null, task: Task, train: TrainConfig, memory: number | null,
  model?: Pick<ModelDetail, "model_type"> | null, qlora = true): Method {
  if (!usesAdapters(task, model)) return "full";
  if (!params || !memory) return "lora";
  for (const method of (qlora ? ["lora", "qlora"] : ["lora"]) as Method[]) {
    const estimate = estimateVram(params, task, method, train);
    if (estimate && estimate.total <= memory * 0.85) return method;
  }
  return qlora ? "qlora" : "lora";
}

/** ¿Se puede usar QLoRA (bitsandbytes, solo NVIDIA) donde se va a entrenar? En esta máquina, si su GPU es NVIDIA (mientras no se
 *  sabe, sí). Los servidores por SSH solo se aceptan con GPU NVIDIA (nvidia-smi) y la nube alquila NVIDIA: sí. */
export function qloraOk(target: Target, system: SystemInfo | null, _envs: SshEnv[]): boolean {
  if (target.kind !== "local") return true;
  return !system || system.gpus[0]?.vendor.toUpperCase() === "NVIDIA";
}

/** Pasos y tiempo aproximados (para la estimación de coste en la nube). */
export function estimateSteps(rows: number | null, train: TrainConfig): number | null {
  if (!rows) return null;
  const perStep = Math.max(1, train.batch_size * train.grad_accum);
  const steps = Math.ceil(rows / perStep) * Math.ceil(train.epochs);
  return train.max_steps > 0 ? Math.min(steps, train.max_steps) : steps;
}

// ---------------------------------------------------------------------------------------------- datos

export const LENGTH_OPTIONS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];

/** Longitud máxima que cubre el 95 % de los ejemplos con un poco de margen, dentro de lo razonable para la tarea
 *  (los modelos de embeddings, reranker y clasificación suelen admitir 512). En «conocimiento» no hay recorte: el texto
 *  se corta en bloques. */
export function suggestLength(stats: DataStats | null, task: Task): number | null {
  if (!stats || !stats.rows || task === "cpt") return null;
  const causal = CAUSAL.includes(task);
  // OCR: el recuento es una estimación por caracteres que se queda corta con LaTeX o cifras, y el motor descarta (no recorta)
  // las filas que no caben: más margen y nunca por debajo de 512.
  const need = stats.tokens_p95 * (task === "ocr" ? 1.5 : 1.1) + 8;
  const cap = causal ? 8192 : task === "ocr" ? 4096 : 512; // OCR: el texto de un recorte (una página de tabla no pasa de ahí)
  const pick = LENGTH_OPTIONS.find((n) => n >= need) ?? cap;
  return Math.max(causal ? 256 : task === "ocr" ? 512 : 64, Math.min(pick, cap));
}

/** Parte de los ejemplos (0–1) que pasa de `length` tokens y se recortaría. */
export function overShare(stats: DataStats | null, length: number): number | null {
  if (!stats || !stats.rows) return null;
  const below = [...stats.over].filter(([l]) => l <= length).pop();
  return below ? below[1] / stats.rows : 1;
}

// ---------------------------------------------------------------------------------------------- tiempo y coste

/** Potencia de cálculo aproximada (TFLOPS densos en bf16/fp16) de las GPU más comunes. Orientativa. */
const GPU_TFLOPS: [RegExp, number][] = [
  [/B200|B300/i, 2250], [/H200|GH200/i, 989], [/H100.*(PCIe|NVL)/i, 756], [/H100/i, 989], [/A100|A800/i, 312], [/MI300/i, 1300],
  [/MI250/i, 362], [/L40S/i, 362], [/L40\b/i, 181], [/6000 Ada/i, 364], [/RTX PRO 6000/i, 500], [/RTX PRO 5000/i, 300],
  [/RTX PRO 4500/i, 200], [/RTX PRO 4000/i, 150], [/A6000/i, 155], [/A5000/i, 111], [/A4500/i, 95], [/A4000/i, 77], [/A40\b/i, 150],
  [/A10G/i, 70], [/A10\b/i, 125], [/L4\b/i, 121], [/V100/i, 125], [/T4\b/i, 65], [/5090/, 210], [/5080/, 113], [/5070 Ti/, 88],
  [/5070/, 62], [/4090/, 165], [/4080/, 98], [/4070 Ti/, 80], [/4070/, 58], [/4060/, 30], [/3090/, 71], [/3080/, 60], [/3070/, 41],
  [/3060/, 26], [/7900 XTX/i, 123], [/7900/i, 100], [/Apple|\bM[1-4]\b/i, 10],
];

export function gpuTflops(name: string | null | undefined, memory: number | null | undefined): number | null {
  const hit = name ? GPU_TFLOPS.find(([pattern]) => pattern.test(name)) : undefined;
  if (hit) return hit[1];
  if (!memory) return null;
  return memory >= 70 ? 300 : memory >= 40 ? 150 : memory >= 20 ? 70 : 25;
}

/** La GPU donde se va a entrenar: la de esta máquina, la del servidor guardado o la alquilada. */
export function targetGpu(target: Target, system: SystemInfo | null, envs: SshEnv[]): { name: string | null; memory: number | null; price: number | null } {
  if (target.kind === "local") {
    const gpu = system?.gpus[0];
    return { name: gpu?.name ?? null, memory: gpu?.memory_gb ?? null, price: null };
  }
  if (target.kind === "ssh") {
    const gpu = envs.find((e) => e.id === target.env_id)?.probe?.gpus[0];
    return { name: gpu?.name ?? null, memory: gpu?.memory_gb ?? target.memory_gb ?? null, price: null };
  }
  if (target.kind === "runpod") return { name: target.gpu || null, memory: target.memory_gb ?? null, price: target.price_hour };
  return { name: target.gpu || null, memory: target.memory_gb ?? null, price: target.price_hour || null };
}

export interface TimeEstimate {
  /** Segundos de entrenamiento (sin preparar la máquina) y una horquilla. */
  seconds: number;
  low: number;
  high: number;
  /** Segundos de preparación: arrancar la máquina, instalar el entorno y bajar el modelo. */
  setup: number;
  tokens: number;
  /** Coste en USD (máquina alquilada), con su horquilla. */
  cost: number | null;
  costHigh: number | null;
}

/**
 * Duración aproximada: tokens que se van a procesar × operaciones por token (6·P en completo, 4·P con LoRA, +2·P con
 * checkpointing de activaciones, ×1,3 en QLoRA) / (potencia de la GPU × aprovechamiento). Los modelos pequeños
 * aprovechan peor la GPU. Orientativa: el real puede ser la mitad o el doble.
 */
export function estimateTime(draft: Draft, params: number | null, stats: DataStats | null, gpu: { name: string | null; memory: number | null; price: number | null },
  cpu = false, totalRows: number | null = null): TimeEstimate | null {
  if (!params || !stats || !stats.rows) return null;
  const train = draft.train;
  const tflops = cpu ? 0.4 : gpuTflops(gpu.name, gpu.memory);
  if (!tflops) return null;
  const keep = draft.data.eval ? 1 : 1 - draft.data.eval_fraction;
  // `totalRows`: con conjuntos del Hub (que no se revisan), todas las filas; lo de cada fila sale de lo revisado
  let rows = Math.max(stats.rows, totalRows ?? 0) * keep;
  if (draft.data.max_rows) rows = Math.min(rows, draft.data.max_rows);
  // OCR: además del texto, la imagen (unos cientos de tokens visuales por recorte)
  const perRow = Math.min(stats.tokens_mean, train.max_length) * (train.group_by_length ? 1.1 : 1.35) + (draft.task === "ocr" ? 300 : 0);
  let tokens = draft.task === "cpt" ? stats.tokens_total * keep * (rows / Math.max(1, stats.rows * keep)) : rows * perRow;
  tokens *= train.epochs;
  if (train.max_steps > 0) {
    const perStep = train.batch_size * train.grad_accum * (draft.task === "cpt" ? train.max_length : perRow);
    tokens = Math.min(tokens, train.max_steps * perStep);
  }
  const full = draft.method === "full";
  let perToken = params * (full ? 6 : 4) + (train.gradient_checkpointing ? 2 * params : 0);
  if (draft.method === "qlora") perToken *= 1.3;
  const use = cpu ? 0.5 : params < 3e8 ? 0.12 : params < 2e9 ? 0.25 : 0.35;
  const seconds = (tokens * perToken) / (tflops * 1e12 * use) * 1.05;
  const download = (params * 2) / 60e6; // bajar el modelo a ~60 MB/s
  const setup = (draft.target.kind === "local" ? 60 : draft.target.kind === "ssh" ? 240 : 420) + download;
  const hours = (s: number) => (s + setup) / 3600;
  const cost = gpu.price ? hours(seconds) * gpu.price : null;
  return { seconds, low: seconds * 0.6, high: seconds * 1.8, setup, tokens, cost, costHigh: gpu.price ? hours(seconds * 1.8) * gpu.price : null };
}
