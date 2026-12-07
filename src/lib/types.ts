// Tipos compartidos con el núcleo (src-tauri) y con el motor (engine/ket).

export type Task = "sft" | "cpt" | "embeddings" | "reranker" | "classification" | "ocr";
export type Method = "lora" | "qlora" | "full";

export interface Gpu {
  vendor: string;
  name: string;
  memory_gb: number;
  driver: string | null;
  cuda: string | null;
  supported: boolean;
  note: string | null;
}

export interface SystemInfo {
  os: string;
  arch: string;
  host: string;
  cpu: string;
  cpus: number;
  ram_gb: number;
  disk_free_gb: number | null;
  gpus: Gpu[];
  ssh: boolean;
  /** ¿Se puede entrenar en esta máquina? Falso en un Mac con Intel (no hay PyTorch actual). Falta en versiones viejas. */
  local_training?: boolean;
  local_note?: string | null;
  /** Por qué no: `intel-mac` o `rosetta` (la versión de Intel en un Mac con Apple Silicon). */
  local_reason?: string | null;
}

export interface EngineStatus {
  uv: string | null;
  env: string;
  ready: boolean;
  detect: Record<string, unknown> | null;
  message: string | null;
}

export interface ModelSummary {
  id: string;
  author: string;
  pipeline: string | null;
  library: string | null;
  downloads: number;
  likes: number;
  params: number | null;
  license: string | null;
  gated: boolean;
  private: boolean;
  updated: string | null;
  kervyn: boolean;
  tasks: Task[];
}

export interface ModelDetail extends ModelSummary {
  architectures: string[];
  model_type: string | null;
  has_chat_template: boolean;
  size_gb: number | null;
  card_excerpt: string | null;
}

export interface FilePreview {
  path: string;
  kind: string;
  size_mb: number;
  columns: string[];
  rows: Record<string, unknown>[];
  total_rows: number | null;
  note: string | null;
  /** OCR: las primeras imágenes con su texto (`src`: la imagen en una URL data:, si no pesa mucho). */
  images?: { name: string; text: string; src: string | null }[];
}

/** Repositorio de GitHub o GitLab (de la lista de los tuyos o de la dirección de uno). */
export interface GitRepo {
  id: string;
  description: string | null;
  private: boolean;
  default_branch: string | null;
  updated: string | null;
  url: string;
}

/** Una rama bajada a la carpeta de la aplicación y lo que hay dentro. */
export interface GitFetched {
  path: string;
  provider: "github" | "gitlab";
  repo: string;
  branch: string;
  commit: string | null;
  files: number;
  size_mb: number;
  data_files: string[];
  image_folders: [string, number][];
  extensions: [string, number][];
  /** Ficheros que son punteros de Git LFS (el archivo del repositorio no trae su contenido). */
  lfs_pointers: number;
}

/** De dónde salen unos datos bajados de un repositorio (para recordarlo en el trabajo y al repetirlo). */
export interface GitOrigin {
  provider: "github" | "gitlab";
  host: string | null;
  repo: string;
  branch: string;
  commit: string | null;
  /** Lo que se usa: «.» (todo el repositorio como textos), un fichero de datos o una carpeta de imágenes. */
  path: string;
}

export type Target =
  | { kind: "local" }
  | { kind: "ssh"; host: string; port: number; user: string; key: string | null; memory_gb?: number | null; env_id?: string | null; name?: string | null }
  | { kind: "runpod"; gpu: string; cloud: "SECURE" | "COMMUNITY"; data_centers: string[]; disk_gb: number; budget_usd: number; keep: boolean; image: string | null;
      price_hour: number | null; memory_gb?: number | null }
  | { kind: "vast"; offer_id: number; gpu: string; price_hour: number; disk_gb: number; budget_usd: number; keep: boolean; image: string | null;
      memory_gb?: number | null };

export interface CloudMachine {
  provider: string;
  id: string;
  price_hour: number;
  created: string;
  deleted: boolean;
  gpu: string;
  ssh_host: string | null;
  ssh_port: number | null;
}

export interface JobMeta {
  id: string;
  name: string;
  created: string;
  task: Task;
  model: string;
  method: Method;
  target: Target;
  status: "ready" | "preparing" | "provisioning" | "running" | "done" | "error" | "stopped";
  stage: string | null;
  started: string | null;
  finished: string | null;
  summary: Record<string, unknown> | null;
  error: string | null;
  cloud: CloudMachine | null;
  remote_dir: string | null;
  downloaded: boolean;
}

export interface JobEvent {
  t: number;
  type: string;
  [key: string]: unknown;
}

export interface CloudGpu {
  id: string;
  name: string;
  memory_gb: number;
  price_hour: number;
  availability: string;
  location: string | null;
  reliability: number | null;
  cpus: number | null;
  ram_gb: number | null;
  download_mbps: number | null;
  offer_id: number | null;
}

export interface RemoteInfo {
  ok: boolean;
  message: string;
  gpus: Gpu[];
  os: string | null;
  python: string | null;
  disk: string | null;
}

export interface TrainConfig {
  epochs: number;
  lr: number;
  batch_size: number;
  grad_accum: number;
  max_length: number;
  warmup_ratio: number;
  scheduler: string;
  weight_decay: number;
  gradient_checkpointing: boolean;
  precision: "auto" | "bf16" | "fp16" | "fp32";
  seed: number;
  logging_steps: number;
  assistant_only_loss: boolean;
  max_steps: number;
  eval_steps: number | null;
  save_steps: number | null;
  // modo avanzado (el motor los lee con valores por defecto si faltan)
  optimizer: string;
  adam_beta1: number;
  adam_beta2: number;
  adam_epsilon: number;
  max_grad_norm: number;
  min_lr_ratio: number;
  lr_cycles: number;
  save_total_limit: number;
  early_stopping: number;
  best_at_end: boolean;
  neftune: number;
  label_smoothing: number;
  group_by_length: boolean;
  workers: number;
  attention: "auto" | "sdpa" | "eager" | "flash_attention_2";
  embed_loss: string;
  mini_batch_size: number;
  matryoshka_dims: string;
  // OCR
  /** Qué hay en cada imagen si los datos no lo dicen: auto (se deduce del texto), text, table o formula. */
  ocr_task: "auto" | "text" | "table" | "formula";
  /** Instrucción que acompaña a la imagen en los modelos de chat (vacío = «Transcribe el texto de la imagen.»). */
  ocr_prompt: string;
  /** Degradación leve de documento al entrenar (Kervyn OCR). */
  ocr_augment: boolean;
  /** Ejemplos de evaluación que se leen antes y después para medir el error por carácter. */
  ocr_eval_samples: number;
  /** Lado mayor de las imágenes en los modelos de chat (las grandes dan miles de tokens). */
  ocr_max_side: number;
}

export interface LoraConfig {
  r: number;
  alpha: number;
  dropout: number;
  target_modules: string;
  rslora: boolean;
  dora: boolean;
  bias: "none" | "lora_only" | "all";
  modules_to_save: string;
  quant_type: "nf4" | "fp4";
  double_quant: boolean;
}

export type DataSource = "local" | "hub" | "git";

export interface DataSpec {
  /** `git`: un repositorio de GitHub o GitLab bajado a una carpeta de la aplicación (para el motor, datos locales). Con
   *  partes, el de la primera (espejo); la evaluación (`eval`) sigue a este: un nombre del Hub o una ruta. */
  source: DataSource;
  train: string;
  eval: string;
  config: string;
  split: string;
  eval_fraction: number;
  format: string;
  columns: Record<string, string>;
  max_rows: number | null;
  eval_split: string;
  system_prompt: string;
  /** Qué ficheros de una carpeta son documentos (un repositorio: código y documentación). Vacío = .txt y .md. */
  extensions: string[];
  repo: GitOrigin | null;
  /** Lista completa de partes del entrenamiento (conjuntos del Hub, ficheros o carpetas de este equipo y repositorios, mezclados).
   *  `source`, `train`, `extensions` y `repo` (y en el Hub `config` y `split`) son el espejo de la primera. Falta en los
   *  borradores y trabajos antiguos: entonces hay una sola parte. */
  parts?: DataPart[];
}

/** Una parte de los datos: un conjunto del Hub, un fichero o carpeta de este equipo, o una carpeta de repositorio bajada (o
 *  un fichero o carpeta de dentro). */
export interface DataPart {
  /** Falta en los trabajos de antes (solo había repositorios): `git` si trae `repo`, si no `local`. */
  source?: DataSource;
  /** Ruta de este equipo, o el conjunto del Hub (`organización/nombre`). */
  train: string;
  extensions: string[];
  repo: GitOrigin | null;
  /** Hub: configuración y partición. */
  config?: string;
  split?: string;
  /** Como mucho estas filas de esta parte, al azar (vacío: todas). `data.max_rows` es para el total. */
  max_rows?: number | null;
  /** OCR: qué hay en las imágenes de esta parte si sus filas no lo dicen (el ejemplo de fórmulas en LaTeX); las demás partes
   *  siguen `train.ocr_task`. */
  ocr_task?: "text" | "table" | "formula" | null;
}

export interface Draft {
  name: string;
  task: Task;
  model: { id: string; revision: string | null; trust_remote_code: boolean };
  method: Method;
  lora: LoraConfig;
  train: TrainConfig;
  data: DataSpec;
  output: { merge: boolean; push_to_hub: { repo: string; private: boolean } | null };
  target: Target;
}

export type Page = "home" | "new" | "runs" | "run" | "envs" | "settings";

export type Mode = "simple" | "advanced";

/** Servidor con GPU guardado en «Entornos» (lo guarda el núcleo en environments.json; la clave privada nunca, solo su ruta). */
export interface SshEnv {
  id: string;
  name: string;
  host: string;
  port: number;
  user: string;
  key: string | null;
  notes: string | null;
  probe: RemoteInfo | null;
  checked: string | null;
  created: string | null;
}

/** Revisión de un fichero de datos local (la hace el núcleo, sin Python). Tokens aproximados: caracteres / 3,6. */
export interface DataStats {
  rows: number;
  complete: boolean;
  empty: number;
  invalid: number;
  duplicates: number;
  tokens_mean: number;
  tokens_p50: number;
  tokens_p95: number;
  tokens_max: number;
  tokens_total: number;
  over: [number, number][];
  no_reply: number;
  conversations: number;
  turns_mean: number;
  labels: [string, number][];
  label_kinds: number;
  note: string | null;
  /** OCR: imágenes encontradas y filas cuya imagen no existe (las que no tienen texto van en `empty`). */
  images?: number;
  missing_images?: number;
}
