// Puente con el núcleo de la aplicación (órdenes de Tauri). Fuera de Tauri (vista en el navegador para diseñar) responde
// con datos de ejemplo, para poder ver todas las pantallas sin GPU ni claves.

import type {
  CloudGpu, DataStats, Draft, EngineStatus, FilePreview, GitFetched, GitRepo, JobEvent, JobMeta, ModelDetail, ModelSummary, RemoteInfo, SshEnv,
  SystemInfo, Task,
} from "./types";

export type GitProvider = "github" | "gitlab";

export const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

async function call<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  if (!inTauri) return mock(cmd, args) as T;
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}

export type Unlisten = () => void;

export async function on<T>(event: string, handler: (payload: T) => void): Promise<Unlisten> {
  if (!inTauri) return () => undefined;
  const { listen } = await import("@tauri-apps/api/event");
  return listen<T>(event, (e) => handler(e.payload));
}

/** Trabajos que esta ventana ha lanzado o vuelto a seguir en esta sesión: los sigue ella (con su vigilante de gasto y el borrado
 *  al final). Tras reiniciar la aplicación está vacío, así que una máquina que quedó en marcha vuelve a avisar. */
const followed = new Set<string>();
export function isFollowed(id: string): boolean { return followed.has(id); }

export const api = {
  systemInfo: () => call<SystemInfo>("system_info"),
  engineStatus: () => call<EngineStatus>("engine_status"),
  engineSetup: () => call<EngineStatus>("engine_setup"),
  secretsStatus: () => call<Record<string, { set: boolean; masked?: string; error?: string }>>("secrets_status"),
  secretSet: (name: string, value: string) => call<void>("secret_set", { name, value }),
  secretDelete: (name: string) => call<void>("secret_delete", { name }),
  hfKervyn: () => call<ModelSummary[]>("hf_kervyn"),
  hfSearch: (query: string, task: Task | null, limit = 30) => call<ModelSummary[]>("hf_search", { query, task, limit }),
  hfModel: (id: string) => call<ModelDetail>("hf_model", { id }),
  /** Primeras filas de un conjunto del Hub; `total`: filas de esa partición (null si el servidor de vistas previas no lo sabe). */
  hfDatasetPreview: (id: string, config: string | null, split: string | null) =>
    call<{ columns: string[]; rows: Record<string, unknown>[]; config: string; split: string; splits: { config: string; split: string }[]; total: number | null }>(
      "hf_dataset_preview", { id, config, split }),
  /** `task` = "ocr": imágenes con su texto (y miniaturas); `extensions`: qué ficheros de una carpeta son documentos. */
  previewFile: (path: string, limit = 8, task: Task | null = null, extensions: string[] | null = null) =>
    call<FilePreview>("preview_file", { path, limit, task, extensions: extensions?.length ? extensions : null }),
  engineInspect: (draft: Draft) => call<Record<string, unknown>>("engine_inspect", { draft }),
  jobCreate: (draft: Draft) => call<JobMeta>("job_create", { draft }),
  jobStart: (id: string) => call<JobMeta>("job_start", { id }).then((meta) => { followed.add(id); return meta; }),
  jobStop: (id: string, force = false) => call<void>("job_stop", { id, force }),
  jobList: () => call<JobMeta[]>("job_list"),
  jobGet: (id: string) => call<{ meta: JobMeta; job: Draft; events: JobEvent[]; dir: string }>("job_get", { id }),
  jobDelete: (id: string) => call<void>("job_delete", { id }),
  jobReattach: (id: string) => call<void>("job_reattach", { id }).then(() => { followed.add(id); }),
  jobGenerate: (id: string, prompt: string, tuned: boolean) => call<{ text: string }>("job_generate", { id, prompt, tuned }),
  /** Lo que lee el OCR base (`tuned` = false) o el ajustado en una imagen o un PDF. */
  jobOcr: (id: string, path: string, tuned: boolean, mode: "page" | "block", task: "text" | "table" | "formula" = "text") =>
    call<{ text: string }>("job_ocr", { id, path, tuned, mode, task }),
  gitRepos: (provider: GitProvider, host: string | null, query = "") => call<GitRepo[]>("git_repos", { provider, host, query }),
  gitBranches: (provider: GitProvider, host: string | null, repo: string) =>
    call<{ repo: GitRepo; host: string; branch: string | null; branches: string[] }>("git_branches", { provider, host, repo }),
  gitFetch: (provider: GitProvider, host: string | null, repo: string, branch: string | null) =>
    call<GitFetched>("git_fetch", { provider, host, repo, branch }),
  gitWhoami: (provider: GitProvider, host: string | null) => call<string>("git_whoami", { provider, host }),
  sshProbe: (host: string, port: number, user: string, key: string | null) => call<RemoteInfo>("ssh_probe", { host, port, user, key }),
  runpodGpus: (cloud: string, region: string) => call<CloudGpu[]>("runpod_gpus", { cloud, region }),
  runpodBalance: () => call<number>("runpod_balance"),
  vastOffers: (minMemoryGb: number, region: string, maxPrice: number, diskGb: number) =>
    call<CloudGpu[]>("vast_offers", { minMemoryGb, region, maxPrice, diskGb }),
  vastBalance: () => call<number>("vast_balance"),
  cloudPublicKey: () => call<string>("cloud_public_key"),
  cloudLive: () => call<{ id: string; name: string; status: string; cloud: JobMeta["cloud"] }[]>("cloud_live"),
  cloudDelete: (id: string) => call<boolean>("cloud_delete", { id }),
  envList: () => call<SshEnv[]>("env_list"),
  envSave: (env: SshEnv) => call<SshEnv>("env_save", { env }),
  envDelete: (id: string) => call<void>("env_delete", { id }),
  envCheck: (id: string) => call<SshEnv>("env_check", { id }),
  /** Revisión de todas las partes de los datos juntas (el núcleo las agrega). */
  dataStats: (parts: { path: string; extensions?: string[] | null }[], task: Task, columns: Record<string, string> | null = null) =>
    call<DataStats>("data_stats", {
      parts: parts.map((p) => ({ path: p.path, extensions: p.extensions?.length ? p.extensions : null })),
      task, columns: columns && Object.keys(columns).length ? columns : null,
    }),
};

/** Extensiones de texto y código que se leen de un repositorio, de partida. */
export const REPO_EXTENSIONS = ["md", "txt", "rst", "py", "js", "jsx", "ts", "tsx", "rs", "go", "java", "kt", "c", "h", "cpp", "hpp", "cs", "rb", "php",
  "swift", "sql", "sh", "yaml", "yml", "toml", "html", "css", "vue", "svelte"];

/** Ficheros soltados sobre la ventana (arrastrar y soltar). `hover` avisa mientras se arrastra por encima. */
export async function onFileDrop(handler: (paths: string[]) => void, hover: (over: boolean) => void): Promise<Unlisten> {
  if (!inTauri) return () => undefined;
  const { getCurrentWebview } = await import("@tauri-apps/api/webview");
  return getCurrentWebview().onDragDropEvent((event) => {
    const payload = event.payload;
    if (payload.type === "drop") {
      hover(false);
      handler(payload.paths);
    } else {
      hover(payload.type !== "leave");
    }
  });
}

/** Título de la ventana (con el progreso del entrenamiento en marcha). */
export async function setWindowTitle(title: string) {
  if (!inTauri) {
    document.title = title;
    return;
  }
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().setTitle(title).catch(() => undefined);
}

/** Si la ventana no está delante, la marca en la barra de tareas (Windows, Linux) o hace saltar el icono (macOS). */
export async function requestAttention() {
  if (!inTauri) return;
  const { getCurrentWindow, UserAttentionType } = await import("@tauri-apps/api/window");
  const window = getCurrentWindow();
  if (!(await window.isFocused().catch(() => true))) await window.requestUserAttention(UserAttentionType.Informational).catch(() => undefined);
}

const DATA_FILES = { name: "Datos", extensions: ["jsonl", "json", "csv", "tsv", "parquet", "txt", "md"] };
const OCR_FILES = { name: "Datos", extensions: ["jsonl", "json", "csv", "tsv", "parquet"] };

export async function pickFile(directory = false, ocr = false): Promise<string | null> {
  if (!inTauri) return directory ? (ocr ? "/datos/recortes" : "/datos/corpus") : ocr ? "/datos/recortes/etiquetas.jsonl" : "/datos/conversaciones.jsonl";
  const { open } = await import("@tauri-apps/plugin-dialog");
  const result = await open({ multiple: false, directory, filters: directory ? undefined : [ocr ? OCR_FILES : DATA_FILES] });
  return typeof result === "string" ? result : null;
}

let mockPicks = 0;

/** Uno o varios ficheros (o carpetas) de datos de una vez; vacío si se cancela. */
export async function pickFiles(directory = false, ocr = false): Promise<string[]> {
  if (!inTauri) {
    // en el navegador, cada vez otro, para poder probar varias partes
    const n = mockPicks++;
    const base = directory ? (ocr ? "/datos/recortes" : "/datos/corpus") : ocr ? "/datos/recortes/etiquetas" : "/datos/conversaciones";
    return [n ? `${base}-${n + 1}${directory ? "" : ".jsonl"}` : `${base}${directory ? "" : ".jsonl"}`];
  }
  const { open } = await import("@tauri-apps/plugin-dialog");
  const result = await open({ multiple: true, directory, filters: directory ? undefined : [ocr ? OCR_FILES : DATA_FILES] });
  return Array.isArray(result) ? result : typeof result === "string" ? [result] : [];
}

/** Una imagen o un PDF (para probar un OCR). */
export async function pickImage(): Promise<string | null> {
  if (!inTauri) return "/datos/factura.pdf";
  const { open } = await import("@tauri-apps/plugin-dialog");
  const result = await open({ multiple: false, directory: false,
    filters: [{ name: "Imagen o PDF", extensions: ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "gif", "pdf"] }] });
  return typeof result === "string" ? result : null;
}

export async function pickKey(): Promise<string | null> {
  if (!inTauri) return "~/.ssh/id_ed25519";
  const { open } = await import("@tauri-apps/plugin-dialog");
  const result = await open({ multiple: false, directory: false });
  return typeof result === "string" ? result : null;
}

export async function openExternal(url: string) {
  if (!inTauri) {
    window.open(url, "_blank", "noopener");
    return;
  }
  const { openUrl } = await import("@tauri-apps/plugin-opener");
  await openUrl(url);
}

export async function openFolder(path: string) {
  if (!inTauri) return;
  const { openPath } = await import("@tauri-apps/plugin-opener");
  await openPath(path);
}

// ---------------------------------------------------------------------------------------------- ejemplo

const kervynModels: ModelSummary[] = [
  { id: "Kervyn-AI/Kervyn-Embeddings-100M-Preview", author: "Kervyn-AI", pipeline: "sentence-similarity", library: "sentence-transformers", downloads: 1840,
    likes: 21, params: 110_000_000, license: "apache-2.0", gated: false, private: false, updated: "2026-11-15", kervyn: true, tasks: ["embeddings"] },
  { id: "Kervyn-AI/Kervyn-Rerank-100M-Preview", author: "Kervyn-AI", pipeline: "text-ranking", library: "sentence-transformers", downloads: 960,
    likes: 14, params: 104_000_000, license: "apache-2.0", gated: false, private: false, updated: "2026-11-15", kervyn: true, tasks: ["reranker"] },
  { id: "Kervyn-AI/Kervyn-OCR-130M-Preview", author: "Kervyn-AI", pipeline: "image-to-text", library: null, downloads: 420,
    likes: 9, params: 132_525_600, license: "apache-2.0", gated: false, private: false, updated: "2026-12-01", kervyn: true, tasks: ["ocr"] },
];

const ocrModels: ModelSummary[] = [
  { id: "lightonai/LightOnOCR-2-1B", author: "lightonai", pipeline: "image-text-to-text", library: "transformers", downloads: 180_000, likes: 320,
    params: 1_010_000_000, license: "apache-2.0", gated: false, private: false, updated: "2026-10-02", kervyn: false, tasks: ["ocr", "sft"] },
  { id: "microsoft/trocr-base-printed", author: "microsoft", pipeline: "image-to-text", library: "transformers", downloads: 240_000, likes: 190,
    params: 334_000_000, license: null, gated: false, private: false, updated: "2024-05-27", kervyn: false, tasks: ["ocr"] },
];

/** Una «imagen» de ejemplo para la vista en el navegador: un SVG con el texto pintado. */
function sampleImage(text: string, width = 360, height = 44): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#fbfaf6"/>`
    + `<text x="10" y="${height / 2 + 6}" font-family="Georgia, serif" font-size="17" fill="#1a1a1a">${text}</text></svg>`;
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
}

const ocrSamples = [
  ["linea-001.png", "Resolución de 12 de marzo de 2025, de la Dirección General"],
  ["linea-002.png", "Total a pagar: 1.284,40 € (IVA incluido)"],
  ["tabla-001.png", "| Concepto | Importe |\n|---|---|\n| Base | 1.061,49 |\n| IVA 21 % | 222,91 |"],
  ["formula-001.png", "$$E = mc^2$$"],
];

const hubModels: ModelSummary[] = [
  { id: "Qwen/Qwen2.5-1.5B-Instruct", author: "Qwen", pipeline: "text-generation", library: "transformers", downloads: 2_300_000, likes: 520,
    params: 1_540_000_000, license: "apache-2.0", gated: false, private: false, updated: "2025-01-12", kervyn: false, tasks: ["sft", "cpt"] },
  { id: "meta-llama/Llama-3.2-3B-Instruct", author: "meta-llama", pipeline: "text-generation", library: "transformers", downloads: 1_900_000, likes: 1400,
    params: 3_210_000_000, license: "llama3.2", gated: true, private: false, updated: "2024-10-24", kervyn: false, tasks: ["sft", "cpt"] },
  { id: "HuggingFaceTB/SmolLM2-1.7B-Instruct", author: "HuggingFaceTB", pipeline: "text-generation", library: "transformers", downloads: 410_000, likes: 610,
    params: 1_710_000_000, license: "apache-2.0", gated: false, private: false, updated: "2025-02-03", kervyn: false, tasks: ["sft", "cpt"] },
  { id: "mistralai/Mistral-7B-Instruct-v0.3", author: "mistralai", pipeline: "text-generation", library: "transformers", downloads: 1_200_000, likes: 1800,
    params: 7_250_000_000, license: "apache-2.0", gated: false, private: false, updated: "2024-08-21", kervyn: false, tasks: ["sft", "cpt"] },
];

function mockEvents(): JobEvent[] {
  const events: JobEvent[] = [
    { t: 1, type: "start", task: "sft", model: "Qwen/Qwen2.5-1.5B-Instruct" },
    { t: 2, type: "stage", stage: "loading_data" },
    { t: 3, type: "data", format: "messages", rows_train: 4800, rows_eval: 240, tokens_mean: 412, tokens_p95: 1180, truncated: 3, max_length: 2048 },
    { t: 4, type: "stage", stage: "loading_model" },
    { t: 5, type: "model", params: 1_543_714_304, trainable_params: 18_464_768, device: "cuda", precision: "bf16", method: "lora" },
    { t: 6, type: "stage", stage: "training" },
  ];
  for (let step = 10; step <= 420; step += 10) {
    const loss = 1.9 * Math.exp(-step / 160) + 0.62 + 0.05 * Math.sin(step / 7);
    events.push({ t: 6 + step, type: "progress", step, total_steps: 600, loss, lr: 2e-4 * Math.min(1, step / 18) * (0.5 + 0.5 * Math.cos((Math.PI * step) / 600)),
      grad_norm: 0.6 + 0.2 * Math.cos(step / 11), samples_per_s: 21.4, gpu_mem_gb: 14.2, eta_s: (600 - step) * 3.1, epoch: step / 300 });
    if (step % 60 === 0) events.push({ t: 6 + step, type: "eval", step, eval_loss: 1.8 * Math.exp(-step / 170) + 0.71 });
  }
  return events;
}

const mockJobs: JobMeta[] = [
  { id: "20261129-1712-soporte-es", name: "soporte-es", created: "2026-11-29T17:12:00Z", task: "sft", model: "Qwen/Qwen2.5-1.5B-Instruct", method: "lora",
    target: { kind: "local" }, status: "running", stage: "training", started: "2026-11-29T17:12:30Z", finished: null, summary: null, error: null, cloud: null,
    remote_dir: null, downloaded: false },
  { id: "20261128-0930-buscador-legal", name: "buscador-legal", created: "2026-11-28T09:30:00Z", task: "embeddings", model: "Kervyn-AI/Kervyn-Embeddings-100M-Preview",
    method: "full", target: { kind: "runpod", gpu: "NVIDIA RTX 4090", cloud: "SECURE", data_centers: [], disk_gb: 40, budget_usd: 3, keep: false, image: null, price_hour: 0.69 },
    status: "done", stage: "saving", started: "2026-11-28T09:31:00Z", finished: "2026-11-28T10:12:00Z", summary: { final_loss: 0.214, steps: 1250, kind: "model" },
    error: null, cloud: { provider: "runpod", id: "abc123", price_hour: 0.69, created: "2026-11-28T09:31:00Z", deleted: true, gpu: "RTX 4090", ssh_host: null, ssh_port: null },
    remote_dir: null, downloaded: true },
  { id: "20261205-1840-facturas-ocr", name: "facturas-ocr", created: "2026-12-05T18:40:00Z", task: "ocr", model: "Kervyn-AI/Kervyn-OCR-130M-Preview",
    method: "full", target: { kind: "local" }, status: "done", stage: "saving", started: "2026-12-05T18:40:20Z", finished: "2026-12-05T19:02:00Z",
    summary: { final_loss: 0.318, eval_loss: 0.402, steps: 360, kind: "model", family: "kervyn-ocr", cer_before: 0.0712, cer: 0.0143, train_runtime_s: 1290 },
    error: null, cloud: null, remote_dir: null, downloaded: false },
];

const a100 = { vendor: "NVIDIA", name: "NVIDIA A100-SXM4-80GB", memory_gb: 80, driver: "550.54", cuda: "12.4", supported: true, note: null };
let mockEnvs: SshEnv[] = [
  { id: "ssh-1", name: "Servidor del laboratorio", host: "gpu.laboratorio.example", port: 22, user: "ubuntu", key: "~/.ssh/id_ed25519", notes: "2 × A100 · fines de semana",
    probe: { ok: true, message: "Conectado", gpus: [a100, a100], os: "Linux 6.8.0", python: "Python 3.12.3", disk: "/dev/nvme0n1 1.8T 410G 1.4T 23% /" },
    checked: new Date(Date.now() - 25 * 60_000).toISOString(), created: "2026-11-20T10:00:00Z" },
  { id: "ssh-2", name: "Torre de casa", host: "192.168.1.40", port: 2222, user: "yo", key: null, notes: null,
    probe: { ok: false, message: "ssh: connect to host 192.168.1.40 port 2222: Connection timed out", gpus: [], os: null, python: null, disk: null },
    checked: new Date(Date.now() - 3 * 3600_000).toISOString(), created: "2026-11-24T18:00:00Z" },
];

function mock(cmd: string, args?: Record<string, unknown>): unknown {
  switch (cmd) {
    case "env_list":
      return mockEnvs;
    case "data_stats":
      if (args?.task === "ocr") {
        return { rows: 1072, complete: true, empty: 12, invalid: 0, duplicates: 3, tokens_mean: 14.2, tokens_p50: 12, tokens_p95: 41, tokens_max: 188, tokens_total: 15_222,
          over: [[64, 9], [128, 2], [256, 0], [512, 0], [1024, 0], [2048, 0], [4096, 0], [8192, 0], [16384, 0], [32768, 0]], no_reply: 0, conversations: 0, turns_mean: 0,
          labels: [], label_kinds: 0, note: null, images: 1072, missing_images: 0 };
      }
      return { rows: 5040, complete: true, empty: 0, invalid: 0, duplicates: 37, tokens_mean: 412.6, tokens_p50: 318, tokens_p95: 1182, tokens_max: 4096,
        tokens_total: 2_079_500, over: [[64, 5040], [128, 4790], [256, 3210], [512, 1350], [1024, 410], [2048, 9], [4096, 0], [8192, 0], [16384, 0], [32768, 0]],
        no_reply: 3, conversations: 5040, turns_mean: 3.4, labels: [], label_kinds: 0, note: null };
    case "env_save": {
      const env = { ...(args?.env as SshEnv) };
      if (!env.id) env.id = `ssh-${Date.now()}`;
      mockEnvs = mockEnvs.some((e) => e.id === env.id) ? mockEnvs.map((e) => (e.id === env.id ? env : e)) : [...mockEnvs, env];
      return env;
    }
    case "env_delete":
      mockEnvs = mockEnvs.filter((e) => e.id !== args?.id);
      return null;
    case "env_check": {
      const env = mockEnvs.find((e) => e.id === args?.id)!;
      const checked = { ...env, checked: new Date().toISOString(), probe: env.probe?.ok ? env.probe : { ok: true, message: "Conectado",
        gpus: [{ ...a100, name: "NVIDIA GeForce RTX 3090", memory_gb: 24 }], os: "Linux 6.11.0", python: "Python 3.12.7", disk: "/dev/sda2 931G 220G 711G 24% /" } };
      mockEnvs = mockEnvs.map((e) => (e.id === env.id ? checked : e));
      return checked;
    }
    case "system_info":
      return { os: "Windows 11 Pro", arch: "x86_64", host: "estudio", cpu: "AMD Ryzen 9 7950X", cpus: 32, ram_gb: 63.7, disk_free_gb: 812,
        gpus: [{ vendor: "NVIDIA", name: "NVIDIA GeForce RTX 4090", memory_gb: 24, driver: "566.14", cuda: "12.7", supported: true, note: null }], ssh: true,
        local_training: true, local_note: null, local_reason: null };
    case "engine_status":
      return { uv: "uv 0.13.8", env: "C:\\Users\\yo\\AppData\\Roaming\\ai.kervyn.easytraining\\python\\env", ready: true,
        detect: { torch: "2.15.0+cu128", cuda: true, devices: [{ name: "NVIDIA GeForce RTX 4090", memory_gb: 24 }] }, message: null };
    case "secrets_status":
      return { hf_token: { set: true, masked: "hf_x…9QzA" }, runpod_api_key: { set: true, masked: "rpa_…K2Lm" }, vast_api_key: { set: false },
        github_token: { set: true, masked: "ghp_…7XkQ" }, gitlab_token: { set: false } };
    case "hf_kervyn":
      return kervynModels;
    case "hf_search": {
      const q = String(args?.query ?? "").toLowerCase();
      const pool = args?.task === "ocr" ? ocrModels : hubModels;
      return pool.filter((m) => !q || m.id.toLowerCase().includes(q));
    }
    case "hf_model": {
      const found = [...kervynModels, ...hubModels, ...ocrModels].find((m) => m.id === args?.id) ?? hubModels[0];
      const kind = found.id.includes("Kervyn-OCR") ? { architectures: [], model_type: "kervyn-ocr", has_chat_template: false, size_gb: 0.5 }
        : found.id.includes("trocr") ? { architectures: ["VisionEncoderDecoderModel"], model_type: "vision-encoder-decoder", has_chat_template: false, size_gb: 1.3 }
        : found.tasks.includes("ocr") ? { architectures: ["Qwen2VLForConditionalGeneration"], model_type: "qwen2_vl", has_chat_template: true, size_gb: 2.1 }
        : { architectures: ["Qwen2ForCausalLM"], model_type: "qwen2", has_chat_template: true, size_gb: 3.1 };
      return { ...found, ...kind, card_excerpt: null };
    }
    case "git_repos":
      return [
        { id: "Luisbh-dev/kervyn-docs", description: "Documentación de Kervyn", private: true, default_branch: "main", updated: "2026-12-04T10:00:00Z", url: "https://github.com/Luisbh-dev/kervyn-docs" },
        { id: "Luisbh-dev/facturas-ocr", description: "Recortes de facturas con su transcripción", private: true, default_branch: "main", updated: "2026-12-01T18:20:00Z", url: "https://github.com/Luisbh-dev/facturas-ocr" },
        { id: "Luisbh-dev/kervyn-easy-training", description: "Ajuste fino de modelos, fácil y gráfico", private: false, default_branch: "main", updated: "2026-11-30T12:00:00Z", url: "https://github.com/Luisbh-dev/kervyn-easy-training" },
      ].filter((r) => !args?.query || r.id.toLowerCase().includes(String(args.query).toLowerCase()));
    case "git_branches":
      return { repo: { id: String(args?.repo).replace(/^https?:\/\/[^/]+\//, ""), description: null, private: false, default_branch: "main", updated: null, url: "" },
        host: "https://github.com", branch: "main", branches: ["main", "dev", "datos-2026"] };
    case "git_fetch":
      return { path: `/app/repos/${String(args?.provider ?? "github")}/${String(args?.repo).replace(/^https?:\/\/[^/]+\//, "").replace(/\//g, "__")}/${String(args?.branch ?? "main")}-abc1234`, provider: args?.provider ?? "github", repo: String(args?.repo), branch: String(args?.branch ?? "main"),
        commit: "abc12345c2e3", files: 1284, size_mb: 86.2, data_files: ["datos/train.jsonl", "datos/eval.jsonl", "tablas/etiquetas.csv"],
        image_folders: [["recortes/lineas", 912], ["recortes/tablas", 148]], extensions: [["png", 1060], ["txt", 1060], ["md", 14], ["py", 9], ["jsonl", 2]], lfs_pointers: 0 };
    case "git_whoami":
      return "Luisbh-dev";
    case "job_ocr":
      return { text: args?.tuned ? "Resolución de 12 de marzo de 2025, de la Dirección General de Tributos." : "Resolucion de 12 de rnarzo de 2025, de la Direccion General de Tributes." };
    case "preview_file":
      if (args?.task === "ocr") {
        return { path: String(args?.path), kind: "images", size_mb: 0, columns: ["image", "text"], total_rows: 1060, note: "Cada imagen con su texto al lado es un ejemplo",
          rows: ocrSamples.map(([image, text]) => ({ image, text })), images: ocrSamples.map(([name, text]) => ({ name, text, src: sampleImage(text.split("\n")[0].replace(/[|$]/g, " ").trim()) })) };
      }
      if (args?.extensions) {
        return { path: String(args?.path), kind: "folder", size_mb: 0, columns: ["text"], total_rows: 214, note: "Cada fichero .md, .py, .ts… es un documento", images: [],
          rows: [{ text: "# Kervyn\n\nModelos propios en español…", _file: "README.md" }, { text: "def entrenar(config):\n    …", _file: "src/entrenar.py" }] };
      }
      return { path: String(args?.path), kind: "jsonl", size_mb: 7.4, columns: ["messages"], total_rows: 5040, note: null,
        rows: [
          { messages: [{ role: "system", content: "Eres el asistente de soporte de Acme." }, { role: "user", content: "¿Cómo cambio mi contraseña?" },
            { role: "assistant", content: "Ve a Perfil → Seguridad y pulsa «Cambiar contraseña»." }] },
          { messages: [{ role: "user", content: "No me llega la factura." }, { role: "assistant", content: "La tienes en Facturación; si no aparece, dime tu número de cliente." }] },
        ] };
    case "hf_dataset_preview": {
      const config = String(args?.config || "default");
      const labeled = String(args?.id).includes("Classification") || String(args?.id).includes("imdb");
      const split = String(args?.split || "train");
      return labeled
        ? { columns: ["text", "label"], config, split, splits: [{ config, split: "train" }], total: 11_514,
            rows: [{ text: "pon una alarma a las siete", label: "alarm_set" }, { text: "¿qué tiempo hará mañana?", label: "weather_query" }] }
        : { columns: ["instruction", "input", "output"], config, split, splits: [{ config, split: "train" }], total: 51_942,
            rows: [{ instruction: "Resume el texto", input: "El BOE publica hoy…", output: "Resumen: …" }] };
    }
    case "runpod_gpus":
      return [
        { id: "NVIDIA RTX A5000", name: "RTX A5000", memory_gb: 24, price_hour: 0.27, availability: "HIGH" },
        { id: "NVIDIA GeForce RTX 4090", name: "GeForce RTX 4090", memory_gb: 24, price_hour: 0.69, availability: "HIGH" },
        { id: "NVIDIA RTX PRO 4500 Blackwell", name: "RTX PRO 4500 Blackwell", memory_gb: 32, price_hour: 0.72, availability: "MEDIUM" },
        { id: "NVIDIA A100 80GB PCIe", name: "A100 80GB PCIe", memory_gb: 80, price_hour: 2.09, availability: "LOW" },
      ].map((g) => ({ location: null, reliability: null, cpus: null, ram_gb: null, download_mbps: null, offer_id: null, ...g }));
    case "vast_offers":
      return [
        { id: "RTX 3090", name: "RTX 3090", memory_gb: 24, price_hour: 0.22, availability: "HIGH", location: "Spain, ES", reliability: 0.991, cpus: 16, ram_gb: 64, download_mbps: 870, offer_id: 1201 },
        { id: "RTX 4090", name: "RTX 4090", memory_gb: 24, price_hour: 0.41, availability: "HIGH", location: "Germany, DE", reliability: 0.996, cpus: 24, ram_gb: 128, download_mbps: 1450, offer_id: 1202 },
      ];
    case "runpod_balance":
      return 18.4;
    case "vast_balance":
      return 6.2;
    case "cloud_public_key":
      return "ssh-ed25519 AAAAC3Nza… kervyn-easy-training";
    case "cloud_live":
      return [];
    case "job_list":
      return mockJobs;
    case "job_get": {
      const meta = mockJobs.find((j) => j.id === args?.id) ?? mockJobs[0];
      const job = { name: meta.name, task: meta.task, model: { id: meta.model, revision: null, trust_remote_code: false }, method: meta.method,
        data: { source: "local", train: "/datos/conversaciones.jsonl", eval: "", config: "", split: "train", eval_fraction: 0.05, format: "messages",
          columns: { messages: "messages" }, max_rows: null }, train: { epochs: 3, lr: 1e-4, batch_size: 4, grad_accum: 4, max_length: 2048 } };
      return { meta, job, events: meta.status === "running" ? mockEvents() : mockEvents().concat([{ t: 999, type: "done", final_loss: 0.214 }]), dir: "/jobs/" + meta.id };
    }
    case "job_create":
      return { ...mockJobs[0], id: "nuevo", status: "ready" };
    case "ssh_probe":
      return { ok: true, message: "Conectado", gpus: [{ vendor: "NVIDIA", name: "NVIDIA A100-SXM4-80GB", memory_gb: 80, driver: "550.54", cuda: "12.4", supported: true, note: null }],
        os: "Linux 6.8.0", python: "Python 3.12.3", disk: "/dev/nvme0n1 1.8T 410G 1.4T 23% /" };
    case "job_generate":
      return { text: "Ve a Perfil → Seguridad y pulsa «Cambiar contraseña». Te llegará un correo para confirmarlo." };
    default:
      return null;
  }
}
