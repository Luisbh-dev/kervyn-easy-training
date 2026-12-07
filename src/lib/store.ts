// Estado de la interfaz: página, borrador del ajuste en curso, máquina detectada, entornos guardados y preferencias.

import { create } from "zustand";
import { api } from "./api";
import { newDraft, targetFor, type Preset } from "./presets";
import type { PartSample } from "./parts";
import type { DataStats, Draft, EngineStatus, Mode, ModelDetail, Page, SshEnv, SystemInfo } from "./types";

type Lang = "es" | "en";
type Theme = "auto" | "light" | "dark";

function saved<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(key) as T) || fallback;
  } catch {
    return fallback;
  }
}

function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* sin almacenamiento: se queda en memoria */
  }
}

interface State {
  page: Page;
  runId: string | null;
  step: number;
  lang: Lang;
  theme: Theme;
  /** Sencillo: lo justo para entrenar bien sin saber de hiperparámetros. Avanzado: todos los ajustes. */
  mode: Mode;
  draft: Draft;
  preset: Preset;
  model: ModelDetail | null;
  rows: number | null;
  /** Revisión del fichero de datos local elegido (null: sin revisar, o datos del Hub). */
  stats: DataStats | null;
  /** Columnas y primera fila de la vista previa de cada parte (por su clave, `partKey`): de ahí sale si las partes se pueden juntar. */
  partSamples: Record<string, PartSample>;
  setPartSample: (path: string, sample: PartSample | null) => void;
  system: SystemInfo | null;
  engine: EngineStatus | null;
  /** Preparación del motor en esta máquina (tarda minutos): sigue aunque se cambie de pantalla. */
  setup: { running: boolean; log: string[]; error: string | null };
  /** Una línea más del registro de la preparación (evento «engine-setup», lo escucha App). */
  setupLog: (line: string) => void;
  /** Prepara (o repara) el motor; si ya está en marcha, no hace nada. */
  setupEngine: () => Promise<void>;
  /** Servidores SSH guardados en «Entornos». */
  envs: SshEnv[];
  /** Entorno con el que empieza cada ajuste nuevo: `local`, `runpod`, `vast` o `ssh:<id>`. */
  defaultEnv: string;
  /** Servidor de GitLab (vacío = gitlab.com). El token de GitLab solo se manda a ese servidor. */
  gitlabHost: string;
  setGitlabHost: (host: string) => void;
  go: (page: Page) => void;
  openRun: (id: string) => void;
  setStep: (step: number) => void;
  edit: (change: (draft: Draft) => Draft) => void;
  /** Cambia cada vez que se descarta o se carga otro borrador: lo que se pidió antes de eso ya no es de este borrador. */
  draftSeq: number;
  /** El borrador tal cual se lanzó (null = ninguno). Si sigue igual, no es un ajuste a medias: Inicio no ofrece «seguir con el
   *  ajuste» y «Entrenar aquí» empieza otro. Cualquier cambio posterior crea otro objeto y vuelve a contar como empezado. */
  launched: Draft | null;
  /** Marca el borrador actual como lanzado (lo llama NewJob tras un `jobStart` correcto). */
  markLaunched: () => void;
  /** ¿Hay un ajuste empezado y sin lanzar (con modelo o datos)? */
  draftStarted: () => boolean;
  resetDraft: () => void;
  setPreset: (preset: Preset) => void;
  setModel: (model: ModelDetail | null) => void;
  setRows: (rows: number | null) => void;
  setStats: (stats: DataStats | null) => void;
  /** Abre en el asistente un borrador ya hecho (p. ej. el de una ejecución anterior), en el paso `step`. */
  loadDraft: (draft: Draft, step: number) => void;
  setSystem: (system: SystemInfo | null) => void;
  setEngine: (engine: EngineStatus | null) => void;
  setEnvs: (envs: SshEnv[]) => void;
  setDefaultEnv: (env: string) => void;
  setLang: (lang: Lang) => void;
  setTheme: (theme: Theme) => void;
  setMode: (mode: Mode) => void;
}

export const useStore = create<State>((set, get) => ({
  page: "home",
  runId: null,
  step: 0,
  lang: saved<Lang>("ket.lang", "es"),
  theme: saved<Theme>("ket.theme", "auto"),
  mode: saved<Mode>("ket.mode", "simple"),
  draft: newDraft(),
  preset: "balanced",
  model: null,
  rows: null,
  stats: null,
  partSamples: {},
  draftSeq: 0,
  launched: null,
  markLaunched: () => set((state) => ({ launched: state.draft })),
  draftStarted: () => {
    const { draft, launched } = get();
    return draft !== launched && !!(draft.model.id || draft.data.train);
  },
  setPartSample: (path, sample) => set((state) => {
    if (!sample) { const { [path]: _gone, ...rest } = state.partSamples; return { partSamples: rest }; }
    return { partSamples: { ...state.partSamples, [path]: sample } };
  }),
  system: null,
  engine: null,
  setup: { running: false, log: [], error: null },
  // solo mientras la preparación la pidió el usuario: la puesta al día automática del núcleo (antes de entrenar) no enseña consola
  setupLog: (line) => set((state) => state.setup.running ? { setup: { ...state.setup, log: [...state.setup.log.slice(-300), line] } } : state),
  setupEngine: async () => {
    if (get().setup.running) return;
    set({ setup: { running: true, log: [], error: null } });
    try {
      const status = await api.engineSetup();
      if (status) set({ engine: status }); // fuera de Tauri no hay respuesta: se queda como estaba
    } catch (e) {
      set((state) => ({ setup: { ...state.setup, error: String(e) } }));
    } finally {
      set((state) => ({ setup: { ...state.setup, running: false } }));
    }
  },
  envs: [],
  defaultEnv: saved<string>("ket.defaultEnv", "local"),
  gitlabHost: saved<string>("ket.gitlabHost", ""),
  setGitlabHost: (host) => {
    save("ket.gitlabHost", host.trim());
    set({ gitlabHost: host.trim() });
  },
  go: (page) => set({ page }),
  openRun: (id) => set({ page: "run", runId: id }),
  setStep: (step) => set({ step }),
  edit: (change) => set((state) => ({ draft: change(state.draft) })),
  resetDraft: () => set((state) => ({ draftSeq: state.draftSeq + 1, draft: newDraft(targetFor(get().defaultEnv, get().envs)), model: null, rows: null, stats: null, partSamples: {}, step: 0, preset: "balanced" })),
  loadDraft: (draft, step) => set((state) => ({ draftSeq: state.draftSeq + 1, draft, step, model: null, rows: null, stats: null, partSamples: {}, preset: "balanced", page: "new" })),
  setPreset: (preset) => set({ preset }),
  setModel: (model) => set({ model }),
  setRows: (rows) => set({ rows }),
  setStats: (stats) => set({ stats }),
  setSystem: (system) => set({ system }),
  setEngine: (engine) => set({ engine }),
  setEnvs: (envs) => set((state) => {
    // el borrador que apunta a un servidor guardado se queda con sus datos al día (o vuelve a esta máquina si se borró)
    const target = state.draft.target;
    if (target.kind !== "ssh" || !target.env_id) return { envs };
    const server = envs.find((e) => e.id === target.env_id);
    return { envs, draft: { ...state.draft, target: server ? targetFor(`ssh:${server.id}`, envs) : { kind: "local" } } };
  }),
  setDefaultEnv: (env) => {
    save("ket.defaultEnv", env);
    set((state) => {
      // si el borrador está sin empezar, empieza ya en el entorno elegido
      const fresh = !state.draft.model.id && !state.draft.data.train;
      return fresh ? { defaultEnv: env, draft: { ...state.draft, target: targetFor(env, state.envs) } } : { defaultEnv: env };
    });
  },
  setLang: (lang) => {
    save("ket.lang", lang);
    set({ lang });
  },
  setTheme: (theme) => {
    save("ket.theme", theme);
    set({ theme });
  },
  setMode: (mode) => {
    save("ket.mode", mode);
    set({ mode });
  },
}));
