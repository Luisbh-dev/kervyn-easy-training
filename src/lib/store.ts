// Estado de la interfaz: página, borrador del ajuste en curso, máquina detectada y preferencias.

import { create } from "zustand";
import { newDraft } from "./presets";
import type { Draft, EngineStatus, ModelDetail, Page, SystemInfo } from "./types";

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
  draft: Draft;
  model: ModelDetail | null;
  rows: number | null;
  system: SystemInfo | null;
  engine: EngineStatus | null;
  go: (page: Page) => void;
  openRun: (id: string) => void;
  setStep: (step: number) => void;
  edit: (change: (draft: Draft) => Draft) => void;
  resetDraft: () => void;
  setModel: (model: ModelDetail | null) => void;
  setRows: (rows: number | null) => void;
  setSystem: (system: SystemInfo | null) => void;
  setEngine: (engine: EngineStatus | null) => void;
  setLang: (lang: Lang) => void;
  setTheme: (theme: Theme) => void;
}

export const useStore = create<State>((set) => ({
  page: "home",
  runId: null,
  step: 0,
  lang: saved<Lang>("ket.lang", "es"),
  theme: saved<Theme>("ket.theme", "auto"),
  draft: newDraft(),
  model: null,
  rows: null,
  system: null,
  engine: null,
  go: (page) => set({ page }),
  openRun: (id) => set({ page: "run", runId: id }),
  setStep: (step) => set({ step }),
  edit: (change) => set((state) => ({ draft: change(state.draft) })),
  resetDraft: () => set({ draft: newDraft(), model: null, rows: null, step: 0 }),
  setModel: (model) => set({ model }),
  setRows: (rows) => set({ rows }),
  setSystem: (system) => set({ system }),
  setEngine: (engine) => set({ engine }),
  setLang: (lang) => {
    save("ket.lang", lang);
    set({ lang });
  },
  setTheme: (theme) => {
    save("ket.theme", theme);
    set({ theme });
  },
}));
