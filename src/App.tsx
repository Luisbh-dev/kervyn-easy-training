import { useEffect, useRef, useState } from "react";
import { Activity, Home as HomeIcon, Plus, Server, Settings as SettingsIcon } from "lucide-react";
import { api, on, openExternal, requestAttention, setWindowTitle } from "./lib/api";
import { useT } from "./lib/i18n";
import { useStore } from "./lib/store";
import type { JobEvent, JobMeta, Page } from "./lib/types";
import { Logo, Spinner } from "./components/ui";
import { Home } from "./pages/Home";
import { NewJob } from "./pages/NewJob";
import { Runs } from "./pages/Runs";
import { RunDetail } from "./pages/RunDetail";
import { Settings } from "./pages/Settings";
import { Environments } from "./pages/Environments";

/** El Buy me a coffee de Kervyn (el mismo de kervyn.ai). */
const COFFEE_URL = "https://buymeacoffee.com/luisbh";

export function App() {
  const t = useT();
  const { page, go, theme, lang, mode, setMode, setSystem, setEngine, setEnvs } = useStore();
  const [active, setActive] = useState(0);
  const mainRef = useRef<HTMLElement>(null);
  const step = useStore((s) => s.step);
  const runId = useStore((s) => s.runId);
  const setupRunning = useStore((s) => s.setup.running);

  // al cambiar de página o de paso se empieza arriba: el que se desplaza es <main>
  useEffect(() => { mainRef.current?.scrollTo({ top: 0 }); }, [page, runId, step]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme === "auto" ? "" : theme;
    if (theme === "auto") delete document.documentElement.dataset.theme;
  }, [theme]);
  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  // el título de la ventana lleva el progreso del entrenamiento en marcha; al terminar, aviso en la barra de tareas
  useEffect(() => {
    const progress = new Map<string, number>();
    const last = new Map<string, JobMeta["status"]>();
    const title = () => {
      const values = [...progress.values()];
      setWindowTitle(values.length ? `${Math.floor(Math.min(...values) * 100)} % · Kervyn Easy Training` : "Kervyn Easy Training");
    };
    const a = on<{ id: string; event: JobEvent }>("job-event", ({ id, event }) => {
      const step = Number(event.step);
      const total = Number(event.total_steps);
      if (event.type === "progress" && total > 0 && Number.isFinite(step)) {
        progress.set(id, Math.min(1, step / total));
        title();
      }
    });
    const b = on<JobMeta>("job-meta", (meta) => {
      const before = last.get(meta.id);
      last.set(meta.id, meta.status);
      if (["running", "preparing", "provisioning"].includes(meta.status)) return;
      if (progress.delete(meta.id)) title();
      if (before && before !== meta.status && ["done", "error", "stopped"].includes(meta.status)) requestAttention();
    });
    // el registro de la preparación del motor vive en la tienda: no se pierde al cambiar de página
    const c = on<{ stage: string; line: string }>("engine-setup", ({ line }) => useStore.getState().setupLog(line));
    return () => { a.then((u) => u()); b.then((u) => u()); c.then((u) => u()); };
  }, []);

  useEffect(() => {
    api.systemInfo().then(setSystem).catch(() => setSystem(null));
    api.engineStatus().then(setEngine).catch(() => setEngine(null));
    api.envList().then(setEnvs).catch(() => setEnvs([]));
    const count = () => api.jobList().then((jobs) => setActive(jobs.filter((j) => ["running", "preparing", "provisioning"].includes(j.status)).length)).catch(() => undefined);
    count();
    const stop = on<JobMeta>("job-meta", () => count());
    return () => { stop.then((u) => u()); };
  }, [setSystem, setEngine, setEnvs]);

  const nav: { page: Page; label: string; icon: typeof HomeIcon; count?: number }[] = [
    { page: "home", label: t("nav.home"), icon: HomeIcon },
    { page: "new", label: t("nav.new"), icon: Plus },
    { page: "runs", label: t("nav.runs"), icon: Activity, count: active || undefined },
    { page: "envs", label: t("nav.envs"), icon: Server },
    { page: "settings", label: t("nav.settings"), icon: SettingsIcon },
  ];

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="wordmark" aria-label="Kervyn Easy Training">
          <Logo size={28} />
          <div>
            <div className="name">KERVYN</div>
            <div className="sub">{t("brand.sub")}</div>
          </div>
        </div>
        <nav className="nav" aria-label={t("nav.label")}>
          {nav.map((item) => {
            const isActive = page === item.page || (item.page === "runs" && page === "run");
            return (
              <button key={item.page} className={isActive ? "active" : ""} aria-current={isActive ? "page" : undefined} onClick={() => go(item.page)}>
                <item.icon size={16} />{item.label}{item.count ? <span className="count">{item.count}</span> : null}
                {item.page === "home" && setupRunning && (
                  <span style={{ marginLeft: "auto", display: "inline-flex" }} title={t("home.engineRunning")}><Spinner size={13} /></span>
                )}
              </button>
            );
          })}
        </nav>
        <div className="mode-switch" role="radiogroup" aria-label={t("mode.label")}>
          <span className="label-mono">{t("mode.label")}</span>
          <div className="options">
            {(["simple", "advanced"] as const).map((m) => (
              <button key={m} type="button" role="radio" aria-checked={mode === m} className={mode === m ? "on" : ""} onClick={() => setMode(m)}
                title={t(m === "simple" ? "mode.simpleHelp" : "mode.advancedHelp")}>
                {t(m === "simple" ? "mode.simple" : "mode.advanced")}
              </button>
            ))}
          </div>
          <span className="help">{t(mode === "simple" ? "mode.simpleHelp" : "mode.advancedHelp")}</span>
        </div>
        <div className="foot">
          {t("foot.text")}
          <button type="button" className="btn small btn-coffee" title={t("foot.coffeeHelp")} onClick={() => openExternal(COFFEE_URL)}>
            <svg className="cup" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
              <path className="steam" d="M8.5 2.2c-.9 1.1.9 2.1 0 3.3" />
              <path className="steam steam-2" d="M12.5 2.2c-.9 1.1.9 2.1 0 3.3" />
              <path d="M4 8.5h12.5v5.5a5 5 0 0 1-5 5h-2.5a5 5 0 0 1-5-5Z" />
              <path d="M16.5 10.5h1.2a2.6 2.6 0 0 1 0 5.2h-1.6" />
              <path d="M3 21.5h14.5" />
            </svg>
            <span>Buy me a coffee</span>
          </button>
          <div className="sign">{t("foot.signFrom")} <span className="heart" role="img" aria-label={t("foot.love")}>❤</span> {t("foot.signAnd")} <span className="coffee" role="img" aria-label={t("foot.coffee")}>☕</span></div>
          <div className="mono" style={{ marginTop: 6 }}>v{__APP_VERSION__}</div>
        </div>
      </aside>
      <main className="main" ref={mainRef}>
        {page === "home" && <Home />}
        {page === "new" && <NewJob />}
        {page === "runs" && <Runs />}
        {page === "run" && <RunDetail />}
        {page === "envs" && <Environments />}
        {page === "settings" && <Settings />}
      </main>
    </div>
  );
}
