import { useEffect, useState } from "react";
import { Activity, Home as HomeIcon, Plus, Settings as SettingsIcon } from "lucide-react";
import { api, on } from "./lib/api";
import { useT } from "./lib/i18n";
import { useStore } from "./lib/store";
import type { JobMeta, Page } from "./lib/types";
import { Logo } from "./components/ui";
import { Home } from "./pages/Home";
import { NewJob } from "./pages/NewJob";
import { Runs } from "./pages/Runs";
import { RunDetail } from "./pages/RunDetail";
import { Settings } from "./pages/Settings";

export function App() {
  const t = useT();
  const { page, go, theme, lang, setSystem, setEngine } = useStore();
  const [active, setActive] = useState(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme === "auto" ? "" : theme;
    if (theme === "auto") delete document.documentElement.dataset.theme;
  }, [theme]);
  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  useEffect(() => {
    api.systemInfo().then(setSystem).catch(() => setSystem(null));
    api.engineStatus().then(setEngine).catch(() => setEngine(null));
    const count = () => api.jobList().then((jobs) => setActive(jobs.filter((j) => ["running", "preparing", "provisioning"].includes(j.status)).length)).catch(() => undefined);
    count();
    const stop = on<JobMeta>("job-meta", () => count());
    return () => { stop.then((u) => u()); };
  }, [setSystem, setEngine]);

  const nav: { page: Page; label: string; icon: typeof HomeIcon; count?: number }[] = [
    { page: "home", label: t("nav.home"), icon: HomeIcon },
    { page: "new", label: t("nav.new"), icon: Plus },
    { page: "runs", label: t("nav.runs"), icon: Activity, count: active || undefined },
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
        <nav className="nav">
          {nav.map((item) => (
            <button key={item.page} className={page === item.page || (item.page === "runs" && page === "run") ? "active" : ""} onClick={() => go(item.page)}>
              <item.icon size={16} />{item.label}{item.count ? <span className="count">{item.count}</span> : null}
            </button>
          ))}
        </nav>
        <div className="foot">{t("foot.text")}<div className="mono" style={{ marginTop: 6 }}>v0.1.0</div></div>
      </aside>
      <main className="main">
        {page === "home" && <Home />}
        {page === "new" && <NewJob />}
        {page === "runs" && <Runs />}
        {page === "run" && <RunDetail />}
        {page === "settings" && <Settings />}
      </main>
    </div>
  );
}
