import { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import * as f from "../lib/format";
import { Notice } from "./ui";

/** Aviso con las máquinas alquiladas que siguen en marcha (se cobran mientras existan): seguirlas o borrarlas. */
export function LiveMachines() {
  const t = useT();
  const openRun = useStore((s) => s.openRun);
  const [live, setLive] = useState<Awaited<ReturnType<typeof api.cloudLive>>>([]);
  const refresh = () => api.cloudLive().then(setLive).catch(() => setLive([]));
  useEffect(() => { refresh(); }, []);
  if (!live.length) return null;
  return (
    <Notice tone="warn">
      <div className="stack tight">
        <strong>{t("home.live")}</strong>
        <span className="small">{t("home.liveHelp")}</span>
        {live.map((m) => (
          <div className="row" key={m.id}>
            <span className="mono small grow">{m.name} · {m.cloud?.provider} · {m.cloud?.gpu} · {f.money(m.cloud?.price_hour)}/h</span>
            <button className="btn small" onClick={() => api.jobReattach(m.id).then(() => openRun(m.id))}>{t("home.follow")}</button>
            <button className="btn small danger" onClick={() => api.cloudDelete(m.id).then(refresh)}>
              <Trash2 size={14} />{t("home.deleteMachine")}
            </button>
          </div>
        ))}
      </div>
    </Notice>
  );
}
