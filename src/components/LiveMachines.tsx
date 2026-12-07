import { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { api, isFollowed, on } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import * as f from "../lib/format";
import type { JobMeta } from "../lib/types";
import { ConfirmButton, Notice, Spinner } from "./ui";

/** Estados de un trabajo que está entrenando (o arrancando) ahora mismo. */
const BUSY = ["running", "preparing", "provisioning"];

type Live = Awaited<ReturnType<typeof api.cloudLive>>[number];

/** Máquinas alquiladas: las de un entrenamiento en marcha (aviso tranquilo, solo para verlo) y las que sobran
 *  (se cobran mientras existan: seguirlas o borrarlas, con confirmación). */
export function LiveMachines() {
  const t = useT();
  const openRun = useStore((s) => s.openRun);
  const [live, setLive] = useState<Live[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refresh = () => api.cloudLive().then(setLive).catch(() => setLive([]));
  useEffect(() => {
    refresh();
    // el aviso se actualiza solo cuando cambia el estado de un trabajo
    const stop = on<JobMeta>("job-meta", () => { refresh(); });
    return () => { stop.then((u) => u()); };
  }, []);

  // «isFollowed» cubre lo lanzado o reenganchado desde esta ventana; tras reiniciar la aplicación está vacío y las máquinas
  // que quedaron en marcha salen como sobrantes
  const active = live.filter((m) => isFollowed(m.id) && BUSY.includes(m.status));
  const loose = live.filter((m) => !active.includes(m));

  const remove = (m: Live) => {
    setBusy(m.id);
    setError(null);
    api.cloudDelete(m.id)
      .then((ok) => {
        if (!ok) setError(t("home.deleteUnconfirmed", { p: f.provider(m.cloud?.provider) }));
        return refresh();
      })
      .catch((e) => setError(String(e)))
      .finally(() => setBusy(null));
  };

  if (!live.length) return null;
  return (
    <div className="stack tight">
      {active.length > 0 && (
        <Notice tone="info">
          <div className="stack tight">
            {active.map((m) => (
              <div className="row" key={m.id}>
                <span className="small grow">{t("home.liveActive", { name: m.name, p: f.provider(m.cloud?.provider), gpu: m.cloud?.gpu ?? "", price: f.money(m.cloud?.price_hour) })}</span>
                <button className="btn small" onClick={() => openRun(m.id)}>{t("home.view")}</button>
              </div>
            ))}
          </div>
        </Notice>
      )}
      {loose.length > 0 && (
        <Notice tone="warn">
          <div className="stack tight">
            <strong>{t("home.live")}</strong>
            <span className="small">{t("home.liveHelp")}</span>
            {loose.map((m) => (
              <div className="row" key={m.id}>
                <span className="mono small grow">{m.name} · {f.provider(m.cloud?.provider)} · {m.cloud?.gpu} · {f.money(m.cloud?.price_hour)}/h</span>
                <button className="btn small" disabled={busy === m.id}
                  onClick={() => { setBusy(m.id); setError(null); api.jobReattach(m.id).then(() => openRun(m.id)).catch((e) => setError(String(e))).finally(() => setBusy(null)); }}>
                  {t("home.follow")}
                </button>
                <ConfirmButton className="btn small danger" disabled={busy === m.id} confirm={<><Trash2 size={14} />{t("home.deleteConfirm")}</>} onConfirm={() => remove(m)}>
                  {busy === m.id ? <Spinner size={14} /> : <Trash2 size={14} />}{t("home.deleteMachine")}
                </ConfirmButton>
              </div>
            ))}
            {error && <span className="small" role="alert">{error}</span>}
          </div>
        </Notice>
      )}
    </div>
  );
}
