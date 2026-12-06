import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, CopyPlus, ExternalLink, FolderOpen, Image as ImageIcon, Link2, MessageSquare, OctagonX, Square, Trash2 } from "lucide-react";
import { api, on, openExternal, openFolder, pickImage } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import * as f from "../lib/format";
import { completeDraft } from "../lib/presets";
import { dataParts, loadPartPreview, partKey, partRows } from "../lib/parts";
import type { Draft, JobEvent, JobMeta, Target } from "../lib/types";
import { LineChart } from "../components/LineChart";
import { Badge, Leader, Meter, Notice, Panel, Segmented, Spinner, Stat } from "../components/ui";
import { StatusBadge, whereLabel } from "./Runs";

/** «nombre» → «nombre-2», «nombre-2» → «nombre-3». */
export function nextName(name: string): string {
  const match = name.match(/^(.*)-(\d+)$/);
  return match ? `${match[1]}-${Number(match[2]) + 1}` : `${name}-2`;
}

/** Abre la configuración de una ejecución en el asistente, en «Revisar», para cambiarla y lanzarla otra vez. */
async function reuse(meta: JobMeta) {
  const { job } = await api.jobGet(meta.id);
  const { id: _id, ...saved } = (job ?? {}) as Partial<Draft> & { id?: string };
  const draft = completeDraft({ ...saved, name: nextName(meta.name) }, meta.target as Target);
  const store = useStore.getState();
  store.loadDraft(draft, 4);
  // lo que llegue tarde y ya no sea de este borrador (se descartó o se abrió otro) se tira
  const seq = useStore.getState().draftSeq;
  const same = () => useStore.getState().draftSeq === seq;
  api.hfModel(draft.model.id).then((m) => { if (same()) store.setModel(m); }).catch(() => undefined);
  const parts = dataParts(draft.data);
  if (parts.length) {
    // las filas son la suma de las partes, cada una con su tope (si alguna no se puede leer o no se sabe, se queda sin estimar)
    // cada parte se lee por separado: una que falte no impide guardar la muestra de las demás (de ahí sale si se pueden juntar)
    // con el tope de filas de cada parte: si se quita («Usar todas») mientras tanto, las filas de aquí ya no valen
    const signature = (list: typeof parts) => list.map((p) => `${partKey(p)}#${p.max_rows ?? ""}`).join("\n");
    Promise.allSettled(parts.map((p) => loadPartPreview(p, draft.task))).then((results) => {
      const now = useStore.getState();
      // si mientras tanto se descartó o se abrió otra configuración, o cambiaron las partes, el resultado se tira
      if (!same() || signature(dataParts(now.draft.data)) !== signature(parts)) return;
      results.forEach((r, i) => { if (r.status === "fulfilled") now.setPartSample(partKey(parts[i]), { columns: r.value.columns, rows: r.value.rows, kind: r.value.kind }); });
      const totals = results.map((r, i) => (r.status === "fulfilled" ? partRows(parts[i], r.value.total) : null));
      now.setRows(totals.every((n) => n != null) ? (totals as number[]).reduce((n, m) => n + m, 0) : null);
    });
    // la revisión es de lo que no es del Hub
    const local = parts.filter((p) => p.source !== "hub");
    const checked = (list: typeof parts) => list.filter((p) => p.source !== "hub").map((p) => `${p.train}|${p.extensions.join(",")}`).join("\n");
    // la revisión solo vale si siguen siendo los mismos ficheros (si se quitó uno mientras tanto, ya hay otra en marcha)
    if (local.length) api.dataStats(local.map((p) => ({ path: p.train, extensions: p.extensions })), draft.task, draft.data.columns)
      .then((r) => { if (same() && checked(dataParts(useStore.getState().draft.data)) === checked(parts)) store.setStats(r); }).catch(() => undefined);
  }
}

export function RunDetail() {
  const t = useT();
  const { runId, go } = useStore();
  const [meta, setMeta] = useState<JobMeta | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [dir, setDir] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!runId) return;
    api.jobGet(runId).then((r) => { setMeta(r.meta); setEvents(r.events); setDir(r.dir); }).catch((e) => setError(String(e)));
    const a = on<{ id: string; event: JobEvent }>("job-event", ({ id, event }) => { if (id === runId) setEvents((prev) => [...prev, event]); });
    const b = on<JobMeta>("job-meta", (m) => { if (m.id === runId) setMeta(m); });
    return () => { a.then((u) => u()); b.then((u) => u()); };
  }, [runId]);

  const view = useMemo(() => summarise(events), [events]);
  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight); }, [view.log.length]);

  if (!meta) return <div className="page">{error ? <Notice tone="danger">{error}</Notice> : <Spinner />}</div>;
  const busyStatus = meta.status === "running" || meta.status === "preparing" || meta.status === "provisioning";
  const cloud = meta.cloud;
  const spent = cloud ? (f.elapsedSince(cloud.created, cloud.deleted ? meta.finished : null) ?? 0) / 3600 * cloud.price_hour : null;
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try { await fn(); } catch (e) { setError(String(e)); } finally { setBusy(false); }
  };

  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight">
          <button className="btn ghost small" style={{ alignSelf: "flex-start", marginLeft: -10 }} onClick={() => go("runs")}><ArrowLeft size={14} />{t("nav.runs")}</button>
          <div className="row"><h1>{meta.name}</h1><StatusBadge status={meta.status} /></div>
          <span className="muted mono small">{meta.model} · {t(`task.${meta.task}` as const)} · {t(`method.${meta.method}` as const)} · {whereLabel(meta)}</span>
        </div>
        <div className="row">
          {busyStatus && <button className="btn" disabled={busy} onClick={() => act(() => api.jobStop(meta.id))}><Square size={14} />{t("run.stop")}</button>}
          {busyStatus && <button className="btn danger" disabled={busy} onClick={() => act(() => api.jobStop(meta.id, true))}><OctagonX size={14} />{t("run.kill")}</button>}
          {!busyStatus && meta.target.kind !== "local" && meta.status !== "done" && meta.remote_dir && (
            <button className="btn" disabled={busy} onClick={() => act(() => api.jobReattach(meta.id))}><Link2 size={14} />{t("run.follow")}</button>
          )}
          <button className="btn" disabled={busy} title={t("run.reuseHelp")} onClick={() => act(() => reuse(meta))}><CopyPlus size={14} />{t("run.reuse")}</button>
          {!busyStatus && <button className="btn" disabled={busy} onClick={() => act(() => api.jobStart(meta.id))}>{t("run.restart")}</button>}
          {dir && <button className="btn" onClick={() => openFolder(dir)}><FolderOpen size={14} />{t("run.folder")}</button>}
          {!busyStatus && <button className="btn ghost danger" disabled={busy || (!!cloud && !cloud.deleted)} onClick={() => act(async () => { await api.jobDelete(meta.id); go("runs"); })}><Trash2 size={14} /></button>}
        </div>
      </div>

      {error && <Notice tone="danger">{error}</Notice>}
      {meta.error && <Notice tone="danger"><span style={{ whiteSpace: "pre-wrap" }}>{meta.error}</span></Notice>}
      {cloud && !cloud.deleted && !busyStatus && (
        <Notice tone="warn">
          <div className="row between wrap">
            <span>{t("home.live")} · {cloud.provider} · {cloud.gpu} · {f.money(cloud.price_hour)}/h</span>
            <button className="btn small danger" onClick={() => act(() => api.cloudDelete(meta.id))}><Trash2 size={13} />{t("home.deleteMachine")}</button>
          </div>
        </Notice>
      )}

      <Panel>
        <div className="stack">
          <div className="row between">
            <span className="label">{view.stage ? stageLabel(view.stage) : t("runs.status." + meta.status as never)}</span>
            <span className="mono small">{view.step != null ? `${view.step.toLocaleString()} / ${view.total?.toLocaleString() ?? "?"}` : ""}</span>
          </div>
          <Meter value={view.total ? (view.step ?? 0) / view.total : meta.status === "done" ? 1 : 0} tone={meta.status === "done" ? "ok" : meta.status === "error" ? "danger" : ""} />
          <div className="figs">
            <Stat label={t("run.loss")} value={f.num(view.loss, 4)} detail={view.evalLoss != null ? `${t("run.evalLoss")}: ${f.num(view.evalLoss, 4)}` : undefined} />
            <Stat label={t("run.eta")} value={busyStatus ? f.duration(view.eta) : "—"} detail={view.speed ? `${f.num(view.speed, 1)} ${t("run.speed").toLowerCase()}` : undefined} />
            <Stat label={t("run.gpuMem")} value={view.gpuMem != null ? f.gb(view.gpuMem) : "—"} detail={view.model ? `${f.params(view.model.trainable_params as number)} / ${f.params(view.model.params as number)}` : undefined} />
            <Stat label={t("run.cost")} value={cloud ? f.money(spent) : "0 $"} detail={cloud ? `${f.money(cloud.price_hour)}/h · ${cloud.deleted ? "máquina borrada" : "máquina activa"}` : t("compute.local")} />
          </div>
        </div>
      </Panel>

      <div className="grid two">
        <Panel title={t("run.loss")}>
          {view.losses.length === 0 ? <div className="empty small">{busyStatus ? t("run.waiting") : "—"}</div> : (
            <LineChart ariaLabel={t("run.loss")} xLabel={t("run.step")} xMax={view.total ?? undefined} format={(v) => f.num(v, 3)}
              series={[{ name: t("run.train"), color: "var(--chart-1)", points: view.losses },
                ...(view.evals.length ? [{ name: t("run.evalLoss"), color: "var(--chart-2)", points: view.evals, dots: true }] : [])]} />
          )}
        </Panel>
        <Panel title={t("run.lr")}>
          {view.lrs.length === 0 ? <div className="empty small">—</div> : (
            <LineChart ariaLabel={t("run.lr")} xLabel={t("run.step")} xMax={view.total ?? undefined} format={(v) => f.sci(v)}
              series={[{ name: t("run.lr"), color: "var(--chart-1)", points: view.lrs }]} />
          )}
        </Panel>
      </div>

      <div className="grid two">
        <Panel title={t("run.result")}>
          <div className="leaders">
            {view.data && <Leader k={t("wiz.data")} v={`${(view.data.rows_train as number)?.toLocaleString()} + ${(view.data.rows_eval as number ?? 0).toLocaleString()} · ${view.data.format ?? ""}`} />}
            {Array.isArray(view.data?.parts) && (view.data.parts as { name: string; rows: number; format?: string }[]).length > 1 && (
              <div className="stack tight">
                <span className="label">{t("parts.eventTitle")}</span>
                {(view.data.parts as { name: string; rows: number; format?: string }[]).map((p, i) => (
                  <span key={i} className="small mono">{p.name} · {t("git.examples", { n: (p.rows ?? 0).toLocaleString() })}</span>
                ))}
              </div>
            )}
            {view.data?.tokens_mean != null && <Leader k="tokens" v={`media ${f.num(view.data.tokens_mean as number, 0)} · p95 ${view.data.tokens_p95}`} />}
            {view.model && <Leader k="dispositivo" v={`${view.model.device} · ${view.model.precision}`} />}
            {typeof meta.summary?.cer === "number" && (
              <Leader k={t("run.cer")} v={typeof meta.summary.cer_before === "number"
                ? `${f.num(meta.summary.cer * 100, 2)} % · ${t("run.cerBefore", { p: `${f.num(meta.summary.cer_before * 100, 2)} %` })}`
                : `${f.num(meta.summary.cer * 100, 2)} %`} />
            )}
            {meta.summary && <Leader k={t("run.loss")} v={f.num(meta.summary.final_loss as number, 4)} />}
            {meta.summary?.eval_loss != null && <Leader k={t("run.evalLoss")} v={f.num(meta.summary.eval_loss as number, 4)} />}
            {meta.summary?.accuracy != null && <Leader k="accuracy" v={`${f.num((meta.summary.accuracy as number) * 100, 1)} %`} />}
            {meta.summary && <Leader k="tiempo" v={f.duration(meta.summary.train_runtime_s as number)} />}
            {meta.summary && <Leader k="salida" v={`${dir}/output/${meta.summary.kind === "adapter" ? "adapter" : "model"}`} title={String(meta.summary.path ?? "")} />}
            {typeof meta.summary?.merged_path === "string" && <Leader k="modelo unido" v={`${dir}/output/merged`} />}
          </div>
          {typeof meta.summary?.hub_url === "string" && (
            <button className="btn small" style={{ marginTop: 12 }} onClick={() => openExternal(meta.summary!.hub_url as string)}><ExternalLink size={13} />Hugging Face</button>
          )}
          {!meta.summary && <span className="small muted">—</span>}
        </Panel>
        <Panel title={t("run.log")}>
          <div className="console" ref={logRef}>
            {view.log.map((line, i) => <div key={i} className={line.level}><span className="t">{line.time}</span>{line.text}</div>)}
          </div>
        </Panel>
      </div>

      {meta.status === "done" && (meta.task === "sft" || meta.task === "cpt") && (meta.target.kind === "local" || meta.downloaded) && <Playground id={meta.id} />}
      {meta.status === "done" && meta.task === "ocr" && (meta.target.kind === "local" || meta.downloaded) && <OcrPlayground id={meta.id} kervyn={meta.summary?.family === "kervyn-ocr"} />}
    </div>
  );
}

function Playground({ id }: { id: string }) {
  const t = useT();
  const engine = useStore((s) => s.engine);
  const [prompt, setPrompt] = useState("");
  const [before, setBefore] = useState<string | null>(null);
  const [after, setAfter] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ask = async () => {
    setBusy(true);
    setError(null);
    setBefore(null);
    setAfter(null);
    try {
      const [a, b] = await Promise.all([api.jobGenerate(id, prompt, false), api.jobGenerate(id, prompt, true)]);
      setBefore(a.text);
      setAfter(b.text);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel title={t("run.try")}>
      <div className="stack">
        {!engine?.ready && <Notice tone="warn">{t("home.engineHelp")}</Notice>}
        <textarea className="input" value={prompt} placeholder={t("run.prompt")} onChange={(e) => setPrompt(e.target.value)} />
        <div className="row"><button className="btn primary" disabled={!prompt.trim() || busy || !engine?.ready} onClick={ask}>{busy ? <Spinner /> : <MessageSquare size={15} />}{t("run.ask")}</button></div>
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {(before != null || after != null) && (
          <div className="grid two">
            <div className="stack tight"><Badge>{t("run.before")}</Badge><div className="console">{before}</div></div>
            <div className="stack tight"><Badge tone="ink">{t("run.after")}</Badge><div className="console">{after}</div></div>
          </div>
        )}
      </div>
    </Panel>
  );
}

/** Prueba de un modelo de OCR: lee una imagen con el modelo base y con el entrenado, lado a lado. */
function OcrPlayground({ id, kervyn }: { id: string; kervyn: boolean }) {
  const t = useT();
  const engine = useStore((s) => s.engine);
  const [path, setPath] = useState<string | null>(null);
  const [mode, setMode] = useState<"page" | "block">("page");
  const [task, setTask] = useState<"text" | "table" | "formula">("text");
  const [before, setBefore] = useState<string | null>(null);
  const [after, setAfter] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pick = async () => {
    const chosen = await pickImage().catch(() => null);
    if (chosen) setPath(chosen);
  };
  const read = async () => {
    if (!path) return;
    setBusy(true);
    setError(null);
    setBefore(null);
    setAfter(null);
    try {
      const [a, b] = await Promise.all([api.jobOcr(id, path, false, mode, task), api.jobOcr(id, path, true, mode, task)]);
      setBefore(a.text);
      setAfter(b.text);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel title={t("run.ocrTry")}>
      <div className="stack">
        {!engine?.ready && <Notice tone="warn">{t("home.engineHelp")}</Notice>}
        <div className="row wrap">
          <button className="btn" onClick={pick}><ImageIcon size={15} />{t("run.ocrPick")}</button>
          {path && <span className="mono small">{f.basename(path)}</span>}
        </div>
        {kervyn && (
          <div className="stack tight">
            <Segmented value={mode} onChange={setMode} options={[{ value: "page", label: t("run.ocrPage") }, { value: "block", label: t("run.ocrBlock") }]} />
            {mode === "block" && (
              <Segmented value={task} onChange={setTask}
                options={[{ value: "text", label: t("run.ocrTaskText") }, { value: "table", label: t("run.ocrTaskTable") }, { value: "formula", label: t("run.ocrTaskFormula") }]} />
            )}
            <span className="small muted">{t("run.ocrModeHelp")}</span>
            <span className="small muted">{t("run.ocrSlow")}</span>
          </div>
        )}
        <div className="row"><button className="btn primary" disabled={!path || busy || !engine?.ready} onClick={read}>{busy ? <Spinner /> : <MessageSquare size={15} />}{t("run.ocrRead")}</button></div>
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {(before != null || after != null) && (
          <div className="grid two">
            <div className="stack tight"><Badge>{t("run.before")}</Badge><div className="console" style={{ whiteSpace: "pre-wrap" }}>{before}</div></div>
            <div className="stack tight"><Badge tone="ink">{t("run.after")}</Badge><div className="console" style={{ whiteSpace: "pre-wrap" }}>{after}</div></div>
          </div>
        )}
      </div>
    </Panel>
  );
}

const STAGES: Record<string, string> = {
  installing: "Preparando el entorno", uploading: "Subiendo el trabajo", loading_data: "Cargando los datos", loading_model: "Cargando el modelo",
  training: "Entrenando", saving: "Guardando", merging: "Uniendo el adaptador", pushing: "Publicando en Hugging Face", downloading: "Bajando el resultado", measuring: "Midiendo el error (CER)",
};

function stageLabel(stage: string) {
  return STAGES[stage] ?? stage;
}

function summarise(events: JobEvent[]) {
  const losses: { x: number; y: number }[] = [];
  const evals: { x: number; y: number }[] = [];
  const lrs: { x: number; y: number }[] = [];
  const log: { time: string; text: string; level: string }[] = [];
  let step: number | null = null;
  let total: number | null = null;
  let loss: number | null = null;
  let evalLoss: number | null = null;
  let eta: number | null = null;
  let speed: number | null = null;
  let gpuMem: number | null = null;
  let stage: string | null = null;
  let model: Record<string, unknown> | null = null;
  let data: Record<string, unknown> | null = null;
  for (const e of events) {
    const time = new Date(e.t * 1000).toLocaleTimeString();
    switch (e.type) {
      case "progress": {
        step = e.step as number;
        total = (e.total_steps as number) ?? total;
        if (typeof e.loss === "number") { loss = e.loss; losses.push({ x: step, y: e.loss }); }
        if (typeof e.lr === "number") lrs.push({ x: step, y: e.lr });
        eta = (e.eta_s as number) ?? eta;
        speed = (e.samples_per_s as number) ?? speed;
        gpuMem = (e.gpu_mem_gb as number) ?? gpuMem;
        break;
      }
      case "eval":
        evalLoss = e.eval_loss as number;
        evals.push({ x: e.step as number, y: evalLoss });
        break;
      case "stage":
        stage = e.stage as string;
        log.push({ time, text: `▸ ${stageLabel(stage)}${e.detail ? ` · ${e.detail}` : ""}`, level: "" });
        break;
      case "model":
        model = e;
        break;
      case "data":
        data = { ...(data ?? {}), ...e };
        break;
      case "log":
        log.push({ time, text: String(e.message), level: String(e.level ?? "") });
        break;
      case "cloud":
        log.push({ time, text: `☁ ${e.state}${e.machine ? ` · ${e.machine}` : ""}${e.price_hour ? ` · ${e.price_hour} $/h` : ""}${e.cost_usd != null ? ` · gasto ${e.cost_usd} $` : ""}${e.message ? ` · ${e.message}` : ""}`, level: e.state === "delete_failed" ? "error" : "" });
        break;
      case "error":
        log.push({ time, text: `✕ ${e.message}${e.hint ? `\n${e.hint}` : ""}`, level: "error" });
        break;
      case "done":
        log.push({ time, text: "✓ Terminado", level: "" });
        break;
      case "stopped":
        log.push({ time, text: `■ ${e.message ?? "Parado"}`, level: "warn" });
        break;
    }
  }
  return { losses, evals, lrs, log: log.slice(-400), step, total, loss, evalLoss, eta, speed, gpuMem, stage, model, data };
}
