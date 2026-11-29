import { useEffect, useRef, useState } from "react";
import { ArrowRight, Cpu, HardDrive, MemoryStick, MonitorCog, Sparkles, Trash2, Wrench } from "lucide-react";
import { api, on } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { defaultTrain } from "../lib/presets";
import * as f from "../lib/format";
import type { JobMeta, ModelSummary } from "../lib/types";
import { Badge, Empty, Leader, Notice, Panel, Spinner } from "../components/ui";
import { StatusBadge } from "./Runs";
import chipLayers from "../assets/kervyn-mark-capas-on-dark.svg";

export function Home() {
  const t = useT();
  const { system, engine, setEngine, go, resetDraft, edit, openRun } = useStore();
  const [jobs, setJobs] = useState<JobMeta[]>([]);
  const [kervyn, setKervyn] = useState<ModelSummary[] | null>(null);
  const [live, setLive] = useState<Awaited<ReturnType<typeof api.cloudLive>>>([]);
  const [installing, setInstalling] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const [setupError, setSetupError] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.jobList().then(setJobs).catch(() => setJobs([]));
    api.hfKervyn().then(setKervyn).catch(() => setKervyn([]));
    api.cloudLive().then(setLive).catch(() => setLive([]));
    const stop = on<{ stage: string; line: string }>("engine-setup", ({ line }) => setLog((prev) => [...prev.slice(-300), line]));
    return () => { stop.then((u) => u()); };
  }, []);

  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight); }, [log]);

  const setup = async () => {
    setInstalling(true);
    setSetupError(null);
    setLog([]);
    try {
      setEngine(await api.engineSetup());
    } catch (e) {
      setSetupError(String(e));
    } finally {
      setInstalling(false);
    }
  };

  const startWith = (model: ModelSummary) => {
    resetDraft();
    const task = model.tasks[0] ?? "sft";
    edit((d) => ({ ...d, task, method: task === "sft" || task === "cpt" ? "lora" : "full", model: { ...d.model, id: model.id },
      train: defaultTrain(task, task === "sft" || task === "cpt" ? "lora" : "full", model.params) }));
    go("new");
  };

  const gpu = system?.gpus[0];
  return (
    <div className="page fade-in">
      {live.length > 0 && (
        <Notice tone="warn">
          <div className="stack tight">
            <strong>{t("home.live")}</strong>
            <span className="small">{t("home.liveHelp")}</span>
            {live.map((m) => (
              <div className="row" key={m.id}>
                <span className="mono small grow">{m.name} · {m.cloud?.provider} · {m.cloud?.gpu} · {f.money(m.cloud?.price_hour)}/h</span>
                <button className="btn small" onClick={() => api.jobReattach(m.id).then(() => openRun(m.id))}>{t("home.follow")}</button>
                <button className="btn small danger" onClick={() => api.cloudDelete(m.id).then(() => api.cloudLive().then(setLive))}>
                  <Trash2 size={14} />{t("home.deleteMachine")}
                </button>
              </div>
            ))}
          </div>
        </Notice>
      )}

      <section className="hero">
        {/* chip con la K en capas: el logo para tamaños grandes (guía de marca de kervyn-website) */}
        <img className="art" src={chipLayers} alt="" aria-hidden="true" />
        <span className="eyebrow">{t("home.eyebrow")}</span>
        <h1>{t("home.title")}</h1>
        <p className="lead">{t("home.lead")}</p>
        <div className="row wrap">
          <button className="btn primary" onClick={() => { resetDraft(); go("new"); }}><Sparkles size={16} />{t("home.start")}</button>
          <button className="btn" onClick={() => go("runs")}>{t("nav.runs")}</button>
        </div>
        <div className="families">
          <span><i className="dot dev" />{t("task.sft")} · {t("task.cpt")}</span>
          <span><i className="dot embed" />{t("task.embeddings")} · {t("task.reranker")}</span>
          <span><i className="dot data" />{t("task.classification")}</span>
        </div>
      </section>

      <div className="grid two">
        <Panel title={t("home.machine")} hint={system ? `${system.os} · ${system.arch}` : undefined}>
          {!system ? <Spinner /> : (
            <div className="stack">
              {gpu ? (
                <div className="stack tight">
                  {system.gpus.map((g, i) => (
                    <div className="row" key={i}>
                      <MonitorCog size={18} />
                      <strong className="grow">{g.name}</strong>
                      <Badge tone="ink">{f.gb(g.memory_gb, 0)}</Badge>
                      {g.cuda && <Badge>CUDA {g.cuda}</Badge>}
                    </div>
                  ))}
                  {system.gpus.some((g) => g.note) && <span className="small muted">{system.gpus.find((g) => g.note)?.note}</span>}
                </div>
              ) : <Notice tone="warn">{t("home.noGpu")}</Notice>}
              <hr className="rule" />
              <div className="leaders">
                <Leader k={<span className="row"><Cpu size={14} />{t("common.cpu")}</span>} v={`${system.cpu} · ${system.cpus}`} />
                <Leader k={<span className="row"><MemoryStick size={14} />{t("common.ram")}</span>} v={f.gb(system.ram_gb, 0)} />
                <Leader k={<span className="row"><HardDrive size={14} />{t("common.disk")}</span>} v={f.gb(system.disk_free_gb, 0)} />
              </div>
            </div>
          )}
        </Panel>

        <Panel title={t("home.engine")} actions={engine?.ready
          ? <Badge tone="ok">{t("home.engineReady")}</Badge>
          : <Badge tone="warn">{t("home.engineMissing")}</Badge>}>
          <div className="stack">
            <span className="small muted">{t("home.engineHelp")}</span>
            {engine?.ready && engine.detect && (
              <div className="leaders">
                <Leader k="PyTorch" v={String(engine.detect.torch ?? "—")} />
                <Leader k="GPU" v={(engine.detect.devices as { name: string }[] | undefined)?.map((d) => d.name).join(", ") || (engine.detect.mps ? "Apple (MPS)" : "CPU")} />
                <Leader k="uv" v={engine.uv ?? "—"} />
              </div>
            )}
            {engine?.message && !engine.ready && <span className="small muted">{engine.message}</span>}
            {setupError && <Notice tone="danger"><span className="mono small">{setupError}</span></Notice>}
            <div className="row">
              <button className={`btn ${engine?.ready ? "" : "primary"}`} disabled={installing} onClick={setup}>
                {installing ? <Spinner /> : <Wrench size={15} />}
                {engine?.ready ? t("home.engineRepair") : t("home.engineSetup")}
              </button>
            </div>
            {log.length > 0 && <div className="console" ref={logRef}>{log.join("\n")}</div>}
          </div>
        </Panel>
      </div>

      <Panel title={<span className="row"><span className="sec-label">Kervyn-AI</span>{t("home.kervyn")}</span>} hint="huggingface.co/Kervyn-AI">
        {kervyn == null ? <Spinner /> : kervyn.length === 0 ? <span className="muted small">—</span> : (
          <div className="choices">
            {kervyn.map((m) => (
              <button key={m.id} className={`choice ${m.tasks.some((task) => task === "embeddings" || task === "reranker") ? "embed" : "on"}`} onClick={() => startWith(m)}>
                <span className="name">{m.id.split("/")[1].replace(/-/g, " ")}</span>
                <span className="size">{f.params(m.params).replace(" ", "")}</span>
                <span className="row wrap">
                  <Badge tone={m.tasks.some((task) => task === "embeddings" || task === "reranker") ? "embed" : "ok"}>
                    {m.id.toLowerCase().includes("preview") ? "Preview · " : ""}{m.license ?? "—"}
                  </Badge>
                </span>
                <span className="desc">{m.tasks.map((task) => t(`task.${task}` as const)).join(" · ") || m.pipeline}</span>
                <span className="link row">{t("home.tune")} <ArrowRight size={14} /></span>
              </button>
            ))}
          </div>
        )}
      </Panel>

      <Panel title={t("home.recent")} actions={jobs.length > 0 && <button className="btn small ghost" onClick={() => go("runs")}>{t("nav.runs")} <ArrowRight size={14} /></button>}>
        {jobs.length === 0 ? <Empty>{t("home.none")}</Empty> : (
          <div className="model-list">
            {jobs.slice(0, 5).map((job) => (
              <button key={job.id} className="model-row" onClick={() => openRun(job.id)}>
                <div className="stack tight">
                  <strong>{job.name}</strong>
                  <span className="id muted">{job.model}</span>
                </div>
                <div className="row">
                  <span className="small muted">{f.when(job.created)}</span>
                  <StatusBadge status={job.status} />
                </div>
              </button>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
