import { useEffect, useState } from "react";
import { ChevronRight, Plus, Sparkles } from "lucide-react";
import { api, on } from "../lib/api";
import { translate, useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import * as f from "../lib/format";
import type { JobMeta } from "../lib/types";
import { Badge, Empty, Notice, Panel, Spinner } from "../components/ui";

export function StatusBadge({ status }: { status: JobMeta["status"] }) {
  const t = useT();
  const tone = { ready: "", preparing: "blue", provisioning: "blue", running: "blue", done: "ok", error: "danger", stopped: "warn" }[status] as
    "" | "blue" | "ok" | "danger" | "warn";
  const busy = status === "running" || status === "preparing" || status === "provisioning";
  return <Badge tone={tone}>{busy && <Spinner size={11} />}{t(`runs.status.${status}` as const)}</Badge>;
}

export function whereLabel(job: JobMeta): string {
  const target = job.target;
  if (target.kind === "local") return translate(useStore.getState().lang, "compute.local");
  if (target.kind === "ssh") return target.host;
  if (target.kind === "runpod") return `RunPod · ${target.gpu.replace("NVIDIA ", "")}`;
  return `Vast.ai · ${target.gpu}`;
}

export function Runs() {
  const t = useT();
  const openRun = useStore((s) => s.openRun);
  const go = useStore((s) => s.go);
  const [jobs, setJobs] = useState<JobMeta[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.jobList().then(setJobs).catch((e) => { setJobs([]); setError(String(e)); });
    const stop = on<JobMeta>("job-meta", (meta) => setJobs((prev) => prev && (prev.some((j) => j.id === meta.id) ? prev.map((j) => (j.id === meta.id ? meta : j)) : [meta, ...prev])));
    return () => { stop.then((u) => u()); };
  }, []);

  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight"><span className="eyebrow">Kervyn Easy Training</span><h1>{t("runs.title")}</h1></div>
        <div className="row"><button className="btn" onClick={() => go("new")}><Plus size={15} />{t("nav.new")}</button></div>
      </div>
      {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
      {!(error && jobs && jobs.length === 0) && <Panel className="flush">
        {jobs == null ? <div className="empty"><Spinner /></div> : jobs.length === 0 ? (error ? null : (
          <Empty action={<button className="btn primary" onClick={() => go("new")}><Sparkles size={16} />{t("nav.new")}</button>}>{t("runs.empty")}</Empty>
        )) : (
          <div className="table-wrap" style={{ maxHeight: "none", border: 0 }}>
            <table className="data">
              <thead>
                <tr><th>{t("runs.colName")}</th><th>{t("runs.colStatus")}</th><th>{t("wiz.model")}</th><th>{t("wiz.compute")}</th><th className="num">{t("run.loss")}</th><th>{t("runs.colDate")}</th><th aria-hidden="true" /></tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.id} tabIndex={0} onClick={() => openRun(job.id)}
                    onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openRun(job.id); } }}>
                    <td style={{ fontFamily: "var(--body)" }}><div style={{ fontWeight: 650 }}>{job.name}</div><div className="small muted">{t(`task.${job.task}` as const)}</div></td>
                    <td className="nowrap"><StatusBadge status={job.status} /></td>
                    <td>{job.model}</td>
                    <td>{whereLabel(job)}</td>
                    <td className="num">{f.num(job.summary?.final_loss as number | undefined, 4)}</td>
                    <td className="nowrap">{f.when(job.created)}</td>
                    <td aria-hidden="true"><ChevronRight size={14} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>}
    </div>
  );
}
