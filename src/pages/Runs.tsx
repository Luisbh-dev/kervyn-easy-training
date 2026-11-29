import { useEffect, useState } from "react";
import { api, on } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import * as f from "../lib/format";
import type { JobMeta } from "../lib/types";
import { Badge, Empty, Panel, Spinner } from "../components/ui";

export function StatusBadge({ status }: { status: JobMeta["status"] }) {
  const t = useT();
  const tone = { ready: "", preparing: "blue", provisioning: "blue", running: "blue", done: "ok", error: "danger", stopped: "warn" }[status] as
    "" | "blue" | "ok" | "danger" | "warn";
  const busy = status === "running" || status === "preparing" || status === "provisioning";
  return <Badge tone={tone}>{busy && <Spinner size={11} />}{t(`runs.status.${status}` as const)}</Badge>;
}

export function whereLabel(job: JobMeta): string {
  const target = job.target;
  if (target.kind === "local") return "local";
  if (target.kind === "ssh") return target.host;
  if (target.kind === "runpod") return `RunPod · ${target.gpu.replace("NVIDIA ", "")}`;
  return `Vast.ai · ${target.gpu}`;
}

export function Runs() {
  const t = useT();
  const openRun = useStore((s) => s.openRun);
  const [jobs, setJobs] = useState<JobMeta[] | null>(null);

  useEffect(() => {
    api.jobList().then(setJobs).catch(() => setJobs([]));
    const stop = on<JobMeta>("job-meta", (meta) => setJobs((prev) => prev && (prev.some((j) => j.id === meta.id) ? prev.map((j) => (j.id === meta.id ? meta : j)) : [meta, ...prev])));
    return () => { stop.then((u) => u()); };
  }, []);

  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight"><span className="eyebrow">Kervyn Easy Training</span><h1>{t("runs.title")}</h1></div>
      </div>
      <Panel className="flush">
        {jobs == null ? <div className="empty"><Spinner /></div> : jobs.length === 0 ? <Empty>{t("runs.empty")}</Empty> : (
          <div className="table-wrap" style={{ maxHeight: "none", border: 0 }}>
            <table className="data">
              <thead>
                <tr><th>{t("train.name")}</th><th>{t("model.task")}</th><th>{t("wiz.model")}</th><th>{t("wiz.compute")}</th><th className="num">{t("run.loss")}</th><th>{t("runs.title")}</th><th /></tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.id} onClick={() => openRun(job.id)} style={{ cursor: "pointer" }}>
                    <td style={{ fontFamily: "var(--kv-font-sans)", fontWeight: 600 }}>{job.name}</td>
                    <td style={{ fontFamily: "var(--kv-font-sans)" }}>{t(`task.${job.task}` as const)}</td>
                    <td>{job.model}</td>
                    <td>{whereLabel(job)}</td>
                    <td className="num">{f.num(job.summary?.final_loss as number | undefined, 4)}</td>
                    <td className="nowrap">{f.when(job.created)}</td>
                    <td><StatusBadge status={job.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
