import { useState } from "react";
import { ArrowLeft, ArrowRight, Rocket, RotateCcw } from "lucide-react";
import { api } from "../lib/api";
import { useT, type Key } from "../lib/i18n";
import { useStore } from "../lib/store";
import { estimateSteps, estimateVram } from "../lib/presets";
import * as f from "../lib/format";
import type { Draft } from "../lib/types";
import { Leader, Notice, Panel, Spinner } from "../components/ui";
import { ModelStep } from "./ModelStep";
import { DataStep } from "./DataStep";
import { TrainStep } from "./TrainStep";
import { ComputeStep } from "./ComputeStep";

const STEPS: Key[] = ["wiz.model", "wiz.data", "wiz.train", "wiz.compute", "wiz.review"];

/** Lo que falta en cada paso (vacío = se puede seguir). */
export function missing(draft: Draft): string[][] {
  const target = draft.target;
  const where: string[] = [];
  if (target.kind === "ssh" && !target.host) where.push("servidor");
  if (target.kind === "runpod" && !target.gpu) where.push("GPU de RunPod");
  if (target.kind === "vast" && !target.offer_id) where.push("oferta de Vast.ai");
  return [
    draft.model.id ? [] : ["modelo"],
    draft.data.train ? [] : ["datos"],
    [...(draft.name.trim() ? [] : ["nombre"]), ...(draft.output.push_to_hub && !draft.output.push_to_hub.repo.includes("/") ? ["repositorio de Hugging Face"] : [])],
    where,
    [],
  ];
}

export function NewJob() {
  const t = useT();
  const { step, setStep, draft, resetDraft, openRun } = useStore();
  const gaps = missing(draft);
  const summary = [draft.model.id.split("/").pop(), draft.data.train ? f.basename(draft.data.train) : "", t(`method.${draft.method}` as const),
    t(`compute.${draft.target.kind}` as const), ""];
  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight">
          <span className="eyebrow">{t("nav.new")}</span>
          <h1>{t(STEPS[step])}</h1>
        </div>
        <button className="btn ghost small" onClick={resetDraft}><RotateCcw size={14} />{t("wiz.discard")}</button>
      </div>
      <nav className="steps" aria-label="pasos">
        {STEPS.map((key, i) => (
          <button key={key} className={i === step ? "on" : i < step ? "done" : ""} onClick={() => setStep(i)} aria-current={i === step ? "step" : undefined}>
            <span className="n">{i + 1}</span>
            <span className="stack tight" style={{ gap: 0, minWidth: 0 }}>
              <span>{t(key)}</span>
              {summary[i] && <span className="sub">{summary[i]}</span>}
            </span>
          </button>
        ))}
      </nav>
      {step === 0 && <ModelStep />}
      {step === 1 && <DataStep />}
      {step === 2 && <TrainStep />}
      {step === 3 && <ComputeStep />}
      {step === 4 && <Review onLaunched={openRun} />}
      <div className="wizard-foot">
        <button className="btn" disabled={step === 0} onClick={() => setStep(step - 1)}><ArrowLeft size={15} />{t("wiz.back")}</button>
        {gaps[step].length > 0 && <span className="small muted">{t("review.missing", { what: gaps[step].join(", ") })}</span>}
        {step < 4 && <button className="btn primary" disabled={gaps[step].length > 0} onClick={() => setStep(step + 1)}>{t("wiz.next")}<ArrowRight size={15} /></button>}
        {step === 4 && <span />}
      </div>
    </div>
  );
}

function Review({ onLaunched }: { onLaunched: (id: string) => void }) {
  const t = useT();
  const { draft, model, rows } = useStore();
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const gaps = missing(draft).flat();
  const estimate = estimateVram(model?.params ?? null, draft.task, draft.method, draft.train, draft.lora.r);
  const steps = estimateSteps(rows ? Math.round(rows * (1 - draft.data.eval_fraction)) : null, draft.train);
  const target = draft.target;
  const cloud = target.kind === "runpod" || target.kind === "vast";

  const launch = async () => {
    setLaunching(true);
    setError(null);
    try {
      const job = await api.jobCreate(draft);
      await api.jobStart(job.id);
      onLaunched(job.id);
    } catch (e) {
      setError(String(e));
    } finally {
      setLaunching(false);
    }
  };

  return (
    <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1.3fr) minmax(0, 1fr)", alignItems: "start" }}>
      <Panel title={t("review.title")}>
        <div className="leaders">
          <Leader k={t("train.name")} v={draft.name || "—"} />
          <Leader k={t("model.task")} v={t(`task.${draft.task}` as const)} />
          <Leader k={t("wiz.model")} v={draft.model.id || "—"} title={draft.model.id} />
          <Leader k={t("model.params")} v={f.params(model?.params)} />
          <Leader k={t("train.method")} v={`${t(`method.${draft.method}` as const)}${draft.method !== "full" ? ` · r ${draft.lora.r}` : ""}`} />
          <hr className="rule" />
          <Leader k={t("wiz.data")} v={draft.data.train ? (draft.data.source === "hub" ? draft.data.train : f.basename(draft.data.train)) : "—"} title={draft.data.train} />
          <Leader k={t("data.detected")} v={draft.data.format} />
          <Leader k={t("data.rowsLabel")} v={rows != null ? rows.toLocaleString() : "—"} />
          <Leader k={t("data.evalFraction")} v={`${Math.round(draft.data.eval_fraction * 100)} %`} />
          <hr className="rule" />
          <Leader k={t("train.epochs")} v={draft.train.epochs} />
          <Leader k={t("train.lr")} v={f.sci(draft.train.lr)} />
          <Leader k={t("train.batch")} v={`${draft.train.batch_size} × ${draft.train.grad_accum}`} />
          <Leader k={t("train.maxLength")} v={draft.train.max_length.toLocaleString()} />
          <Leader k={t("review.steps")} v={steps ? `≈ ${steps.toLocaleString()}` : "—"} />
          <Leader k={t("train.memory")} v={estimate ? `≈ ${f.gb(estimate.total)}` : "—"} />
          <hr className="rule" />
          <Leader k={t("wiz.compute")} v={target.kind === "local" ? t("compute.local") : target.kind === "ssh" ? `${target.user}@${target.host}:${target.port}`
            : target.kind === "runpod" ? `RunPod · ${target.gpu.replace("NVIDIA ", "")} · ${f.money(target.price_hour)}/h` : `Vast.ai · ${target.gpu} · ${f.money(target.price_hour)}/h`} />
          {cloud && <Leader k={t("compute.budget")} v={f.money((target as { budget_usd: number }).budget_usd)} />}
          {draft.output.merge && <Leader k={t("train.output")} v="adaptador + modelo unido" />}
          {draft.output.push_to_hub && <Leader k="Hugging Face" v={`${draft.output.push_to_hub.repo}${draft.output.push_to_hub.private ? " (privado)" : ""}`} />}
        </div>
      </Panel>
      <div className="stack">
        {gaps.length > 0 && <Notice tone="warn">{t("review.missing", { what: gaps.join(", ") })}</Notice>}
        {cloud && <Notice tone="warn">{t("review.cloudNote")}</Notice>}
        {error && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{error}</span></Notice>}
        <button className="btn primary" style={{ height: 44 }} disabled={gaps.length > 0 || launching} onClick={launch}>
          {launching ? <Spinner /> : <Rocket size={16} />}{t("wiz.launch")}
        </button>
      </div>
    </div>
  );
}
