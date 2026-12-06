import { useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, ClipboardCopy, FileUp, Rocket, RotateCcw } from "lucide-react";
import { api } from "../lib/api";
import { useT, type Key } from "../lib/i18n";
import { useStore } from "../lib/store";
import { CAUSAL, completeDraft, estimateSteps, estimateVram, ocrFamily, usesAdapters } from "../lib/presets";
import { useEstimate } from "../lib/estimate";
import * as f from "../lib/format";
import type { Draft } from "../lib/types";
import { dataParts, partName, partsConflict as findConflict } from "../lib/parts";
import { Leader, Notice, Panel, Segmented, Spinner } from "../components/ui";
import { ModelStep } from "./ModelStep";
import { DataStep } from "./DataStep";
import { TrainStep } from "./TrainStep";
import { ComputeStep } from "./ComputeStep";

const STEPS: Key[] = ["wiz.model", "wiz.data", "wiz.train", "wiz.compute", "wiz.review"];

/** Qué hay en las imágenes de OCR, para la revisión. */
const OCR_WHAT: Record<string, Key> = { auto: "data.ocrAuto", text: "data.ocrText", table: "data.ocrTable", formula: "data.ocrFormula" };

/** Lo que falta en cada paso (vacío = se puede seguir). */
/** `conflict`: el texto (ya traducido) de «las partes no se pueden juntar», o null. */
export function missing(draft: Draft, conflict: string | null = null): string[][] {
  const target = draft.target;
  const where: string[] = [];
  if (target.kind === "ssh" && !target.host) where.push("servidor");
  if (target.kind === "runpod" && !target.gpu) where.push("GPU de RunPod");
  if (target.kind === "vast" && !target.offer_id) where.push("oferta de Vast.ai");
  return [
    draft.model.id ? [] : ["modelo"],
    draft.data.train ? (conflict ? [conflict] : []) : ["datos"],
    [...(draft.name.trim() ? [] : ["nombre"]), ...(draft.output.push_to_hub && !draft.output.push_to_hub.repo.includes("/") ? ["repositorio de Hugging Face"] : [])],
    where,
    [],
  ];
}

export function NewJob() {
  const t = useT();
  const { step, setStep, draft, resetDraft, openRun, mode, setMode } = useStore();
  const partSamples = useStore((s) => s.partSamples);
  const gaps = missing(draft, findConflict(draft, partSamples) ? t("parts.missing") : null);
  const where = draft.target.kind === "ssh" && draft.target.name ? draft.target.name : t(`compute.${draft.target.kind}` as const);
  // Con un repositorio de Git se muestra su nombre, no la carpeta de la app
  const dataParts_ = dataParts(draft.data);
  const dataName = draft.data.source === "git" && draft.data.repo
    ? (draft.data.repo.repo.split("/").pop() ?? "") + (dataParts_.length > 1 ? ` +${dataParts_.length - 1}` : "")
    : draft.data.train ? f.basename(draft.data.train) : "";
  const summary = [draft.model.id.split("/").pop(), dataName, t(`method.${draft.method}` as const), where, ""];
  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight">
          <span className="eyebrow">{t("nav.new")}</span>
          <h1>{t(STEPS[step])}</h1>
        </div>
        <div className="row">
          <Segmented value={mode} onChange={setMode} options={[{ value: "simple", label: t("mode.simple") }, { value: "advanced", label: t("mode.advanced") }]} />
          <button className="btn ghost small" onClick={resetDraft}><RotateCcw size={14} />{t("wiz.discard")}</button>
        </div>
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
  const { draft, model, rows, mode, system } = useStore();
  const advanced = mode === "advanced";
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const partSamples = useStore((s) => s.partSamples);
  const gaps = missing(draft, findConflict(draft, partSamples) ? t("parts.missing") : null).flat();
  const parts = dataParts(draft.data);
  const gitNames = parts.map(partName);
  const estimate = estimateVram(model?.params ?? null, draft.task, draft.method, draft.train, draft.lora.r);
  const trainRows = rows ? Math.min(Math.round(rows * (draft.data.eval ? 1 : 1 - draft.data.eval_fraction)), draft.data.max_rows ?? Infinity) : null;
  const steps = estimateSteps(trainRows, draft.train);
  const time = useEstimate();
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
          <Leader k={t("wiz.data")} v={draft.data.train ? (draft.data.source === "hub" ? draft.data.train
            : draft.data.source === "git" && parts.length > 1 ? t("parts.reviewMany", { n: parts.length, names: gitNames.join(", ") })
            : draft.data.source === "git" ? t("git.from", { repo: draft.data.repo?.repo ?? f.basename(draft.data.train), branch: draft.data.repo?.branch ?? "" })
            : f.basename(draft.data.train)) : "—"} title={parts.map((p) => p.train).join(", ") || draft.data.train} />
          {draft.task === "ocr" && <Leader k={t("data.ocrWhat")} v={t(OCR_WHAT[draft.train.ocr_task] ?? "data.ocrAuto")} />}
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
          <Leader k={t("wiz.compute")} v={target.kind === "local" ? t("compute.local") : target.kind === "ssh" ? `${target.name ? `${target.name} · ` : ""}${target.user}@${target.host}:${target.port}`
            : target.kind === "runpod" ? `RunPod · ${target.gpu.replace("NVIDIA ", "")} · ${f.money(target.price_hour)}/h` : `Vast.ai · ${target.gpu} · ${f.money(target.price_hour)}/h`} />
          {cloud && <Leader k={t("compute.budget")} v={f.money((target as { budget_usd: number }).budget_usd)} />}
          {draft.output.merge && <Leader k={t("train.output")} v="adaptador + modelo unido" />}
          {draft.output.push_to_hub && <Leader k="Hugging Face" v={`${draft.output.push_to_hub.repo}${draft.output.push_to_hub.private ? " (privado)" : ""}`} />}
        </div>
      </Panel>
      <div className="stack">
        {advanced && <AdvancedReview />}
        {advanced && <ConfigPanel />}
        {gaps.length > 0 && <Notice tone="warn">{t("review.missing", { what: gaps.join(", ") })}</Notice>}
        <Panel title={t("est.time")} hint={t("est.note")}>
          {!time ? <span className="small muted">{t("est.unknown")}</span> : (
            <div className="stack tight">
              <span className="stat"><span className="value">≈ {f.duration(time.seconds)}</span></span>
              <span className="small muted">{t("est.range", { low: f.duration(time.low), high: f.duration(time.high) })} · {t("est.setup", { t: f.duration(time.setup) })}</span>
              {time.cost != null && (
                <div className="leaders small" style={{ marginTop: 6 }}>
                  <Leader k={t("est.cost")} v={`≈ ${f.money(time.cost)} · ${t("est.costRange", { high: f.money(time.costHigh) })}`} />
                </div>
              )}
              {target.kind === "local" && system?.gpus.length === 0 && <Notice tone="warn">{t("est.cpu")}</Notice>}
            </div>
          )}
        </Panel>
        {cloud && time?.costHigh != null && time.costHigh > (target as { budget_usd: number }).budget_usd && (
          <Notice tone="warn">{t("est.budgetShort", { cap: f.money((target as { budget_usd: number }).budget_usd), high: f.money(time.costHigh) })}</Notice>
        )}
        {cloud && <Notice tone="warn">{t("review.cloudNote")}</Notice>}
        {draft.task === "ocr" && (draft.data.source === "local" || draft.data.source === "git") && target.kind !== "local"
          && parts.filter((p) => /\.(jsonl?|csv|tsv)$/i.test(p.train)).map((p) => (
            <Notice key={p.train} tone="warn"><span className="small">{t("review.ocrUpload", { dir: p.train.replace(/[\\/][^\\/]*$/, "") || p.train })}</span></Notice>
          ))}
        {error && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{error}</span></Notice>}
        <button className="btn primary" style={{ height: 44 }} disabled={gaps.length > 0 || launching} onClick={launch}>
          {launching ? <Spinner /> : <Rocket size={16} />}{t("wiz.launch")}
        </button>
      </div>
    </div>
  );
}

function yes(value: boolean) {
  return value ? "sí" : "no";
}

/** Los ajustes del modo avanzado, para revisarlos antes de lanzar. */
function AdvancedReview() {
  const t = useT();
  const { draft, model } = useStore();
  const train = draft.train;
  const lora = draft.lora;
  const lora_on = usesAdapters(draft.task, model) && draft.method !== "full";
  const family = draft.task === "ocr" ? ocrFamily(model) : null;
  const vlmLike = draft.task === "ocr" && (family === "vlm" || family === null);
  return (
    <Panel title={t("review.advanced")}>
      <div className="leaders small">
        <Leader k={t("train.optimizer")} v={train.optimizer} />
        <Leader k={t("train.scheduler")} v={train.scheduler === "cosine_with_min_lr" ? `${train.scheduler} · ${f.num(train.min_lr_ratio)}` : train.scheduler} />
        <Leader k={t("train.warmup")} v={f.num(train.warmup_ratio)} />
        <Leader k={t("train.wd")} v={f.num(train.weight_decay)} />
        <Leader k={t("train.clip")} v={f.num(train.max_grad_norm)} />
        <Leader k={t("train.precision")} v={train.precision} />
        {(CAUSAL.includes(draft.task) || vlmLike) && <Leader k={t("train.attention")} v={train.attention} />}
        {lora_on && <Leader k="LoRA" v={`r ${lora.r} · α ${lora.alpha} · ${lora.target_modules}${lora.rslora ? " · rsLoRA" : ""}${lora.dora ? " · DoRA" : ""}`} title={lora.target_modules} />}
        <Leader k={t("train.early")} v={train.early_stopping > 0 ? train.early_stopping : yes(train.best_at_end)} />
        {draft.task === "sft" && <Leader k={t("train.neftune")} v={train.neftune || "no"} />}
        {draft.task === "sft" && <Leader k={t("data.system")} v={draft.data.system_prompt.trim() ? `${draft.data.system_prompt.trim().slice(0, 40)}…` : "—"} title={draft.data.system_prompt} />}
        {draft.task === "embeddings" && <Leader k={t("train.embedLoss")} v={`${train.embed_loss}${train.matryoshka_dims ? ` · Matryoshka ${train.matryoshka_dims}` : ""}`} />}
        {draft.task === "ocr" && <Leader k={t("train.ocrSamples")} v={train.ocr_eval_samples || "no"} />}
        {draft.task === "ocr" && family === "kervyn" && <Leader k={t("train.ocrAugment")} v={yes(train.ocr_augment)} />}
        {vlmLike && (
          <Leader k={t("train.ocrPrompt")} v={train.ocr_prompt.trim() ? (train.ocr_prompt.trim().length > 40 ? `${train.ocr_prompt.trim().slice(0, 40)}…` : train.ocr_prompt.trim()) : "—"} title={train.ocr_prompt} />
        )}
        {draft.task === "classification" && <Leader k={t("train.smoothing")} v={f.num(train.label_smoothing)} />}
        <Leader k={t("data.eval")} v={draft.data.eval ? (draft.data.source === "hub" ? `split ${draft.data.eval_split}` : f.basename(draft.data.eval)) : `${Math.round(draft.data.eval_fraction * 100)} %`} />
        <Leader k={t("train.seed")} v={train.seed} />
      </div>
    </Panel>
  );
}

/** Copiar el borrador como JSON o cargar uno guardado (para repetir un ajuste o compartirlo). */
function ConfigPanel() {
  const t = useT();
  const { draft, edit } = useStore();
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const copy = async () => {
    await navigator.clipboard?.writeText(JSON.stringify(draft, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  const load = async (file: File | undefined) => {
    setError(null);
    if (!file) return;
    try {
      const value = JSON.parse(await file.text());
      if (!value || typeof value !== "object" || typeof value.task !== "string" || typeof value.model?.id !== "string") throw new Error("bad");
      edit((d) => completeDraft(value as Partial<Draft>, d.target));
    } catch {
      setError(t("review.loadError"));
    }
  };
  return (
    <Panel title={t("review.config")} hint={t("review.configHelp")}>
      <div className="stack">
        <div className="row wrap">
          <button className="btn small" onClick={copy}>{copied ? <Check size={14} /> : <ClipboardCopy size={14} />}{copied ? t("review.copied") : t("review.copy")}</button>
          <button className="btn small" onClick={() => input.current?.click()}><FileUp size={14} />{t("review.load")}</button>
          <input ref={input} type="file" accept=".json,application/json" hidden onChange={(e) => { load(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
        {error && <Notice tone="danger">{error}</Notice>}
      </div>
    </Panel>
  );
}
