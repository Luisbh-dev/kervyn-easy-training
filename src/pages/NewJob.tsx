import { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, ClipboardCopy, FileUp, Pencil, Rocket, RotateCcw } from "lucide-react";
import { api } from "../lib/api";
import { useT, type Key } from "../lib/i18n";
import { useStore } from "../lib/store";
import { CAUSAL, completeDraft, estimateSteps, estimateVram, ocrFamily, usesAdapters } from "../lib/presets";
import { useEstimate } from "../lib/estimate";
import { formatLabel } from "../lib/datafmt";
import { openDraft } from "../lib/openDraft";
import { useSecret } from "../lib/useSecret";
import * as f from "../lib/format";
import type { Draft } from "../lib/types";
import { dataParts, partName, partsConflict as findConflict, shortName } from "../lib/parts";
import { ConfirmButton, Leader, Notice, Panel, Segmented, Spinner } from "../components/ui";
import { ModelStep } from "./ModelStep";
import { DataStep } from "./DataStep";
import { TrainStep } from "./TrainStep";
import { ComputeStep } from "./ComputeStep";

const STEPS: Key[] = ["wiz.model", "wiz.data", "wiz.train", "wiz.compute", "wiz.review"];

/** Qué hay en las imágenes de OCR, para la revisión. */
const OCR_WHAT: Record<string, Key> = { auto: "data.ocrAuto", text: "data.ocrText", table: "data.ocrTable", formula: "data.ocrFormula" };

/** Lo que falta en cada paso (vacío = se puede seguir). */
/** `conflict`: el texto (ya traducido) de «las partes no se pueden juntar», o null. */
export function missing(draft: Draft, t: (key: Key) => string, conflict: string | null = null): string[][] {
  const target = draft.target;
  const where: string[] = [];
  if (target.kind === "ssh" && !target.host) where.push(t("gap.server"));
  if (target.kind === "runpod" && !target.gpu) where.push(t("gap.runpod"));
  if (target.kind === "vast" && !target.offer_id) where.push(t("gap.vast"));
  return [
    draft.model.id ? [] : [t("gap.model")],
    draft.data.train ? (conflict ? [conflict] : []) : [t("gap.data")],
    [...(draft.name.trim() ? [] : [t("gap.name")]), ...(draft.output.push_to_hub && !draft.output.push_to_hub.repo.includes("/") ? [t("gap.hubRepo")] : [])],
    where,
    [],
  ];
}

export function NewJob() {
  const t = useT();
  const { step, setStep, draft, resetDraft, openRun, mode, setMode } = useStore();
  const partSamples = useStore((s) => s.partSamples);
  const gaps = missing(draft, t, findConflict(draft, partSamples) ? t("parts.missing") : null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  // el error de un lanzamiento anterior no vale para otro borrador ni para otro paso
  const draftSeq = useStore((s) => s.draftSeq);
  useEffect(() => { setLaunchError(null); }, [draftSeq, step]);
  const launch = async () => {
    setLaunching(true);
    setLaunchError(null);
    try {
      const job = await api.jobCreate(useStore.getState().draft);
      await api.jobStart(job.id);
      // lanzado: Inicio ya no lo ofrece como «a medias» (hasta que se cambie algo en él)
      useStore.getState().markLaunched();
      openRun(job.id);
    } catch (e) {
      setLaunchError(String(e));
    } finally {
      setLaunching(false);
    }
  };
  const here = step === 4 ? gaps.flat() : gaps[step];
  const where = draft.target.kind === "ssh" && draft.target.name ? draft.target.name : t(`compute.${draft.target.kind}` as const);
  // el nombre de la primera parte (de un repositorio, el suyo, no la carpeta de la app) y cuántas más hay
  const dataParts_ = dataParts(draft.data);
  const dataName = dataParts_.length ? shortName(dataParts_[0]) + (dataParts_.length > 1 ? ` +${dataParts_.length - 1}` : "") : "";
  const summary = [draft.model.id.split("/").pop(), dataName, t(`method.${draft.method}` as const), where, ""];
  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight">
          <span className="eyebrow">{t("nav.new")}</span>
          <h1>{t(STEPS[step])}</h1>
        </div>
        <div className="row">
          <Segmented label={t("mode.label")} value={mode} onChange={setMode} options={[{ value: "simple", label: t("mode.simple") }, { value: "advanced", label: t("mode.advanced") }]} />
          <ConfirmButton className="btn ghost small" title={t("wiz.discardHelp")} skip={!draft.model.id && dataParts(draft.data).length === 0}
            confirm={<><RotateCcw size={14} />{t("wiz.discardConfirm")}</>} onConfirm={resetDraft}>
            <RotateCcw size={14} />{t("wiz.discard")}
          </ConfirmButton>
        </div>
      </div>
      <nav className="steps" aria-label={t("wiz.steps")}>
        {STEPS.map((key, i) => {
          // paso anterior al que le falta algo: no se pinta como hecho
          const todo = i < step && gaps[i].length > 0;
          const label = todo ? `${t(key)} · ${t("review.missing", { what: gaps[i].join(", ") })}` : summary[i] ? `${t(key)} · ${summary[i]}` : t(key);
          return (
            <button key={key} className={i === step ? "on" : todo ? "todo" : i < step ? "done" : ""} onClick={() => setStep(i)} aria-current={i === step ? "step" : undefined}
              title={label} aria-label={label}>
              <span className="n">{i + 1}</span>
              <span className="stack tight step-txt" style={{ gap: 0, minWidth: 0 }}>
                <span className="step-name">{t(key)}</span>
                {summary[i] && <span className="sub">{summary[i]}</span>}
              </span>
            </button>
          );
        })}
      </nav>
      {step === 0 && <ModelStep />}
      {step === 1 && <DataStep />}
      {step === 2 && <TrainStep />}
      {step === 3 && <ComputeStep />}
      {step === 4 && <Review gaps={gaps} error={launchError} />}
      <div className="wizard-foot">
        <button className="btn" disabled={step === 0} onClick={() => setStep(step - 1)}><ArrowLeft size={15} />{t("wiz.back")}</button>
        {here.length > 0 && <span className="small muted">{t("review.missing", { what: here.join(", ") })}</span>}
        {step < 4 && <button className="btn primary" disabled={gaps[step].length > 0} onClick={() => setStep(step + 1)}>{t("wiz.next")}<ArrowRight size={15} /></button>}
        {step === 4 && (
          <button className="btn primary" disabled={here.length > 0 || launching} onClick={launch}>
            {launching ? <Spinner /> : <Rocket size={15} />}{t("wiz.launch")}
          </button>
        )}
      </div>
    </div>
  );
}

function Review({ gaps, error }: { gaps: string[][]; error: string | null }) {
  const t = useT();
  const { draft, model, rows, mode, system, setStep, go } = useStore();
  const advanced = mode === "advanced";
  const hasHf = useSecret("hf_token");
  const errorRef = useRef<HTMLDivElement>(null);
  useEffect(() => { if (error) errorRef.current?.scrollIntoView({ block: "nearest" }); }, [error]);
  const parts = dataParts(draft.data);
  const names = parts.map(partName);
  const first = parts[0];
  const estimate = estimateVram(model?.params ?? null, draft.task, draft.method, draft.train, draft.lora.r);
  const trainRows = rows ? Math.min(Math.round(rows * (draft.data.eval ? 1 : 1 - draft.data.eval_fraction)), draft.data.max_rows ?? Infinity) : null;
  const steps = estimateSteps(trainRows, draft.train);
  const time = useEstimate();
  const target = draft.target;
  const cloud = target.kind === "runpod" || target.kind === "vast";

  /** Cabecera de cada grupo de filas, con el botón que lleva a su paso. */
  const section = (i: number) => (
    <div className="row between" style={{ marginTop: i ? 12 : 0 }}>
      <span className="eyebrow">{t(STEPS[i])}</span>
      <button className="btn ghost small" aria-label={`${t("review.change")}: ${t(STEPS[i])}`} onClick={() => setStep(i)}><Pencil size={13} />{t("review.change")}</button>
    </div>
  );

  return (
    <div className="split">
      <Panel title={t("review.title")}>
        <div className="leaders">
          {section(0)}
          <Leader k={t("review.task")} v={t(`task.${draft.task}` as const)} />
          <Leader k={t("wiz.model")} v={draft.model.id || "—"} title={draft.model.id} />
          <Leader k={t("model.params")} v={f.params(model?.params)} />
          {section(1)}
          <Leader k={t("wiz.data")} v={!first ? "—"
            : parts.length > 1 ? t("parts.reviewMany", { n: parts.length, names: names.join(", ") })
            : first.source === "git" && first.repo ? t("git.from", { repo: first.repo.repo, branch: first.repo.branch })
            : partName(first)} title={parts.map((p) => p.train).join(", ")} />
          {draft.task === "ocr" && <Leader k={t("data.ocrWhat")} v={t(OCR_WHAT[draft.train.ocr_task] ?? "data.ocrAuto")} />}
          <Leader k={t("data.detected")} v={draft.data.format && draft.data.format !== "auto" ? formatLabel(draft.data.format, t) : t("data.auto")} />
          <Leader k={t("data.rowsLabel")} v={rows != null ? f.num(rows, 0) : "—"} />
          <Leader k={t("data.eval")} v={draft.data.eval ? (draft.data.source === "hub" ? `${t("data.evalSplit")}: ${draft.data.eval_split}` : f.basename(draft.data.eval))
            : `${t("data.evalHoldout")} · ${Math.round(draft.data.eval_fraction * 100)} %`} />
          {section(2)}
          <Leader k={t("train.name")} v={draft.name || "—"} />
          <Leader k={t("train.method")} v={`${t(`method.${draft.method}` as const)}${draft.method !== "full" ? ` · r ${draft.lora.r}` : ""}`} />
          <Leader k={t("train.epochs")} v={draft.train.epochs} />
          <Leader k={t("train.lr")} v={f.sci(draft.train.lr)} />
          <Leader k={t("train.batch")} v={`${draft.train.batch_size} × ${draft.train.grad_accum}`} />
          <Leader k={t("train.maxLength")} v={f.num(draft.train.max_length, 0)} />
          <Leader k={t("review.steps")} v={steps ? `≈ ${f.num(steps, 0)}` : "—"} />
          <Leader k={t("train.memory")} v={estimate ? `≈ ${f.gb(estimate.total)}` : "—"} />
          {draft.output.merge && <Leader k={t("train.output")} v={t("review.merged")} />}
          {draft.output.push_to_hub && <Leader k="Hugging Face" v={`${draft.output.push_to_hub.repo}${draft.output.push_to_hub.private ? ` (${t("git.private")})` : ""}`} />}
          {section(3)}
          <Leader k={t("wiz.compute")} v={target.kind === "local" ? t("compute.local") : target.kind === "ssh" ? `${target.name ? `${target.name} · ` : ""}${target.user}@${target.host}:${target.port}`
            : target.kind === "runpod" ? `RunPod · ${target.gpu.replace("NVIDIA ", "")} · ${f.money(target.price_hour)}/h` : `Vast.ai · ${target.gpu} · ${f.money(target.price_hour)}/h`} />
          {cloud && <Leader k={t("compute.budget")} v={f.money((target as { budget_usd: number }).budget_usd)} />}
        </div>
      </Panel>
      <div className="stack">
        {error && <div ref={errorRef}><Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{error}</span></Notice></div>}
        {advanced && <AdvancedReview />}
        {advanced && <ConfigPanel />}
        {gaps.some((g) => g.length > 0) && (
          <Notice tone="warn">
            <div className="stack tight">
              <span className="small">{t("review.missingSteps")}</span>
              <div className="row wrap">
                {gaps.map((g, i) => g.length > 0 && <button key={i} className="btn small" onClick={() => setStep(i)}>{t(STEPS[i])}: {g.join(", ")}</button>)}
              </div>
            </div>
          </Notice>
        )}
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
        {cloud && <Notice tone="warn">{t((target as { keep: boolean }).keep ? "review.cloudNoteKeep" : "review.cloudNote")}</Notice>}
        {draft.output.push_to_hub && hasHf === false && (
          <Notice tone="warn">
            <div className="row between wrap">
              <span className="small">{t("train.pushNoToken")}</span>
              <button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button>
            </div>
          </Notice>
        )}
        {draft.task === "ocr" && target.kind !== "local"
          && parts.filter((p) => p.source !== "hub" && /\.(jsonl?|csv|tsv)$/i.test(p.train)).map((p) => (
            <Notice key={p.train} tone="warn"><span className="small">{t("review.ocrUpload", { dir: p.train.replace(/[\\/][^\\/]*$/, "") || p.train })}</span></Notice>
          ))}
      </div>
    </div>
  );
}

/** Los ajustes del modo avanzado, para revisarlos antes de lanzar. */
function AdvancedReview() {
  const t = useT();
  const { draft, model } = useStore();
  const yes = (value: boolean) => t(value ? "common.yes" : "common.no");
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
        {draft.task === "sft" && <Leader k={t("train.neftune")} v={train.neftune || t("common.no")} />}
        {draft.task === "sft" && <Leader k={t("data.system")} v={draft.data.system_prompt.trim() ? `${draft.data.system_prompt.trim().slice(0, 40)}…` : "—"} title={draft.data.system_prompt} />}
        {draft.task === "embeddings" && <Leader k={t("train.embedLoss")} v={`${train.embed_loss}${train.matryoshka_dims ? ` · Matryoshka ${train.matryoshka_dims}` : ""}`} />}
        {draft.task === "ocr" && <Leader k={t("train.ocrSamples")} v={train.ocr_eval_samples || t("common.no")} />}
        {draft.task === "ocr" && family === "kervyn" && <Leader k={t("train.ocrAugment")} v={yes(train.ocr_augment)} />}
        {vlmLike && (
          <Leader k={t("train.ocrPrompt")} v={train.ocr_prompt.trim() ? (train.ocr_prompt.trim().length > 40 ? `${train.ocr_prompt.trim().slice(0, 40)}…` : train.ocr_prompt.trim()) : "—"} title={train.ocr_prompt} />
        )}
        {draft.task === "classification" && <Leader k={t("train.smoothing")} v={f.num(train.label_smoothing)} />}
        <Leader k={t("train.seed")} v={train.seed} />
      </div>
    </Panel>
  );
}

/** Copiar el borrador como JSON o cargar uno guardado (para repetir un ajuste o compartirlo). */
function ConfigPanel() {
  const t = useT();
  const draft = useStore((s) => s.draft);
  const [copied, setCopied] = useState(false);
  const [loaded, setLoaded] = useState(false);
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
      // como «Repetir con cambios»: reinicia modelo, filas y muestras y vuelve a pedir ficha, vistas previas y revisión
      openDraft(completeDraft(value as Partial<Draft>, useStore.getState().draft.target), 4);
      setLoaded(true);
      setTimeout(() => setLoaded(false), 1500);
    } catch {
      setError(t("review.loadError"));
    }
  };
  return (
    <Panel title={t("review.config")} hint={t("review.configHelp")}>
      <div className="stack">
        <div className="row wrap">
          <button className="btn small" onClick={copy}>{copied ? <Check size={14} /> : <ClipboardCopy size={14} />}{copied ? t("review.copied") : t("review.copy")}</button>
          <button className="btn small" onClick={() => input.current?.click()}>{loaded ? <Check size={14} /> : <FileUp size={14} />}{loaded ? t("review.loaded") : t("review.load")}</button>
          <input ref={input} type="file" accept=".json,application/json" hidden onChange={(e) => { load(e.target.files?.[0]); e.target.value = ""; }} />
        </div>
        {error && <Notice tone="danger">{error}</Notice>}
      </div>
    </Panel>
  );
}
