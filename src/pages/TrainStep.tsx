import type { ReactNode } from "react";
import { SlidersHorizontal } from "lucide-react";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import {
  advancedChanges, applyPreset, CAUSAL, defaultTrain, EMBED_LOSSES, estimateVram, fit, methodsFor, ocrFamily, OPTIMIZERS, qloraOk, recommendMethod, resetAdvanced, SCHEDULERS, suggestLength, targetGpu, usesAdapters, type Preset,
} from "../lib/presets";
import { useEstimate } from "../lib/estimate";
import { useSecret } from "../lib/useSecret";
import * as f from "../lib/format";
import type { LoraConfig, Method, TrainConfig } from "../lib/types";
import { Badge, Field, Leader, Meter, Notice, NumberInput, Panel, Segmented, Toggle } from "../components/ui";

/** Memoria de la GPU donde se va a entrenar (la elegida en «Dónde» o la de esta máquina). */
export function targetMemory(): number | null {
  const { draft, system } = useStore.getState();
  const target = draft.target;
  if (target.kind === "local") return system?.gpus[0]?.memory_gb ?? null;
  return (target as { memory_gb?: number }).memory_gb ?? null;
}

const PRESETS: Preset[] = ["fast", "balanced", "quality"];

export function TrainStep() {
  const t = useT();
  const { draft, edit, model, mode, preset, setPreset, system, envs } = useStore();
  const train = draft.train;
  const memory = targetMemory();
  const estimate = estimateVram(model?.params ?? null, draft.task, draft.method, train, draft.lora.r);
  const status = fit(estimate?.total ?? null, memory);
  // QLoRA solo corre en NVIDIA (o en un servidor/la nube): donde no puede, nunca se recomienda
  const qlora = qloraOk(draft.target, system, envs);
  const gpu = targetGpu(draft.target, system, envs);
  const recommended = recommendMethod(model?.params ?? null, draft.task, train, memory, model, qlora);
  const advanced = mode === "advanced";
  const time = useEstimate();
  // sin GPU con nombre se dice en minúsculas («en esta máquina»), no con el título de la tarjeta
  const timeHint = gpu.name ? t("train.timeOn", { gpu: gpu.name }) : t("train.timeHere");
  // al salir de «Prueba rápida» se restaura la longitud: se pasa la longitud de base (la de los datos o la de partida)
  const choosePreset = (p: Preset) => {
    // solo se restaura al salir de «Prueba rápida»: un 1024 elegido a mano no se toca
    const prev = useStore.getState().preset;
    setPreset(p);
    edit((d) => {
      const base = prev === "fast" ? (suggestLength(useStore.getState().stats, d.task) ?? defaultTrain(d.task, d.method, model?.params ?? null).max_length) : null;
      return { ...d, train: applyPreset(d.train, d.task, p, base) };
    });
  };
  // el consejo de «No cabe» no manda a QLoRA donde no corre o si ya es el método
  const fitNoKey = !qlora || draft.method === "qlora" ? "train.fitNoNoQlora" : "train.fitNo";

  return (
    <div className="stack loose">
      <Panel title={t("train.method")}>
        <div className="choices">
          {methodsFor(draft.task, model).map((method: Method) => {
            const e = estimateVram(model?.params ?? null, draft.task, method, train, draft.lora.r);
            const s = fit(e?.total ?? null, memory);
            const adapters = usesAdapters(draft.task, model);
            return (
              <button key={method} className={`choice ${draft.method === method ? "on" : ""}`} aria-pressed={draft.method === method}
                onClick={() => edit((d) => {
                  if (d.task !== "ocr") return { ...d, method, train: { ...d.train, lr: method === "full" ? (adapters ? 1e-5 : d.train.lr) : adapters ? 2e-4 : d.train.lr } };
                  // OCR: lo que depende del método (tasa, lote, acumulación, checkpointing) sale de sus valores de partida; lo demás se conserva
                  const base = defaultTrain(d.task, method, model?.params ?? null);
                  return { ...d, method, train: { ...d.train, lr: base.lr, batch_size: base.batch_size, grad_accum: base.grad_accum, gradient_checkpointing: base.gradient_checkpointing } };
                })}>
                <span className="title">{t(`method.${method}` as const)}{methodsFor(draft.task, model).length > 1 && method === recommended && <Badge tone="blue">{t("train.recommended")}</Badge>}</span>
                <span className="desc">{t(`method.${method}.d` as const)}</span>
                {e && (
                  <span className="row">
                    <Badge>≈ {f.gb(e.total)}</Badge>
                    {method === "qlora" && !qlora ? <Badge tone="danger">{t("train.qloraNo")}</Badge> : (
                      <>
                        {s === "ok" && <Badge tone="ok">{t("train.fitOk")}</Badge>}
                        {s === "tight" && <Badge tone="warn">{t("train.fitTight")}</Badge>}
                        {s === "no" && <Badge tone="danger">{t("train.noFit")}</Badge>}
                      </>
                    )}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        {draft.method === "qlora" && !qlora && <Notice tone="warn">{t("train.qloraNoHelp", { gpu: gpu.name ?? t("common.cpu") })}</Notice>}
        {draft.task === "ocr" && ocrFamily(model) === "kervyn" && <Notice tone="info">{t("train.ocrKervyn")}</Notice>}
        {draft.task === "ocr" && ocrFamily(model) === "seq2seq" && <Notice tone="info">{t("train.ocrSeq2seq")}</Notice>}
      </Panel>

      <div className="split">
        <div className="stack loose">
          {advanced ? <AdvancedSettings preset={preset} onPreset={choosePreset} /> : <SimpleSettings preset={preset} onPreset={choosePreset} />}
        </div>

        <div className="stack sticky-side">
          <Panel title={t("train.memory")} hint={memory ? (gpu.name ? t("train.memoryOn", { gb: f.gb(memory, 0), gpu: gpu.name.replace("NVIDIA ", "") }) : t("train.memoryOf", { gb: f.gb(memory, 0) })) : undefined}>
            {!estimate ? <span className="small muted">{t("train.fitUnknown")}</span> : (
              <div className="stack">
                <div className="row between">
                  <span className="stat"><span className="value">≈ {f.gb(estimate.total)}</span></span>
                  {status === "ok" && <Badge tone="ok">{t("train.fitOk")}</Badge>}
                  {status === "tight" && <Badge tone="warn">{t("train.fitTight")}</Badge>}
                  {status === "no" && <Badge tone="danger">{t("train.noFit")}</Badge>}
                </div>
                {memory && <Meter value={estimate.total / memory} tone={status === "ok" ? "ok" : status === "tight" ? "warn" : "danger"} />}
                {status === "no" && <Notice tone="danger">{t(fitNoKey)}</Notice>}
                {advanced && (
                  <div className="leaders small">
                    <Leader k={t("train.memWeights")} v={f.gb(estimate.weights)} />
                    <Leader k={t("train.memOptim")} v={f.gb(estimate.optimizer)} />
                    <Leader k={t("train.memActs")} v={f.gb(estimate.activations)} />
                    <Leader k={t("train.memOverhead")} v={f.gb(estimate.overhead)} />
                  </div>
                )}
              </div>
            )}
          </Panel>
          <Panel title={t("est.time")} hint={timeHint}>
            {!time ? <span className="small muted">{t("est.unknown")}</span> : (
              <div className="stack tight">
                <span className="stat"><span className="value">≈ {f.duration(time.seconds)}</span></span>
                <span className="small muted">{t("est.range", { low: f.duration(time.low), high: f.duration(time.high) })}</span>
                {time.cost != null && <span className="small">{t("est.cost")}: ≈ {f.money(time.cost)}</span>}
              </div>
            )}
          </Panel>
          <OutputPanel />
        </div>
      </div>
    </div>
  );
}

/** Modo sencillo: elegir cuánto empeño poner y ver qué valores salen, sin tocar números. */
function SimpleSettings({ preset, onPreset }: { preset: Preset; onPreset: (p: Preset) => void }) {
  const t = useT();
  const { draft, edit, model, setMode } = useStore();
  const train = draft.train;
  const changed = advancedChanges(draft, model?.params ?? null, model);
  return (
    <>
      <Panel title={t("train.goal")}>
        <div className="choices" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))" }}>
          {PRESETS.map((p) => (
            <button key={p} className={`choice ${preset === p ? "on" : ""}`} aria-pressed={preset === p} onClick={() => onPreset(p)}>
              <span className="title">{t(`train.${p}` as const)}</span>
              <span className="desc">{t(`train.${p}.d` as const)}</span>
            </button>
          ))}
        </div>
      </Panel>
      <Panel title={t("train.summary")} actions={<button className="btn small" onClick={() => setMode("advanced")}><SlidersHorizontal size={14} />{t("mode.toAdvanced")}</button>}>
        <div className="stack">
          <div className="leaders">
            <Leader k={t("train.epochs")} v={f.num(train.epochs, 1)} />
            <Leader k={t("train.lr")} v={f.sci(train.lr)} />
            <Leader k={t("train.batch")} v={`${train.batch_size} × ${train.grad_accum} = ${train.batch_size * train.grad_accum}`} />
            <Leader k={t("train.maxLength")} v={train.max_length.toLocaleString()} />
            {usesAdapters(draft.task, model) && draft.method !== "full" && <Leader k={t("train.loraR")} v={draft.lora.r} />}
          </div>
          {draft.task === "sft" && (
            <Toggle checked={train.assistant_only_loss} onChange={(v) => edit((d) => ({ ...d, train: { ...d.train, assistant_only_loss: v } }))}>{t("train.assistantOnly")}</Toggle>
          )}
          {changed.length > 0 && (
            <Notice tone="info">
              <div className="row between wrap">
                <span className="small">{changed.length === 1 ? t("mode.changedOne") : t("mode.changed", { n: changed.length })}</span>
                <span className="row">
                  <button className="btn small" onClick={() => setMode("advanced")}>{t("mode.show")}</button>
                  <button className="btn small ghost" onClick={() => edit((d) => resetAdvanced(d, model?.params ?? null))}>{t("mode.reset")}</button>
                </span>
              </div>
            </Notice>
          )}
        </div>
      </Panel>
    </>
  );
}

function Group({ title, tag, children }: { title: string; tag?: string; children: ReactNode }) {
  return <Panel title={<span className="adv-title">{title}{tag && <span className="tag">{tag}</span>}</span>}>{children}</Panel>;
}

function Select({ value, options, onChange, labels }: { value: string; options: readonly string[]; onChange: (v: string) => void; labels?: Record<string, string> }) {
  return (
    <select className="select" value={value} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => <option key={o} value={o}>{labels?.[o] ?? o}</option>)}
    </select>
  );
}

/** Modo avanzado: todos los ajustes, en grupos. */
function AdvancedSettings({ preset, onPreset }: { preset: Preset; onPreset: (p: Preset) => void }) {
  const t = useT();
  const { draft, edit, rows, model } = useStore();
  const train = draft.train;
  const lora = draft.lora;
  const family = draft.task === "ocr" ? ocrFamily(model) : null;
  const adapters = usesAdapters(draft.task, model);
  const vlmLike = draft.task === "ocr" && (family === "vlm" || family === null);
  const attn = CAUSAL.includes(draft.task) || vlmLike;
  const setTrain = (change: Partial<TrainConfig>) => edit((d) => ({ ...d, train: { ...d.train, ...change } }));
  const setLora = (change: Partial<LoraConfig>) => edit((d) => ({ ...d, lora: { ...d.lora, ...change } }));
  const hasEval = !!draft.data.eval || (draft.data.eval_fraction > 0 && (rows == null || rows >= 20));
  const positive = (v: number | null, fallback: number) => (v != null && Number.isFinite(v) ? v : fallback);

  return (
    <>
      <Panel title={t("train.basic")}>
        <div className="stack">
          <Field label={t("train.preset")} help={t("train.presetHelp")}>
            <Segmented value={preset} onChange={onPreset} label={t("train.preset")}
              options={PRESETS.map((p) => ({ value: p, label: t(`train.${p}` as const) }))} />
          </Field>
          <div className="grid three">
            <Field label={t("train.epochs")} help={t("train.epochsHelp")}>
              <NumberInput value={train.epochs} min={0.1} step={0.5} onChange={(v) => setTrain({ epochs: positive(v, 1) })} />
            </Field>
            <Field label={t("train.lr")}>
              {/* Enter confirma; si lo escrito no vale, vuelve el valor que hay */}
              <input className="input mono" defaultValue={train.lr} key={train.lr}
                onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
                onBlur={(e) => { const v = Number(e.target.value); if (Number.isFinite(v) && v > 0) setTrain({ lr: v }); else e.currentTarget.value = String(train.lr); }} />
            </Field>
            <Field label={t("train.maxLength")}>
              <select className="select" value={train.max_length} onChange={(e) => setTrain({ max_length: Number(e.target.value) })}>
                {[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768].map((n) => <option key={n} value={n}>{n.toLocaleString()}</option>)}
              </select>
            </Field>
            <Field label={t("train.batch")}>
              <NumberInput value={train.batch_size} min={1} onChange={(v) => setTrain({ batch_size: Math.max(1, Math.round(positive(v, 1))) })} />
            </Field>
            <Field label={t("train.accum")} help={t("train.effective", { n: train.batch_size * train.grad_accum })}>
              <NumberInput value={train.grad_accum} min={1} onChange={(v) => setTrain({ grad_accum: Math.max(1, Math.round(positive(v, 1))) })} />
            </Field>
            <Field label={t("train.maxSteps")}>
              <NumberInput value={train.max_steps} min={-1} onChange={(v) => setTrain({ max_steps: Math.round(positive(v, -1)) })} />
            </Field>
          </div>
          {draft.task === "sft" && (
            <Toggle checked={train.assistant_only_loss} onChange={(v) => setTrain({ assistant_only_loss: v })}>{t("train.assistantOnly")}</Toggle>
          )}
        </div>
      </Panel>

      <Group title={t("train.optim")}>
        <div className="grid three">
          <Field label={t("train.optimizer")} help={t("train.optimizerHelp")}>
            <Select value={train.optimizer} options={OPTIMIZERS} onChange={(v) => setTrain({ optimizer: v })} />
          </Field>
          <Field label={t("train.scheduler")}>
            <Select value={train.scheduler} options={SCHEDULERS} onChange={(v) => setTrain({ scheduler: v })} />
          </Field>
          {train.scheduler === "cosine_with_min_lr" && (
            <Field label={t("train.minLr")}><NumberInput value={train.min_lr_ratio} step={0.05} min={0} max={1} onChange={(v) => setTrain({ min_lr_ratio: positive(v, 0.1) })} /></Field>
          )}
          {train.scheduler === "cosine_with_restarts" && (
            <Field label={t("train.cycles")}><NumberInput value={train.lr_cycles} min={1} onChange={(v) => setTrain({ lr_cycles: Math.max(1, Math.round(positive(v, 2))) })} /></Field>
          )}
          <Field label={t("train.warmup")} help={t("train.warmupHelp")}>
            <NumberInput value={train.warmup_ratio} step={0.01} min={0} max={0.5} onChange={(v) => setTrain({ warmup_ratio: positive(v, 0) })} />
          </Field>
          <Field label={t("train.wd")}>
            <NumberInput value={train.weight_decay} step={0.01} min={0} onChange={(v) => setTrain({ weight_decay: positive(v, 0) })} />
          </Field>
          <Field label={t("train.clip")}>
            <NumberInput value={train.max_grad_norm} step={0.1} min={0} onChange={(v) => setTrain({ max_grad_norm: positive(v, 1) })} />
          </Field>
          <Field label="Adam β1"><NumberInput value={train.adam_beta1} step={0.01} min={0} max={1} onChange={(v) => setTrain({ adam_beta1: positive(v, 0.9) })} /></Field>
          <Field label="Adam β2"><NumberInput value={train.adam_beta2} step={0.001} min={0} max={1} onChange={(v) => setTrain({ adam_beta2: positive(v, 0.999) })} /></Field>
          <Field label="Adam ε">
            <input className="input mono" defaultValue={train.adam_epsilon} key={train.adam_epsilon}
              onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
              onBlur={(e) => { const v = Number(e.target.value); if (Number.isFinite(v) && v > 0) setTrain({ adam_epsilon: v }); else e.currentTarget.value = String(train.adam_epsilon); }} />
          </Field>
        </div>
      </Group>

      {draft.method !== "full" && adapters && (
        <Group title={t("train.loraPanel")} tag={draft.method === "qlora" ? "QLoRA" : "LoRA"}>
          <div className="stack">
            <div className="grid three">
              <Field label={t("train.loraR")}>
                <select className="select" value={lora.r} onChange={(e) => { const r = Number(e.target.value); setLora({ r, alpha: r * 2 }); }}>
                  {[4, 8, 16, 32, 64, 128, 256].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </Field>
              <Field label={t("train.loraAlpha")}><NumberInput value={lora.alpha} min={1} onChange={(v) => setLora({ alpha: Math.max(1, Math.round(positive(v, 32))) })} /></Field>
              <Field label={t("train.loraDropout")}><NumberInput value={lora.dropout} step={0.01} min={0} max={0.5} onChange={(v) => setLora({ dropout: positive(v, 0) })} /></Field>
              <Field label={t("train.targets")} help={t("train.targetsHelp")}>
                <input className="input mono" value={lora.target_modules} onChange={(e) => setLora({ target_modules: e.target.value })} />
              </Field>
              <Field label={t("train.bias")}>
                <Select value={lora.bias} options={["none", "lora_only", "all"]} onChange={(v) => setLora({ bias: v as LoraConfig["bias"] })} />
              </Field>
              <Field label={t("train.modulesToSave")} help={t("train.modulesToSaveHelp")}>
                <input className="input mono" value={lora.modules_to_save} placeholder="lm_head,embed_tokens" onChange={(e) => setLora({ modules_to_save: e.target.value })} />
              </Field>
              {draft.method === "qlora" && (
                <Field label={t("train.quant")}>
                  <Select value={lora.quant_type} options={["nf4", "fp4"]} onChange={(v) => setLora({ quant_type: v as LoraConfig["quant_type"] })} />
                </Field>
              )}
            </div>
            <div className="row wrap" style={{ gap: "10px 24px" }}>
              <Toggle checked={lora.rslora} onChange={(v) => setLora({ rslora: v })}>{t("train.rslora")}</Toggle>
              <Toggle checked={lora.dora} onChange={(v) => setLora({ dora: v })}>{t("train.dora")}</Toggle>
              {draft.method === "qlora" && <Toggle checked={lora.double_quant} onChange={(v) => setLora({ double_quant: v })}>{t("train.doubleQuant")}</Toggle>}
            </div>
          </div>
        </Group>
      )}

      <Group title={t("train.evalSave")}>
        <div className="stack">
          <div className="grid three">
            <Field label={t("train.evalSteps")} help={t("train.autoHelp")}>
              <NumberInput value={train.eval_steps} min={1} placeholder="auto" onChange={(v) => setTrain({ eval_steps: v && v > 0 ? Math.round(v) : null })} />
            </Field>
            <Field label={t("train.saveSteps")} help={t("train.autoHelp")}>
              <NumberInput value={train.save_steps} min={1} placeholder="auto" onChange={(v) => setTrain({ save_steps: v && v > 0 ? Math.round(v) : null })} />
            </Field>
            <Field label={t("train.keepCkpt")}>
              <NumberInput value={train.save_total_limit} min={1} onChange={(v) => setTrain({ save_total_limit: Math.max(1, Math.round(positive(v, 2))) })} />
            </Field>
            <Field label={t("train.logSteps")}>
              <NumberInput value={train.logging_steps} min={1} onChange={(v) => setTrain({ logging_steps: Math.max(1, Math.round(positive(v, 5))) })} />
            </Field>
            <Field label={t("train.early")} help={t("train.earlyHelp")}>
              <NumberInput value={train.early_stopping} min={0} onChange={(v) => setTrain({ early_stopping: Math.max(0, Math.round(positive(v, 0))) })} />
            </Field>
          </div>
          <Toggle checked={train.best_at_end || train.early_stopping > 0} disabled={train.early_stopping > 0} onChange={(v) => setTrain({ best_at_end: v })}>{t("train.best")}</Toggle>
          {(train.best_at_end || train.early_stopping > 0) && !hasEval && <Notice tone="warn">{t("train.needEval")}</Notice>}
        </div>
      </Group>

      <Group title={t("train.perf")}>
        <div className="stack">
          <div className="grid three">
            <Field label={t("train.precision")}>
              <Select value={train.precision} options={["auto", "bf16", "fp16", "fp32"]} onChange={(v) => setTrain({ precision: v as TrainConfig["precision"] })} />
            </Field>
            {attn && (
              <Field label={t("train.attention")} help={t("train.attentionHelp")}>
                <Select value={train.attention} options={["auto", "sdpa", "eager", "flash_attention_2"]} onChange={(v) => setTrain({ attention: v as TrainConfig["attention"] })} />
              </Field>
            )}
            <Field label={t("train.workers")}>
              <NumberInput value={train.workers} min={0} max={32} onChange={(v) => setTrain({ workers: Math.max(0, Math.round(positive(v, 0))) })} />
            </Field>
            <Field label={t("train.seed")}><NumberInput value={train.seed} onChange={(v) => setTrain({ seed: Math.round(positive(v, 42)) })} /></Field>
          </div>
          <div className="row wrap" style={{ gap: "10px 24px" }}>
            {family !== "kervyn" && (
              <Toggle checked={train.gradient_checkpointing} onChange={(v) => setTrain({ gradient_checkpointing: v })}>{t("train.gc")}</Toggle>
            )}
            {draft.task !== "embeddings" && draft.task !== "ocr" && <Toggle checked={train.group_by_length} onChange={(v) => setTrain({ group_by_length: v })}>{t("train.group")}</Toggle>}
          </div>
        </div>
      </Group>

      {draft.task === "ocr" && (
        <Group title={t("train.taskPanel")} tag={t("task.ocr")}>
          <div className="stack">
            <div className="grid three">
              <Field label={t("train.ocrSamples")} help={t("train.ocrSamplesHelp")}>
                <NumberInput value={train.ocr_eval_samples} min={0} onChange={(v) => setTrain({ ocr_eval_samples: Math.max(0, Math.round(positive(v, 0))) })} />
              </Field>
              {vlmLike && (
                <Field label={t("train.ocrMaxSide")} help={t("train.ocrMaxSideHelp")}>
                  <NumberInput value={train.ocr_max_side} min={256} step={64} onChange={(v) => setTrain({ ocr_max_side: Math.max(256, Math.round(positive(v, 1024))) })} />
                </Field>
              )}
            </div>
            {vlmLike && (
              <Field label={t("train.ocrPrompt")} help={t("train.ocrPromptHelp")}>
                <input className="input" value={train.ocr_prompt} placeholder="Transcribe el texto de la imagen." onChange={(e) => setTrain({ ocr_prompt: e.target.value })} />
              </Field>
            )}
            {family === "kervyn" && (
              <Toggle checked={train.ocr_augment} onChange={(v) => setTrain({ ocr_augment: v })}>{t("train.ocrAugment")}</Toggle>
            )}
          </div>
        </Group>
      )}

      {(draft.task === "sft" || draft.task === "embeddings" || draft.task === "classification") && (
        <Group title={t("train.taskPanel")} tag={t(`task.${draft.task}` as const)}>
          <div className="grid three">
            {draft.task === "sft" && (
              <Field label={t("train.neftune")} help={t("train.neftuneHelp")}>
                <NumberInput value={train.neftune} step={1} min={0} onChange={(v) => setTrain({ neftune: positive(v, 0) })} />
              </Field>
            )}
            {draft.task === "embeddings" && (
              <>
                <Field label={t("train.embedLoss")} help={t("train.embedLossHelp")}>
                  <Select value={train.embed_loss} options={EMBED_LOSSES} onChange={(v) => setTrain({ embed_loss: v })}
                    labels={{ auto: "auto", mnrl: "MNRL", cached_mnrl: t("train.lossCached"), symmetric_mnrl: t("train.lossSym"), cosent: "CoSENT", angle: "AnglE" }} />
                </Field>
                {train.embed_loss === "cached_mnrl" && (
                  <Field label={t("train.miniBatch")}>
                    <NumberInput value={train.mini_batch_size} min={1} onChange={(v) => setTrain({ mini_batch_size: Math.max(1, Math.round(positive(v, 32))) })} />
                  </Field>
                )}
                <Field label={t("train.matryoshka")} help={t("train.matryoshkaHelp")}>
                  <input className="input mono" value={train.matryoshka_dims} placeholder="768,512,256,128" onChange={(e) => setTrain({ matryoshka_dims: e.target.value })} />
                </Field>
              </>
            )}
            {draft.task === "classification" && (
              <Field label={t("train.smoothing")}>
                <NumberInput value={train.label_smoothing} step={0.05} min={0} max={0.5} onChange={(v) => setTrain({ label_smoothing: positive(v, 0) })} />
              </Field>
            )}
          </div>
        </Group>
      )}
    </>
  );
}

function OutputPanel() {
  const t = useT();
  const { draft, edit } = useStore();
  const go = useStore((s) => s.go);
  const hasHf = useSecret("hf_token");
  return (
    <Panel title={t("train.output")}>
      <div className="stack">
        <Field label={t("train.name")}>
          <input className="input" value={draft.name} onChange={(e) => edit((d) => ({ ...d, name: e.target.value }))} placeholder={t("train.namePh")} />
        </Field>
        {draft.method !== "full" && (
          <Toggle checked={draft.output.merge} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output, merge: v } }))}>{draft.task === "ocr" ? t("train.ocrMerge") : t("train.merge")}</Toggle>
        )}
        <Toggle checked={!!draft.output.push_to_hub} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output,
          push_to_hub: v ? { repo: d.output.push_to_hub?.repo ?? "", private: true } : null } }))}>{t("train.push")}</Toggle>
        {draft.output.push_to_hub && (
          <div className="stack tight">
            <Field label={t("train.repo")}>
              <input className="input mono" value={draft.output.push_to_hub.repo} placeholder={t("train.repoPh")}
                onChange={(e) => edit((d) => ({ ...d, output: { ...d.output, push_to_hub: { ...d.output.push_to_hub!, repo: e.target.value } } }))} />
            </Field>
            {draft.output.push_to_hub.repo.trim() && !draft.output.push_to_hub.repo.includes("/") && <span className="small muted">{t("train.repoHelp")}</span>}
            <Toggle checked={draft.output.push_to_hub.private} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output,
              push_to_hub: { ...d.output.push_to_hub!, private: v } } }))}>{t("train.private")}</Toggle>
          </div>
        )}
        {draft.output.push_to_hub && hasHf === false && (
          <Notice tone="warn">
            <div className="row between wrap">
              <span className="small">{t("train.pushNoToken")}</span>
              <button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button>
            </div>
          </Notice>
        )}
      </div>
    </Panel>
  );
}
