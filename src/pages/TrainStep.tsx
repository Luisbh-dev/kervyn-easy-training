import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { applyPreset, CAUSAL, estimateVram, fit, methodsFor, type Preset } from "../lib/presets";
import * as f from "../lib/format";
import type { Method, TrainConfig } from "../lib/types";
import { Badge, Field, Meter, Notice, NumberInput, Panel, Segmented, Toggle } from "../components/ui";

/** Memoria de la GPU donde se va a entrenar (la elegida en «Dónde» o la de esta máquina). */
export function targetMemory(): number | null {
  const { draft, system } = useStore.getState();
  const target = draft.target;
  if (target.kind === "local") return system?.gpus[0]?.memory_gb ?? null;
  return (target as { memory_gb?: number }).memory_gb ?? null;
}

export function TrainStep() {
  const t = useT();
  const { draft, edit, model } = useStore();
  const [advanced, setAdvanced] = useState(false);
  const [preset, setPreset] = useState<Preset>("balanced");
  const train = draft.train;
  const causal = CAUSAL.includes(draft.task);
  const memory = targetMemory();
  const setTrain = (change: Partial<TrainConfig>) => edit((d) => ({ ...d, train: { ...d.train, ...change } }));
  const estimate = estimateVram(model?.params ?? null, draft.task, draft.method, train, draft.lora.r);
  const status = fit(estimate?.total ?? null, memory);

  return (
    <div className="stack loose">
      <Panel title={t("train.method")}>
        <div className="choices">
          {methodsFor(draft.task).map((method: Method) => {
            const e = estimateVram(model?.params ?? null, draft.task, method, train, draft.lora.r);
            const s = fit(e?.total ?? null, memory);
            return (
              <button key={method} className={`choice ${draft.method === method ? "on" : ""}`} aria-pressed={draft.method === method}
                onClick={() => edit((d) => ({ ...d, method, train: { ...d.train, lr: method === "full" ? (causal ? 1e-5 : d.train.lr) : causal ? 2e-4 : d.train.lr } }))}>
                <span className="title">{t(`method.${method}` as const)}</span>
                <span className="desc">{t(`method.${method}.d` as const)}</span>
                {e && (
                  <span className="row">
                    <Badge>≈ {f.gb(e.total)}</Badge>
                    {s === "ok" && <Badge tone="ok">{t("train.fitOk")}</Badge>}
                    {s === "tight" && <Badge tone="warn">{t("train.fitTight")}</Badge>}
                    {s === "no" && <Badge tone="danger">{t("train.noFit")}</Badge>}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </Panel>

      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1.5fr) minmax(0, 1fr)", alignItems: "start" }}>
        <Panel title={t("train.basic")} actions={
          <Segmented value={preset} onChange={(p) => { setPreset(p); edit((d) => ({ ...d, train: applyPreset(d.train, d.task, p) })); }}
            options={[{ value: "fast", label: t("train.fast") }, { value: "balanced", label: t("train.balanced") }, { value: "quality", label: t("train.quality") }]} />
        }>
          <div className="stack">
            <div className="grid three">
              <Field label={t("train.epochs")} help={t("train.epochsHelp")}>
                <NumberInput value={train.epochs} min={0.1} step={0.5} onChange={(v) => setTrain({ epochs: v ?? 1 })} />
              </Field>
              <Field label={t("train.lr")}>
                <input className="input mono" value={train.lr} onChange={(e) => { const v = Number(e.target.value); if (Number.isFinite(v) && v > 0) setTrain({ lr: v }); }} />
              </Field>
              <Field label={t("train.maxLength")}>
                <select className="select" value={train.max_length} onChange={(e) => setTrain({ max_length: Number(e.target.value) })}>
                  {[128, 256, 512, 1024, 2048, 4096, 8192, 16384].map((n) => <option key={n} value={n}>{n.toLocaleString()}</option>)}
                </select>
              </Field>
              <Field label={t("train.batch")}>
                <NumberInput value={train.batch_size} min={1} onChange={(v) => setTrain({ batch_size: Math.max(1, Math.round(v ?? 1)) })} />
              </Field>
              <Field label={t("train.accum")} help={t("train.effective", { n: train.batch_size * train.grad_accum })}>
                <NumberInput value={train.grad_accum} min={1} onChange={(v) => setTrain({ grad_accum: Math.max(1, Math.round(v ?? 1)) })} />
              </Field>
              {draft.method !== "full" && (
                <Field label={t("train.loraR")}>
                  <select className="select" value={draft.lora.r} onChange={(e) => {
                    const r = Number(e.target.value);
                    edit((d) => ({ ...d, lora: { ...d.lora, r, alpha: r * 2 } }));
                  }}>
                    {[4, 8, 16, 32, 64, 128].map((n) => <option key={n} value={n}>{n}</option>)}
                  </select>
                </Field>
              )}
            </div>
            {draft.task === "sft" && (
              <Toggle checked={train.assistant_only_loss} onChange={(v) => setTrain({ assistant_only_loss: v })}>{t("train.assistantOnly")}</Toggle>
            )}
            <button className="btn ghost small" style={{ alignSelf: "flex-start" }} onClick={() => setAdvanced(!advanced)} aria-expanded={advanced}>
              {advanced ? <ChevronDown size={14} /> : <ChevronRight size={14} />}{t("train.advanced")}
            </button>
            {advanced && (
              <div className="grid three fade-in">
                <Field label={t("train.scheduler")}>
                  <select className="select" value={train.scheduler} onChange={(e) => setTrain({ scheduler: e.target.value })}>
                    {["cosine", "linear", "constant_with_warmup"].map((s) => <option key={s}>{s}</option>)}
                  </select>
                </Field>
                <Field label={t("train.warmup")}>
                  <NumberInput value={train.warmup_ratio} step={0.01} min={0} max={0.5} onChange={(v) => setTrain({ warmup_ratio: v ?? 0 })} />
                </Field>
                <Field label={t("train.wd")}>
                  <NumberInput value={train.weight_decay} step={0.01} min={0} onChange={(v) => setTrain({ weight_decay: v ?? 0 })} />
                </Field>
                <Field label={t("train.precision")}>
                  <select className="select" value={train.precision} onChange={(e) => setTrain({ precision: e.target.value as TrainConfig["precision"] })}>
                    {["auto", "bf16", "fp16", "fp32"].map((p) => <option key={p}>{p}</option>)}
                  </select>
                </Field>
                <Field label={t("train.seed")}><NumberInput value={train.seed} onChange={(v) => setTrain({ seed: Math.round(v ?? 42) })} /></Field>
                <Field label={t("train.maxSteps")}><NumberInput value={train.max_steps} onChange={(v) => setTrain({ max_steps: Math.round(v ?? -1) })} /></Field>
                {draft.method !== "full" && (
                  <>
                    <Field label={t("train.loraAlpha")}>
                      <NumberInput value={draft.lora.alpha} min={1} onChange={(v) => edit((d) => ({ ...d, lora: { ...d.lora, alpha: Math.round(v ?? 32) } }))} />
                    </Field>
                    <Field label={t("train.loraDropout")}>
                      <NumberInput value={draft.lora.dropout} step={0.01} min={0} max={0.5} onChange={(v) => edit((d) => ({ ...d, lora: { ...d.lora, dropout: v ?? 0 } }))} />
                    </Field>
                    <Field label={t("train.targets")}>
                      <input className="input mono" value={draft.lora.target_modules} onChange={(e) => edit((d) => ({ ...d, lora: { ...d.lora, target_modules: e.target.value } }))} />
                    </Field>
                  </>
                )}
                <div style={{ gridColumn: "1 / -1" }}>
                  <Toggle checked={train.gradient_checkpointing} onChange={(v) => setTrain({ gradient_checkpointing: v })}>{t("train.gc")}</Toggle>
                </div>
              </div>
            )}
          </div>
        </Panel>

        <div className="stack">
          <Panel title={t("train.memory")} hint={memory ? t("train.memoryOf", { gb: f.gb(memory, 0) }) : undefined}>
            {!estimate ? <span className="small muted">{t("train.fitUnknown")}</span> : (
              <div className="stack">
                <div className="row between">
                  <span className="stat"><span className="value">≈ {f.gb(estimate.total)}</span></span>
                  {status === "ok" && <Badge tone="ok">{t("train.fitOk")}</Badge>}
                  {status === "tight" && <Badge tone="warn">{t("train.fitTight")}</Badge>}
                  {status === "no" && <Badge tone="danger">{t("train.noFit")}</Badge>}
                </div>
                {memory && <Meter value={estimate.total / memory} tone={status === "ok" ? "ok" : status === "tight" ? "warn" : "danger"} />}
                {status === "no" && <Notice tone="danger">{t("train.fitNo")}</Notice>}
                <div className="leaders small">
                  <div className="leader"><span className="k">pesos</span><span className="dots" /><span className="v">{f.gb(estimate.weights)}</span></div>
                  <div className="leader"><span className="k">gradientes + optimizador</span><span className="dots" /><span className="v">{f.gb(estimate.optimizer)}</span></div>
                  <div className="leader"><span className="k">activaciones</span><span className="dots" /><span className="v">{f.gb(estimate.activations)}</span></div>
                </div>
              </div>
            )}
          </Panel>

          <Panel title={t("train.output")}>
            <div className="stack">
              <Field label={t("train.name")}>
                <input className="input" value={draft.name} onChange={(e) => edit((d) => ({ ...d, name: e.target.value }))} placeholder="mi-ajuste" />
              </Field>
              {draft.method !== "full" && (
                <Toggle checked={draft.output.merge} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output, merge: v } }))}>{t("train.merge")}</Toggle>
              )}
              <Toggle checked={!!draft.output.push_to_hub} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output,
                push_to_hub: v ? { repo: d.output.push_to_hub?.repo ?? "", private: true } : null } }))}>{t("train.push")}</Toggle>
              {draft.output.push_to_hub && (
                <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1fr) auto", alignItems: "end" }}>
                  <Field label={t("train.repo")}>
                    <input className="input mono" value={draft.output.push_to_hub.repo} placeholder="usuario/mi-modelo"
                      onChange={(e) => edit((d) => ({ ...d, output: { ...d.output, push_to_hub: { ...d.output.push_to_hub!, repo: e.target.value } } }))} />
                  </Field>
                  <Toggle checked={draft.output.push_to_hub.private} onChange={(v) => edit((d) => ({ ...d, output: { ...d.output,
                    push_to_hub: { ...d.output.push_to_hub!, private: v } } }))}>{t("train.private")}</Toggle>
                </div>
              )}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
