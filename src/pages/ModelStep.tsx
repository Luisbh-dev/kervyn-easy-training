import { useEffect, useRef, useState } from "react";
import { BookOpen, Code2, ExternalLink, Layers, ListChecks, Lock, MessagesSquare, ScanText, Search, ShieldAlert } from "lucide-react";
import { api, openExternal } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { defaultTrain, estimateVram, fit, methodsFor, ocrFamily, qloraOk, recommendMethod, TASKS, usesAdapters } from "../lib/presets";
import { hubModelId } from "../lib/hubIds";
import { targetMemory } from "./TrainStep";
import * as f from "../lib/format";
import type { ModelSummary, Task } from "../lib/types";
import { Badge, Field, Leader, Notice, Panel, Spinner, Toggle } from "../components/ui";

const TASK_ICON = { sft: MessagesSquare, cpt: BookOpen, embeddings: Search, reranker: ListChecks, classification: Layers, ocr: ScanText };
// el color de familia de kervyn.ai: verde = generar texto (dev), morado = búsqueda (embed), azul = datos
const FAMILY = { sft: "dev", cpt: "dev", embeddings: "embed", reranker: "embed", classification: "data", ocr: "data" } as const;

export function ModelStep() {
  const t = useT();
  const { draft, edit, model, setModel, setStats, system, mode } = useStore();
  const advanced = mode === "advanced";
  const [query, setQuery] = useState("");
  const [kervyn, setKervyn] = useState<ModelSummary[] | null>(null);
  const [results, setResults] = useState<ModelSummary[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [custom, setCustom] = useState("");
  // error al elegir un modelo (de la lista o escrito): se enseña junto a donde se eligió
  const [pickError, setPickError] = useState<{ text: string; custom: boolean } | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  // el foco al buscador sin desplazar la página hasta él
  useEffect(() => { searchRef.current?.focus({ preventScroll: true }); }, []);
  // acepta «org/modelo» o un enlace de huggingface.co
  const customId = hubModelId(custom);

  useEffect(() => { api.hfKervyn().then(setKervyn).catch(() => setKervyn([])); }, []);

  useEffect(() => {
    setLoading(true);
    setError(null);
    const timer = setTimeout(() => {
      api.hfSearch(query, draft.task, 25)
        .then(setResults)
        .catch((e) => { setResults([]); setError(String(e)); })
        .finally(() => setLoading(false));
    }, query ? 350 : 0);
    return () => clearTimeout(timer);
  }, [query, draft.task]);

  const chooseTask = (task: Task) => {
    const methods = methodsFor(task, model);
    const method = methods.includes(draft.method) ? draft.method : methods[0];
    if (task !== draft.task) setStats(null); // la revisión de los datos era de otra tarea
    edit((d) => ({ ...d, task, method, train: { ...defaultTrain(task, method, model?.params ?? null), ocr_task: d.train.ocr_task } }));
  };

  const choose = async (id: string, fromCustom = false) => {
    // por si el modelo no existe: se vuelve a lo que había
    // solo se restaura una elección confirmada (con su ficha); si no, se vuelve a vacío
    const prevModel = useStore.getState().model;
    const prevId = prevModel && prevModel.id === useStore.getState().draft.model.id ? prevModel.id : "";
    setPickError(null);
    edit((d) => ({ ...d, model: { ...d.model, id } }));
    setModel(null);
    const seq = useStore.getState().draftSeq;
    // si mientras tanto se descartó o se abrió otro borrador, o se eligió otro modelo, lo que llegue se tira
    const current = () => useStore.getState().draftSeq === seq && useStore.getState().draft.model.id === id;
    try {
      const detail = await api.hfModel(id);
      if (!current()) return;
      setModel(detail);
      const memory = system?.gpus[0]?.memory_gb ?? null;
      const train = defaultTrain(draft.task, draft.method, detail.params);
      // sin QLoRA donde no puede funcionar (Mac, AMD, CPU)
      const method = recommendMethod(detail.params, draft.task, train, memory, detail,
        qloraOk(useStore.getState().draft.target, system, useStore.getState().envs));
      edit((d) => ({ ...d, method, train: { ...defaultTrain(d.task, method, detail.params), ocr_task: d.train.ocr_task },
        name: d.name || `${id.split("/").pop()?.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 24)}-${d.task}` }));
    } catch (e) {
      if (!current()) return;
      edit((d) => ({ ...d, model: { ...d.model, id: prevId } }));
      setModel(prevModel);
      setPickError({ text: String(e), custom: fromCustom });
    }
  };

  // familia OCR del modelo elegido (solo cuenta si la tarea es OCR)
  const family = draft.task === "ocr" ? ocrFamily(model) : null;
  const kervynOwn = !!model && model.id.startsWith("Kervyn-AI/");
  const visionOk = model?.pipeline === "image-to-text" || model?.pipeline === "image-text-to-text";
  // un Kervyn OCR que no es de Kervyn-AI trae su propio código: hay que dar permiso aunque estés en modo sencillo
  const needsRemoteCode = family === "kervyn" && !kervynOwn;

  const kervynForTask = (kervyn ?? []).filter((m) => m.tasks.includes(draft.task));
  const others = (results ?? []).filter((m) => !m.kervyn);

  return (
    <div className="stack loose">
      <Panel title={t("model.task")}>
        <div className="choices">
          {TASKS.map((task) => {
            const Icon = TASK_ICON[task];
            return (
              <button key={task} className={`choice ${draft.task === task ? "on" : ""}`} onClick={() => chooseTask(task)} aria-pressed={draft.task === task}>
                <span className="title"><Icon size={17} />{t(`task.${task}` as const)}<i className={`dot ${FAMILY[task]}`} style={{ marginLeft: "auto" }} /></span>
                <span className="desc">{t(`task.${task}.d` as const)}</span>
              </button>
            );
          })}
        </div>
      </Panel>

      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1.45fr) minmax(0, 1fr)", alignItems: "start" }}>
        <Panel title={t("model.pick")}>
          <div className="stack">
            <div className="search">
              <Search size={16} />
              <input className="input" placeholder={t("model.search")} value={query} onChange={(e) => setQuery(e.target.value)} ref={searchRef} />
            </div>
            {!query && kervynForTask.length > 0 && (
              <div className="stack tight">
                <span className="eyebrow">{t("model.kervynFirst")}</span>
                <div className="panel flush"><ModelRows models={kervynForTask} selected={draft.model.id} onPick={choose} /></div>
              </div>
            )}
            <div className="stack tight">
              <span className="eyebrow row">{query ? t("model.results") : t("model.popular")} {loading && <Spinner size={12} />}</span>
              {error && <Notice tone="danger"><span className="small">{error}</span></Notice>}
              <div className="panel flush" style={{ maxHeight: 420, overflow: "auto" }}>
                {others.length ? <ModelRows models={others} selected={draft.model.id} onPick={choose} /> : !loading && !error && <div className="empty small">{query.trim() ? t("model.none", { q: query.trim(), task: t(`task.${draft.task}` as const) }) : "—"}</div>}
              </div>
            </div>
            <div className="field">
              <label>{t("model.custom")}</label>
              <div className="row">
                <input className="input mono" placeholder={t("model.idPlaceholder")} value={custom} onChange={(e) => setCustom(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && customId && choose(customId, true)} />
                <button className="btn" disabled={!customId} onClick={() => customId && choose(customId, true)}>{t("model.use")}</button>
              </div>
              {pickError?.custom && <Notice tone="danger"><span className="small">{pickError.text}</span></Notice>}
            </div>
          </div>
        </Panel>

        <Panel title={t("model.selected")}>
          <div className="stack">
            {pickError && !pickError.custom && <Notice tone="danger"><span className="small">{pickError.text}</span></Notice>}
          {!draft.model.id ? <span className="muted small">—</span> : !model ? <span className="row small muted"><Spinner />{t("common.loading")}</span> : (
            <div className="stack">
              <div className="row between">
                <strong className="mono" style={{ wordBreak: "break-all" }}>{model.id}</strong>
                {model.kervyn && <Badge tone="ok">Kervyn</Badge>}
              </div>
              <div className="leaders">
                <Leader k={t("model.params")} v={f.params(model.params)} />
                <Leader k={t("model.license")} v={model.license ?? "—"} />
                <Leader k={t("model.arch")} v={model.architectures[0] ?? model.model_type ?? "—"} />
                <Leader k={t("model.size")} v={f.gb(model.size_gb)} />
                <Leader k="Hugging Face" v={`${f.compact(model.downloads)} ${t("common.downloads")}`} />
              </div>
              {/* OCR: un aviso según la familia del modelo */}
              {draft.task === "ocr" && family === "kervyn" && (
                kervynOwn
                  ? <Notice>{t("model.ocrKervyn")}</Notice>
                  : <Notice tone="warn">{t("model.ocrKervynOther")}</Notice>
              )}
              {draft.task === "ocr" && family === "seq2seq" && <Notice>{t("model.ocrSeq2seq")}</Notice>}
              {draft.task === "ocr" && family === "vlm" && (visionOk
                ? <Notice>{t("model.ocrVlm")}</Notice>
                : <Notice tone="warn">{t("model.ocrNoVision")}</Notice>)}
              {model.tasks.length > 0 && !model.tasks.includes(draft.task) && !(draft.task === "ocr" && family === "vlm") && (
                <Notice tone="warn">{t("model.taskMismatch", { task: t(`task.${draft.task}` as const) })}</Notice>
              )}
              {model.gated && <Notice tone="warn"><strong>{t("model.gated")}.</strong> {t("model.gatedHelp")}</Notice>}
              {draft.task === "sft" && !model.has_chat_template && <Notice>{t("model.noChat")}</Notice>}
              {(advanced || draft.model.trust_remote_code || needsRemoteCode) && (
                <Toggle checked={draft.model.trust_remote_code} onChange={(v) => edit((d) => ({ ...d, model: { ...d.model, trust_remote_code: v } }))}>
                  <span className="row"><Code2 size={14} />{t("model.trust")}</span>
                </Toggle>
              )}
              {draft.model.trust_remote_code && <Notice tone="warn"><span className="row"><ShieldAlert size={14} />{t("model.trustHelp")}</span></Notice>}
              {advanced && (
                <Field label={t("model.revision")} help={t("model.revisionHelp")}>
                  <input className="input mono" value={draft.model.revision ?? ""} placeholder="main"
                    onChange={(e) => edit((d) => ({ ...d, model: { ...d.model, revision: e.target.value.trim() || null } }))} />
                </Field>
              )}
              <button className="btn small" onClick={() => openExternal(`https://huggingface.co/${model.id}`)}>
                <ExternalLink size={14} />{t("model.open")}
              </button>
            </div>
          )}
          </div>
        </Panel>
      </div>
    </div>
  );
}

function ModelRows({ models, selected, onPick }: { models: ModelSummary[]; selected: string; onPick: (id: string) => void }) {
  const t = useT();
  const { draft } = useStore();
  const memory = targetMemory();
  // ni con el método que menos memoria gasta (QLoRA en modelos de lenguaje) cabe en la GPU elegida
  const tooBig = (params: number | null) => {
    if (!params || !memory) return false;
    const e = estimateVram(params, draft.task, usesAdapters(draft.task) ? "qlora" : "full", draft.train, 8);
    return fit(e?.total ?? null, memory) === "no";
  };
  return (
    <div className="model-list">
      {models.map((m) => (
        <button key={m.id} className={`model-row ${selected === m.id ? "on" : ""}`} title={m.id} onClick={() => onPick(m.id)} aria-pressed={selected === m.id}>
          <span className="id">{m.id}</span>
          <span className="meta">
            {m.kervyn && <Badge tone="ok">Kervyn</Badge>}
            {m.params != null && <Badge>{f.params(m.params)}</Badge>}
            {m.gated && <Badge tone="warn" title={t("model.gatedHelp")}><Lock size={11} />{t("model.license")}</Badge>}
            {tooBig(m.params) && <Badge tone="danger" title={t("train.fitNo")}>{t("train.noFit")}</Badge>}
            <Badge>↓ {f.compact(m.downloads)}</Badge>
          </span>
        </button>
      ))}
    </div>
  );
}
