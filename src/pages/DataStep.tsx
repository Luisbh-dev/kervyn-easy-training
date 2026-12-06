import { useEffect, useState, type ReactNode } from "react";
import { Database, ExternalLink, FileUp, FolderOpen, Upload } from "lucide-react";
import { api, onFileDrop, openExternal, pickFile } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { detect, EXAMPLE, FORMAT_FIELDS, FORMATS_FOR } from "../lib/datafmt";
import { EXAMPLES, type ExampleDataset } from "../lib/examples";
import { ocrFamily, overShare, suggestLength } from "../lib/presets";
import * as f from "../lib/format";
import type { DataSpec, FilePreview } from "../lib/types";
import { GitSource, type GitChoice } from "../components/GitSource";
import { Badge, DataTable, Field, Notice, NumberInput, Panel, Segmented, Spinner, Stat } from "../components/ui";

interface Preview {
  columns: string[];
  rows: Record<string, unknown>[];
  total: number | null;
  note?: string | null;
  size_mb?: number;
  kind?: string;
  images?: FilePreview["images"];
}

export function DataStep() {
  const t = useT();
  const { draft, edit, setRows, mode, stats, setStats, lang, model } = useStore();
  const advanced = mode === "advanced";
  const data = draft.data;
  const [preview, setPreview] = useState<Preview | null>(null);
  const [loading, setLoading] = useState(false);
  const [checking, setChecking] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hubId, setHubId] = useState(data.source === "hub" ? data.train : "");

  const setData = (change: Partial<DataSpec>) => edit((d) => ({ ...d, data: { ...d.data, ...change } }));

  /** Revisión del fichero entero (en el núcleo, sin Python). */
  const check = (path: string) => {
    setStats(null);
    setChecking(true);
    const { task, data: spec } = useStore.getState().draft;
    api.dataStats(path, task, spec.extensions ?? [], spec.columns).then(setStats).catch(() => setStats(null)).finally(() => setChecking(false));
  };

  const load = async (path: string, recheck = true) => {
    setLoading(true);
    setError(null);
    try {
      const { task, data: spec } = useStore.getState().draft;
      const p = await api.previewFile(path, 8, task, spec.extensions ?? []);
      setPreview({ columns: p.columns, rows: p.rows, total: p.total_rows, note: p.note, size_mb: p.size_mb, kind: p.kind, images: p.images });
      setRows(p.total_rows);
      autoMap(p.columns, p.rows[0]);
      if (recheck) check(path);
    } catch (e) {
      setPreview(null);
      setStats(null);
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const loadHub = async (id = hubId.trim(), config = data.config, split = data.split, rows: number | null = null) => {
    if (!id.includes("/")) return;
    setLoading(true);
    setError(null);
    setStats(null);
    try {
      const p = await api.hfDatasetPreview(id, config || null, split || null);
      setPreview({ columns: p.columns, rows: p.rows, total: rows });
      const current = useStore.getState().draft.data;
      setData({ source: "hub", train: id, config: p.config === "default" ? "" : p.config, split: p.split, eval: current.eval ? id : "" });
      setRows(rows);
      autoMap(p.columns, p.rows[0]);
    } catch (e) {
      setPreview(null);
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const autoMap = (columns: string[], row: Record<string, unknown> | undefined) => {
    const found = detect(columns, row, useStore.getState().draft.task);
    setData({ format: found?.format ?? "auto", columns: found?.mapping ?? {} });
  };

  const pickLocal = (path: string) => {
    // al cambiar de origen (p. ej., soltar una carpeta tras un ejemplo de fórmulas), lo que hay en las imágenes vuelve a deducirse
    const changed = useStore.getState().draft.data.source !== "local";
    edit((d) => ({ ...d, data: { ...d.data, source: "local", train: path, eval: "", max_rows: null, extensions: [], repo: null },
      train: changed ? { ...d.train, ocr_task: "auto" } : d.train }));
    setPreview(null);
    load(path);
  };

  /** Lo que eligió el selector de repositorios: una carpeta o un fichero ya descargado, que desde aquí es como uno local. */
  const pickGit = (choice: GitChoice) => {
    setData({ source: "git", train: choice.path, eval: "", extensions: choice.kind === "repo" ? choice.extensions : [], repo: choice.origin, max_rows: null });
    setPreview(null);
    load(choice.path);
  };

  /** OCR con un fichero propio: la revisión depende de qué columna es la imagen y cuál el texto; si se cambian a mano, se repite. */
  const recheckMapping = () => {
    const current = useStore.getState().draft;
    if (current.task === "ocr" && current.data.source !== "hub" && current.data.train) check(current.data.train);
  };

  const pickExample = (example: ExampleDataset) => {
    setHubId(example.id);
    edit((d) => ({ ...d, train: { ...d.train, ocr_task: example.ocrTask ?? "auto" } }));
    setData({ source: "hub", eval: "", max_rows: example.maxRows });
    loadHub(example.id, example.config, example.split, example.rows);
  };

  useEffect(() => {
    if ((data.source === "local" || data.source === "git") && data.train && !preview) load(data.train, !useStore.getState().stats);
    if (data.source === "hub" && data.train && !preview) loadHub(data.train, data.config, data.split, useStore.getState().rows);
    // arrastrar y soltar un fichero sobre la ventana
    const stop = onFileDrop((paths) => { if (paths[0]) pickLocal(paths[0]); }, setDropping);
    return () => { stop.then((u) => u()); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // al cambiar de tarea se vuelven a mapear las columnas (la revisión de los datos la limpia ModelStep y se rehace al montar)
  useEffect(() => {
    if (preview) autoMap(preview.columns, preview.rows[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft.task]);

  // en el modo sencillo, la longitud máxima se ajusta sola a los datos
  const suggestion = suggestLength(stats, draft.task);
  useEffect(() => {
    if (mode === "simple" && suggestion && suggestion !== draft.train.max_length) {
      edit((d) => ({ ...d, train: { ...d.train, max_length: suggestion } }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suggestion, mode]);

  const choose = async (directory: boolean) => {
    const path = await pickFile(directory, ocr);
    if (path) pickLocal(path);
  };

  const ocr = draft.task === "ocr";
  const isFile = preview?.kind !== "images" && data.source !== "hub";
  // en una tabla de Hugging Face la imagen llega como objeto con una URL (`src`)
  const imageColumn = data.columns.image || (preview?.columns.includes("image") ? "image" : "");
  const hubImages = ocr && data.source === "hub" && imageColumn && preview
    ? preview.rows.slice(0, 6).map((row, i) => {
        const cell = row[imageColumn] as { src?: string } | string | null | undefined;
        const textColumn = data.columns.text || "text";
        return { name: `#${i + 1}`, text: String(row[textColumn] ?? ""), src: cell && typeof cell === "object" && cell.src ? cell.src : null };
      })
    : [];
  const gallery = ocr ? (data.source === "hub" ? hubImages : preview?.images ?? []) : [];

  const formats = FORMATS_FOR[draft.task];
  const fields = FORMAT_FIELDS[data.format] ?? [];
  const detected = preview && formats.includes(data.format);

  return (
    <div className="stack loose">
      <Panel title={t("data.source")}>
        <div className="stack">
          <Segmented value={data.source} onChange={(source) => { edit((d) => ({ ...d, data: { ...d.data, source, train: "", eval: "", extensions: [], repo: null }, train: { ...d.train, ocr_task: "auto" } })); setPreview(null); }}
            options={[{ value: "local", label: t("data.local") }, { value: "hub", label: t("data.hub") }, { value: "git", label: t("data.git") }]} />
          {data.source === "local" ? (
            <div className="row wrap">
              {ocr ? (
                <>
                  <button className="btn primary" onClick={() => choose(true)}><FolderOpen size={15} />{t("data.images")}</button>
                  <button className="btn" onClick={() => choose(false)}><FileUp size={15} />{t("data.imagesFile")}</button>
                </>
              ) : (
                <>
                  <button className="btn primary" onClick={() => choose(false)}><FileUp size={15} />{t("data.file")}</button>
                  {(draft.task === "cpt" || draft.task === "sft") && (
                    <button className="btn" onClick={() => choose(true)}><FolderOpen size={15} />{t("data.folder")}</button>
                  )}
                </>
              )}
              {data.train && <span className="mono small grow" title={data.train}>{data.train}</span>}
              {!data.train && <span className="small muted">{ocr ? `${t("data.imagesHelp")} ${t("data.dropHint")}` : `${t("data.formats")} ${t("data.dropHint")}`}</span>}
            </div>
          ) : data.source === "git" ? (
            <div className="stack">
              <GitSource task={draft.task} value={data.repo} onPick={pickGit} />
              {data.train && <span className="mono small" title={data.train}>{data.train}</span>}
            </div>
          ) : (
            <div className="grid" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1fr) auto", alignItems: "end" }}>
              <Field label={t("data.hubId")}>
                <input className="input mono" placeholder="organización/conjunto" value={hubId} onChange={(e) => setHubId(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && loadHub()} />
              </Field>
              <Field label="config"><input className="input mono" value={data.config} onChange={(e) => setData({ config: e.target.value })} /></Field>
              <Field label="split"><input className="input mono" value={data.split} onChange={(e) => setData({ split: e.target.value })} /></Field>
              <button className="btn primary" onClick={() => loadHub()} disabled={!hubId.includes("/")}><Database size={15} />{t("data.load")}</button>
            </div>
          )}
          {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
          {!advanced && data.max_rows && (
            <Notice>
              <div className="row between wrap">
                <span className="small">{t("data.limit", { n: data.max_rows.toLocaleString() })}</span>
                <button className="btn small" onClick={() => setData({ max_rows: null })}>{t("data.useAll")}</button>
              </div>
            </Notice>
          )}
        </div>
      </Panel>

      {ocr && (
        <Panel title={t("data.ocrWhat")}>
          <div className="stack">
            <Field label={t("data.ocrWhat")} help={t("data.ocrWhatHelp")}>
              <Segmented value={draft.train.ocr_task} onChange={(ocr_task) => edit((d) => ({ ...d, train: { ...d.train, ocr_task } }))}
                options={[{ value: "auto", label: t("data.ocrAuto") }, { value: "text", label: t("data.ocrText") },
                  { value: "table", label: t("data.ocrTable") }, { value: "formula", label: t("data.ocrFormula") }]} />
            </Field>
            {ocrFamily(model) === "kervyn" && <Notice><span className="small">{t("data.ocrCrops")}</span></Notice>}
            {data.train && preview && isFile && draft.target.kind !== "local" && <Notice><span className="small">{t("data.ocrUpload")}</span></Notice>}
          </div>
        </Panel>
      )}

      {dropping && <div className="drop-zone" aria-live="polite"><Upload size={28} />{t("data.drop")}</div>}

      {!data.train && !loading && EXAMPLES[draft.task] && (
        <Panel title={t("examples.title")} hint={t("examples.help")}>
          <div className="choices">
            {EXAMPLES[draft.task]!.map((example) => (
              <div key={`${example.id}-${example.config}`} className="choice" style={{ cursor: "default" }}>
                <span className="name">{example.id}{example.config ? ` · ${example.config}` : ""}</span>
                <span className="desc">{example.about[lang === "en" ? 1 : 0]}</span>
                <span className="row wrap">
                  <Badge tone="ink">{example.lang.toUpperCase()}</Badge>
                  <Badge>{t("data.rows", { n: f.compact(example.rows) })}</Badge>
                </span>
                {example.ocrTask && <span className="small muted">{t("examples.ocrTask")}</span>}
                <span className="row">
                  <button className="btn small primary" onClick={() => pickExample(example)}><Database size={14} />{t("examples.use")}</button>
                  <button className="btn small ghost" onClick={() => openExternal(`https://huggingface.co/datasets/${example.id}`)} aria-label="Hugging Face">
                    <ExternalLink size={14} />
                  </button>
                </span>
              </div>
            ))}
          </div>
        </Panel>
      )}

      {loading && <Spinner />}

      {preview && (
        <Panel title={t("data.preview")} actions={
          <div className="row">
            {preview.total != null && <Badge tone="ink">{t("data.rows", { n: preview.total.toLocaleString() })}</Badge>}
            {preview.size_mb != null && preview.size_mb > 0 && <Badge>{f.num(preview.size_mb, 1)} MB</Badge>}
          </div>
        }>
          <div className="stack">
            {preview.note && <span className="small muted">{preview.note}</span>}
            <div className="row wrap">
              <span className="label">{t("data.detected")}</span>
              {detected ? <Badge tone="ok">{data.format}</Badge> : <Badge tone="warn">{t("data.unknown")}</Badge>}
              {(advanced || !detected) && (
                <select className="select" style={{ width: 220 }} value={formats.includes(data.format) ? data.format : ""}
                  onChange={(e) => { setData({ format: e.target.value, columns: {} }); recheckMapping(); }} aria-label={t("data.format")}>
                  <option value="" disabled>—</option>
                  {formats.map((format) => <option key={format} value={format}>{format}</option>)}
                </select>
              )}
            </div>
            {fields.length > 0 && (advanced || !detected) && (
              <div className="stack tight">
                <span className="label">{t("data.mapping")}</span>
                <div className="grid four">
                  {fields.map((field) => {
                    const name = field.replace("?", "");
                    return (
                      <Field key={name} label={<span className="mono">{name}{field.endsWith("?") ? " (opcional)" : ""}</span>}>
                        <select className="select" value={data.columns[name] ?? ""} onChange={(e) => {
                          const columns = { ...data.columns };
                          if (e.target.value) columns[name] = e.target.value; else delete columns[name];
                          setData({ columns });
                          recheckMapping();
                        }}>
                          <option value="">—</option>
                          {preview.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                        </select>
                      </Field>
                    );
                  })}
                </div>
              </div>
            )}
            {gallery.length > 0 && (
              <div className="stack tight">
                <span className="label">{t("data.gallery")}</span>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))", gap: 10 }}>
                  {gallery.map((img, i) => (
                    <div key={`${img.name}-${i}`} className="stack tight" style={{ minWidth: 0 }}>
                      {img.src
                        ? <img src={img.src} alt={img.name} style={{ maxHeight: 120, maxWidth: "100%", objectFit: "contain", alignSelf: "flex-start" }} />
                        : <span className="small muted">{t("data.noThumb")}</span>}
                      <span className="mono small" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={img.name}>{img.name}</span>
                      <div className="small" style={{ whiteSpace: "pre-wrap", maxHeight: 54, overflow: "hidden", overflowWrap: "anywhere" }}>{img.text}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
            <DataTable rows={preview.rows} columns={preview.columns} />
          </div>
        </Panel>
      )}

      {(data.source === "local" || data.source === "git") && data.train && (checking || stats) && <DataCheck checking={checking} />}

      <div className="grid two">
        {advanced ? <EvalPanel /> : (
          <Panel title={t("data.eval")} hint={t("data.evalHelp")}>
            <span className="small">{t("data.simpleEval", { p: Math.round(data.eval_fraction * 100) })}</span>
          </Panel>
        )}
        <Panel title={t("data.expect")}>
          <pre className="console" style={{ margin: 0 }}>{EXAMPLE[draft.task]}</pre>
        </Panel>
      </div>
    </div>
  );
}

/** Modo avanzado: cómo evaluar (una parte apartada, un fichero o un split aparte), tope de filas y mensaje de sistema. */
function EvalPanel() {
  const t = useT();
  const { draft, edit } = useStore();
  const data = draft.data;
  const setData = (change: Partial<typeof data>) => edit((d) => ({ ...d, data: { ...d.data, ...change } }));
  const hub = data.source === "hub";
  // con un fichero o carpeta propios, «aparte» se queda elegido aunque todavía no se haya escogido nada
  const [separate, setSeparate] = useState(!!data.eval);
  const how = hub ? (data.eval ? "separate" : "holdout") : (separate || data.eval ? "separate" : "holdout");
  const ocr = draft.task === "ocr";
  const pickEval = async (directory: boolean) => {
    const path = await pickFile(directory, ocr);
    if (path) setData({ eval: path });
  };
  return (
    <Panel title={t("data.eval")} hint={t("data.evalHelp")}>
      <div className="stack">
        <Field label={t("data.evalMode")}>
          <Segmented value={how} onChange={(v) => { if (!hub) setSeparate(v === "separate"); setData(v === "holdout" ? { eval: "" } : { eval: hub ? data.train : "", eval_split: data.eval_split || "validation" }); }}
            options={[{ value: "holdout", label: t("data.evalHoldout") }, { value: "separate", label: hub ? t("data.evalSplit") : t("data.evalFile") }]} />
        </Field>
        {how === "holdout" && (
          <Field label={t("data.evalFraction")}>
            <div className="range">
              <input type="range" min={0} max={0.3} step={0.01} value={data.eval_fraction} onChange={(e) => setData({ eval_fraction: Number(e.target.value) })} />
              <span className="val">{Math.round(data.eval_fraction * 100)} %</span>
            </div>
          </Field>
        )}
        {how === "separate" && !hub && (
          <div className="row">
            <button className="btn" onClick={() => pickEval(false)}><FileUp size={15} />{t("data.evalPick")}</button>
            {ocr && <button className="btn" onClick={() => pickEval(true)}><FolderOpen size={15} />{t("data.images")}</button>}
            <span className="mono small grow" title={data.eval}>{data.eval ? f.basename(data.eval) : "—"}</span>
          </div>
        )}
        {how === "separate" && hub && (
          <Field label={t("data.evalSplitName")}>
            <input className="input mono" value={data.eval_split} onChange={(e) => setData({ eval_split: e.target.value, eval: data.train })} />
          </Field>
        )}
        <Field label={t("data.maxRows")} help={t("data.maxRowsHelp")}>
          <NumberInput value={data.max_rows} min={1} onChange={(v) => setData({ max_rows: v && v > 0 ? Math.round(v) : null })} />
        </Field>
        {draft.task === "sft" && (
          <Field label={t("data.system")} help={t("data.systemHelp")}>
            <textarea className="input" rows={3} value={data.system_prompt} onChange={(e) => setData({ system_prompt: e.target.value })} />
          </Field>
        )}
      </div>
    </Panel>
  );
}

/** Lo que se ve al revisar el fichero entero: números clave, avisos y la longitud recomendada. */
function DataCheck({ checking }: { checking: boolean }) {
  const t = useT();
  const { draft, edit, stats, mode } = useStore();
  if (checking || !stats) return <Panel title={t("check.title")}><div className="row"><Spinner /><span className="small muted">{t("check.running")}</span></div></Panel>;
  if (stats.note && !stats.rows) return <Panel title={t("check.title")}><span className="small muted">{stats.note}</span></Panel>;
  const task = draft.task;
  const length = draft.train.max_length;
  const suggestion = suggestLength(stats, task);
  const cut = task === "cpt" ? null : overShare(stats, length);
  const pct = (n: number) => f.num((n / Math.max(1, stats.rows)) * 100, n / Math.max(1, stats.rows) < 0.1 ? 1 : 0);
  const warnings: { tone: "warn" | "danger"; text: string; action?: ReactNode }[] = [];
  if (stats.invalid) warnings.push({ tone: "danger", text: t("check.invalid", { n: stats.invalid.toLocaleString() }) });
  if (task === "ocr" && stats.missing_images) warnings.push({ tone: "danger", text: t("check.missingImages", { n: stats.missing_images.toLocaleString() }) });
  if (task !== "cpt" && stats.rows < 50) warnings.push({ tone: "warn", text: t(task === "ocr" ? "check.fewImages" : "check.few", { n: stats.rows }) });
  if (stats.duplicates > Math.max(1, stats.rows * 0.01)) warnings.push({ tone: "warn", text: t("check.duplicates", { n: stats.duplicates.toLocaleString(), p: pct(stats.duplicates) }) });
  if (stats.empty) warnings.push({ tone: "warn", text: t(task === "ocr" ? "check.noText" : "check.empty", { n: stats.empty.toLocaleString() }) });
  if (task === "sft" && stats.no_reply) warnings.push({ tone: "warn", text: t("check.noReply", { n: stats.no_reply.toLocaleString() }) });
  if (cut != null && cut > 0.02) {
    warnings.push({ tone: "warn", text: t("check.truncated", { p: f.num(cut * 100, cut < 0.1 ? 1 : 0), len: length.toLocaleString() }),
      action: suggestion && suggestion > length ? <button className="btn small" onClick={() => edit((d) => ({ ...d, train: { ...d.train, max_length: suggestion } }))}>
        {t("check.use", { len: suggestion.toLocaleString() })}</button> : undefined });
  }
  if (task === "classification" && stats.label_kinds === 1) warnings.push({ tone: "danger", text: t("check.oneLabel") });
  if (task === "classification" && stats.labels.length > 1) {
    const [a, na] = stats.labels[0];
    const [b, nb] = stats.labels[stats.labels.length - 1];
    if (stats.label_kinds <= 12 && nb > 0 && na / nb > 10) warnings.push({ tone: "warn", text: t("check.imbalance", { a, na, b, nb }) });
  }
  return (
    <Panel title={<span className="row">{t("check.title")}{!stats.complete && <Badge tone="warn">{t("check.sample")}</Badge>}</span>} hint={t("check.approx")}>
      <div className="stack">
        <div className="figs">
          <Stat label={t(task === "ocr" ? "check.images" : "check.rows")} value={(task === "ocr" ? stats.images ?? stats.rows : stats.rows).toLocaleString()} detail={task === "sft" && stats.conversations ? `${f.num(stats.turns_mean, 1)} turnos de media` : undefined} />
          <Stat label={t(task === "ocr" ? "check.textTokens" : "check.tokens")} value={`≈ ${Math.round(stats.tokens_mean).toLocaleString()}`}
            detail={t("check.tokensDetail", { p50: stats.tokens_p50.toLocaleString(), p95: stats.tokens_p95.toLocaleString(), max: stats.tokens_max.toLocaleString() })} />
          <Stat label={t("check.repeated")} value={stats.duplicates.toLocaleString()} detail={stats.duplicates ? `${pct(stats.duplicates)} %` : undefined} />
          <Stat label={t("check.broken")} value={(stats.empty + stats.invalid).toLocaleString()} />
        </div>
        {warnings.map((w, i) => (
          <Notice key={i} tone={w.tone}><div className="row between wrap"><span className="small">{w.text}</span>{w.action}</div></Notice>
        ))}
        {!warnings.length && <Notice tone="ok"><span className="small">{t("check.good")}</span></Notice>}
        {suggestion && (mode === "simple"
          ? <span className="small muted">{t("check.applied", { len: suggestion.toLocaleString() })}</span>
          : suggestion !== length && !(cut != null && cut > 0.02) && (
            <div className="row wrap">
              <span className="small muted">{t("check.suggest", { len: suggestion.toLocaleString() })}</span>
              <button className="btn small" onClick={() => edit((d) => ({ ...d, train: { ...d.train, max_length: suggestion } }))}>{t("check.use", { len: suggestion.toLocaleString() })}</button>
            </div>
          ))}
        {task === "classification" && stats.labels.length > 0 && (
          <div className="stack tight">
            <span className="label">{t("check.labels", { n: stats.label_kinds })}</span>
            <div className="row wrap">{stats.labels.map(([label, n]) => <Badge key={label}>{label || "∅"} · {n.toLocaleString()}</Badge>)}</div>
          </div>
        )}
      </div>
    </Panel>
  );
}
