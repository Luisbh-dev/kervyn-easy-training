import { useEffect, useRef, useState, type ReactNode } from "react";
import { Database, ExternalLink, Eye, FileUp, FolderOpen, GitBranch, HardDrive, Plus, RotateCw, Upload, X } from "lucide-react";
import { api, onFileDrop, openExternal, pickFile, pickFiles, type GitProvider } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { detect, EXAMPLE, FORMAT_FIELDS, FORMATS_FOR, typedRow } from "../lib/datafmt";
import { EXAMPLES, type ExampleDataset } from "../lib/examples";
import { ocrFamily, overShare, suggestLength } from "../lib/presets";
import * as f from "../lib/format";
import { dataParts, exampleOf, exampleRows, formatsOfParts, joinPath, loadPartPreview, partKey, partName, partRows, partsConflictPair, withParts, type Part, type PartPreview } from "../lib/parts";
import type { DataSource, DataSpec, Task } from "../lib/types";
import { GitSource, type GitChoice } from "../components/GitSource";
import { Badge, DataTable, Field, Notice, NumberInput, Panel, Segmented, Spinner, Stat } from "../components/ui";

/** Lo que se sabe de cada parte (por su clave): su vista previa o el error al leerla. */
interface PartInfo { loading: boolean; preview?: PartPreview; error?: string; missing?: boolean }

const ICONS = { hub: Database, git: GitBranch, local: HardDrive };

export function DataStep() {
  const t = useT();
  const { draft, edit, setRows, mode, stats, setStats, lang, model, gitlabHost, partSamples, setPartSample } = useStore();
  const advanced = mode === "advanced";
  const data = draft.data;
  const parts = dataParts(data);
  const keys = parts.map(partKey);
  const partsKey = keys.join("\n");
  // lo que revisa el núcleo: los ficheros, carpetas y repositorios (el Hub no), con qué ficheros de cada uno (la misma
  // ruta con otras extensiones son otros datos)
  const local = parts.filter((p) => p.source !== "hub");
  const checkKey = local.map((p) => `${p.train}|${p.extensions.join(",")}`).join("\n");
  const [infos, setInfos] = useState<Record<string, PartInfo>>({});
  const [selected, setSelected] = useState("");
  const [adding, setAdding] = useState(false);
  const [addFrom, setAddFrom] = useState<DataSource>(data.source ?? "local");
  const [dup, setDup] = useState(false);
  const [refetching, setRefetching] = useState<Record<string, boolean>>({});
  const [refetchErrors, setRefetchErrors] = useState<Record<string, string>>({});
  const [hubId, setHubId] = useState("");
  const [hubConfig, setHubConfig] = useState("");
  const [hubSplit, setHubSplit] = useState("");
  const [hubLoading, setHubLoading] = useState(false);
  const inflight = useRef(new Set<string>());
  const checkSeq = useRef(0);
  const checkedKey = useRef(stats ? checkKey : "");
  // la vista previa es la de la parte elegida (la primera por defecto)
  const activeKey = keys.includes(selected) ? selected : keys[0] ?? "";
  const activeIndex = keys.indexOf(activeKey);
  const activePart = parts[activeIndex] as Part | undefined;
  const activeInfo = infos[activeKey];
  const preview: PartPreview | null = activeInfo?.preview ?? null;
  const [checking, setChecking] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const setData = (change: Partial<DataSpec>) => edit((d) => ({ ...d, data: { ...d.data, ...change } }));

  /** Revisión de los ficheros, carpetas y repositorios juntos (en el núcleo, sin Python; el Hub no se revisa). */
  const check = () => {
    const { task, data: spec } = useStore.getState().draft;
    const current = dataParts(spec).filter((p) => p.source !== "hub");
    const seq = ++checkSeq.current;
    const draftSeq = useStore.getState().draftSeq;
    // si mientras tanto se descartó o se abrió otro borrador, el resultado no es de este
    const live = () => seq === checkSeq.current && useStore.getState().draftSeq === draftSeq;
    setStats(null);
    if (!current.length) { setChecking(false); return; }
    setChecking(true);
    api.dataStats(current.map((p) => ({ path: p.train, extensions: p.extensions })), task, spec.columns)
      .then((r) => { if (live()) setStats(r); })
      .catch(() => { if (live()) setStats(null); })
      .finally(() => { if (live()) setChecking(false); });
  };

  /** Carga la vista previa de una parte; si mientras tanto se quitó de la lista, el resultado se tira. */
  const loadPart = async (part: Part) => {
    const key = partKey(part);
    if (inflight.current.has(key)) return;
    inflight.current.add(key);
    const pending: PartInfo = { loading: true };
    setInfos((m) => ({ ...m, [key]: pending }));
    const stillThere = () => dataParts(useStore.getState().draft.data).some((x) => partKey(x) === key);
    try {
      const p = await loadPartPreview(part, useStore.getState().draft.task);
      if (stillThere()) {
        // el objeto se crea una vez, fuera de la función de actualización: React puede volver a aplicarla y, si cada vez
        // saliera un objeto nuevo, los efectos que dependen de la vista previa se repetirían sin fin
        const info: PartInfo = { loading: false, preview: p };
        setInfos((m) => ({ ...m, [key]: info }));
        setPartSample(key, { columns: p.columns, rows: p.rows, kind: p.kind });
      }
    } catch (e) {
      // una ruta que ya no existe falla con «(os error 2)» (o 3 en Windows); otros fallos (formato roto…) no se arreglan volviendo a bajar
      const text = String(e);
      if (stillThere()) {
        const info: PartInfo = { loading: false, error: text, missing: part.source !== "hub" && /\(os error [23]\)/.test(text) };
        setInfos((m) => ({ ...m, [key]: info }));
        setPartSample(key, null);
      }
    } finally {
      inflight.current.delete(key);
      if (!stillThere()) {
        setInfos((m) => { const { [key]: _gone, ...rest } = m; return rest; });
        setPartSample(key, null);
      }
    }
  };

  /** Un ejemplo con su `ocrTask` cuyo valor lo guardaba antes el borrador entero (global) en vez de la parte. */
  const legacyExample = (task: Task, global: string, p: Part) => {
    const ex = exampleOf(task, p);
    return !!ex?.ocrTask && !p.ocr_task && ex.ocrTask === global;
  };

  const setParts = (next: Part[]) => edit((d) => {
    // el valor global solo vuelve a «auto» si se quita el ejemplo de fórmulas de antes cuando era la única parte (un borrador
    // de antes solo podía tenerlo solo; con más partes el valor lo pudo elegir el usuario para sus propias imágenes)
    const before = dataParts(d.data);
    const dropped = before.length === 1 && next.length === 0 && legacyExample(d.task, d.train.ocr_task, before[0]);
    return { ...d, data: withParts(d.data, next), train: dropped ? { ...d.train, ocr_task: "auto" } : d.train };
  });

  /** Añade partes al final (las que ya estaban se avisan y no se repiten). La primera de la lista empieza sin tope de filas. */
  const addParts = (fresh: Part[]) => {
    const current = dataParts(useStore.getState().draft.data);
    const seen = new Set(current.map(partKey));
    const added: Part[] = [];
    for (const part of fresh) {
      const key = partKey(part);
      if (seen.has(key)) continue;
      seen.add(key);
      added.push(part);
    }
    setDup(added.length < fresh.length);
    if (!added.length) return;
    const first = current.length === 0;
    edit((d) => {
      // los ejemplos de antes con el valor global (fórmulas) lo pasan a su parte: lo de las nuevas no puede heredarlo
      // (solo con una parte: un borrador de antes no podía tener más; si hay varias, el valor es una elección del usuario)
      const legacy = !first && current.length === 1 && d.task === "ocr" && d.train.ocr_task !== "auto" && legacyExample(d.task, d.train.ocr_task, current[0]);
      let base = current;
      let data = first ? { ...d.data, max_rows: null } : d.data;
      if (legacy) base = [{ ...current[0], ocr_task: d.train.ocr_task as "text" | "table" | "formula" }];
      // el tope de filas que ponía un ejemplo era de todo el borrador: pasa a su parte para no recortar las partes nuevas
      if (!first && current.length === 1 && d.data.max_rows && !current[0].max_rows && exampleOf(d.task, current[0])) {
        base = [{ ...base[0], max_rows: d.data.max_rows }];
        data = { ...data, max_rows: null };
      }
      return { ...d, data: withParts(data, [...base, ...added]), train: legacy ? { ...d.train, ocr_task: "auto" } : d.train };
    });
    setAdding(false);
    setError(null);
    setSelected(partKey(added[0]));
  };

  const removePart = (key: string) => {
    setParts(dataParts(useStore.getState().draft.data).filter((p) => partKey(p) !== key));
    setInfos((m) => { const { [key]: _gone, ...rest } = m; return rest; });
    setRefetchErrors((m) => { const { [key]: _gone, ...rest } = m; return rest; });
    setDup(false);
  };

  /** Quita el tope de filas de una parte (un ejemplo del Hub lo trae para ir rápido). */
  const keepAllRows = (key: string) => setParts(dataParts(useStore.getState().draft.data).map((p) => (partKey(p) === key ? { ...p, max_rows: null } : p)));

  /** Una parte de un repositorio cuya carpeta ya no existe: se baja otra vez la misma rama y se cambia su ruta (y el commit). */
  const refetchPart = async (part: Part) => {
    const origin = part.repo;
    if (!origin) return;
    const key = partKey(part);
    setRefetching((m) => ({ ...m, [key]: true }));
    setRefetchErrors((m) => { const { [key]: _gone, ...rest } = m; return rest; });
    try {
      const address = origin.host && !/^https?:\/\//.test(origin.repo) ? `${origin.host.replace(/\/+$/, "")}/${origin.repo}` : origin.repo;
      const host = origin.provider === "gitlab" ? (gitlabHost || null) : null;
      const fetched = await api.gitFetch(origin.provider as GitProvider, host, address, origin.branch);
      const train = origin.path === "." ? fetched.path : joinPath(fetched.path, origin.path);
      const current = dataParts(useStore.getState().draft.data);
      if (!current.some((x) => partKey(x) === key)) return;
      const fresh: Part = { ...part, train, repo: { ...origin, commit: fetched.commit } };
      const next = current.map((x) => (partKey(x) === key ? fresh : x));
      setParts(next);
      setInfos((m) => { const { [key]: _gone, ...rest } = m; return rest; });
      setSelected((s) => (s === key ? partKey(fresh) : s));
      // con el mismo commit la ruta no cambia y la lista tampoco: se vuelve a cargar y revisar aquí, no en los efectos
      checkedKey.current = next.filter((x) => x.source !== "hub").map((x) => `${x.train}|${x.extensions.join(",")}`).join("\n");
      loadPart(fresh);
      check();
    } catch (e) {
      setRefetchErrors((m) => ({ ...m, [key]: String(e) }));
    } finally {
      setRefetching((m) => { const { [key]: _gone, ...rest } = m; return rest; });
    }
  };

  /** Un conjunto del Hub: se mira antes de añadirlo (que exista y qué configuración y partición tiene). */
  const addHub = async (id: string, config: string, split: string, extra: { maxRows?: number | null; ocrTask?: "text" | "table" | "formula" } = {}) => {
    if (!id.includes("/")) return;
    setHubLoading(true);
    setError(null);
    const seq = useStore.getState().draftSeq;
    try {
      const p = await api.hfDatasetPreview(id, config || null, split || null);
      // si mientras tanto se descartó o se abrió otro borrador, la parte no se añade a ese
      if (useStore.getState().draftSeq !== seq) return;
      // el ejemplo de fórmulas dice lo que hay en sus imágenes (su texto es LaTeX sin $$): solo para esa parte
      const part: Part = { source: "hub", train: id, config: p.config === "default" ? "" : p.config, split: p.split, extensions: [], repo: null,
        max_rows: extra.maxRows ?? null, ...(extra.ocrTask ? { ocr_task: extra.ocrTask } : {}) };
      const key = partKey(part);
      if (!dataParts(useStore.getState().draft.data).some((x) => partKey(x) === key)) {
        // ya está leída: se guarda para no pedirla otra vez
        const total = p.total ?? exampleRows(useStore.getState().draft.task, id, part.config, part.split);
        const info: PartInfo = { loading: false, preview: { columns: p.columns, rows: p.rows, total } };
        setInfos((m) => ({ ...m, [key]: info }));
        setPartSample(key, { columns: p.columns, rows: p.rows });
      }
      addParts([part]);
      setHubId("");
      setHubConfig("");
      setHubSplit("");
    } catch (e) {
      if (useStore.getState().draftSeq === seq) setError(String(e));
    } finally {
      setHubLoading(false);
    }
  };

  const autoMap = (columns: string[], row: Record<string, unknown> | undefined) => {
    const found = detect(columns, row, useStore.getState().draft.task);
    setData({ format: found?.format ?? "auto", columns: found?.mapping ?? {} });
  };

  const pickLocal = (paths: string[]) => addParts(paths.map((train) => ({ source: "local", train, extensions: [], repo: null })));

  /** Lo que eligió el selector de repositorios: una carpeta o un fichero ya descargado, que desde aquí es como uno local. */
  const pickGit = (choice: GitChoice) =>
    addParts([{ source: "git", train: choice.path, extensions: choice.kind === "repo" ? choice.extensions : [], repo: choice.origin }]);

  /** OCR con ficheros propios: la revisión depende de qué columna es la imagen y cuál el texto; si se cambian a mano, se repite. */
  const recheckMapping = () => {
    const current = useStore.getState().draft;
    if (current.task === "ocr" && dataParts(current.data).some((p) => p.source !== "hub")) check();
  };

  const pickExample = (example: ExampleDataset) => addHub(example.id, example.config, example.split, { maxRows: example.maxRows, ocrTask: example.ocrTask });

  // arrastrar y soltar uno o varios ficheros sobre la ventana: se añaden
  useEffect(() => {
    const stop = onFileDrop((paths) => { if (paths.length) pickLocal(paths); }, setDropping);
    return () => { stop.then((u) => u()); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // cada parte nueva carga su vista previa (al añadirla y al montar)
  useEffect(() => {
    parts.forEach((p) => { if (!infos[partKey(p)]) loadPart(p); });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [partsKey]);

  // las columnas que se asignan son las de la primera parte
  const firstPreview = infos[keys[0] ?? ""]?.preview;
  // se vuelve a asignar solo si cambia la primera parte o sus columnas (no por tener otro objeto con lo mismo), o la tarea
  const firstKey = firstPreview ? `${keys[0]}|${firstPreview.columns.join(",")}` : "";
  useEffect(() => {
    if (firstPreview) autoMap(firstPreview.columns, typedRow(firstPreview));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [firstKey, draft.task]);

  // filas: la suma de las partes (cada una con su tope) cuando se sabe cuántas tiene cada una
  // (depende de los números, no del objeto `infos`, que cambia sin que cambien ellos)
  const totals = parts.map((p, i) => partRows(p, infos[keys[i]]?.preview?.total));
  const rowsSum = parts.length > 0 && totals.every((n) => n != null) ? (totals as number[]).reduce((a, b) => a + b, 0) : null;
  useEffect(() => {
    if (useStore.getState().rows !== rowsSum) setRows(rowsSum);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rowsSum]);

  // revisión de los ficheros y repositorios juntos: al cambiar cuáles son (si al montar ya estaba hecha, no se repite)
  // sin ninguno (nada, o solo del Hub) se olvida la clave y la revisión: volver a añadir el mismo fichero revisa otra vez
  useEffect(() => {
    if (!local.length) {
      checkedKey.current = "";
      ++checkSeq.current;
      setChecking(false);
      if (useStore.getState().stats) setStats(null);
      return;
    }
    if (checkKey === checkedKey.current) return;
    checkedKey.current = checkKey;
    check();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [checkKey]);

  // ¿se pueden juntar las partes? Igual que el motor (columna elegida donde existe, detección por su cuenta si no); si no, NewJob no deja lanzar
  const formatsByPart = formatsOfParts(draft, parts, partSamples);
  const pair = partsConflictPair(draft, partSamples);

  // en el modo sencillo, la longitud máxima se ajusta sola a los datos
  const suggestion = suggestLength(stats, draft.task);
  useEffect(() => {
    if (mode === "simple" && suggestion && suggestion !== draft.train.max_length) {
      edit((d) => ({ ...d, train: { ...d.train, max_length: suggestion } }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suggestion, mode]);

  const choose = async (directory: boolean) => {
    const paths = await pickFiles(directory, ocr);
    if (paths.length) pickLocal(paths);
  };

  const ocr = draft.task === "ocr";
  const activeHub = activePart?.source === "hub";
  // en una tabla de Hugging Face la imagen llega como objeto con una URL (`src`)
  const imageColumn = preview ? (preview.columns.includes(data.columns.image ?? "") ? data.columns.image : preview.columns.includes("image") ? "image" : "") : "";
  const textColumn = preview && preview.columns.includes(data.columns.text ?? "") ? data.columns.text : "text";
  const hubImages = ocr && activeHub && imageColumn && preview
    ? preview.rows.slice(0, 6).map((row, i) => {
        const cell = row[imageColumn] as { src?: string } | string | null | undefined;
        return { name: `#${i + 1}`, text: String(row[textColumn] ?? ""), src: cell && typeof cell === "object" && cell.src ? cell.src : null };
      })
    : [];
  const gallery = ocr ? (activeHub ? hubImages : preview?.images ?? []) : [];

  const formats = FORMATS_FOR[draft.task];
  const fields = FORMAT_FIELDS[data.format] ?? [];
  // el formato y las columnas elegidos son los de la primera parte, aunque se esté viendo otra
  const mapPreview: PartPreview | null = firstPreview ?? null;
  const isFirst = activeIndex <= 0;
  const detected = mapPreview && formats.includes(data.format);
  const showExamples = !!EXAMPLES[draft.task] && (!parts.length || (adding && addFrom === "hub"));

  /** Qué se usa de una parte, en una línea. */
  const describe = (p: Part, info: PartInfo | undefined): string => {
    if (p.source === "hub") return t("parts.hub", { config: p.config || "default", split: p.split || "train" });
    const o = p.repo;
    if (!o) return p.train;
    if (o.path === ".") return t("parts.useAll", { ext: p.extensions.join(", ") });
    return t(draft.task === "ocr" && info?.preview?.kind === "images" ? "parts.useImages" : p.extensions.length ? "parts.useAll" : "parts.useFile", { path: o.path, ext: p.extensions.join(", ") });
  };

  return (
    <div className="stack loose">
      <Panel title={t("data.source")}>
        <div className="stack">
          {parts.length > 0 && (
            <div className="stack tight">
              <span className="label">{t("parts.title")}</span>
              <div className="panel flush">
                {parts.map((p, i) => {
                  const key = keys[i];
                  const info = infos[key];
                  const o = p.repo;
                  const Icon = ICONS[p.source];
                  const total = info?.preview?.total;
                  const capped = p.max_rows != null && p.max_rows > 0 && (total == null || total > p.max_rows);
                  return (
                    <div key={key} className={`part-row ${key === activeKey ? "on" : ""}`}>
                      <div className="stack tight" style={{ minWidth: 0 }}>
                        <div className="row wrap" style={{ alignItems: "center" }}>
                          <Icon size={14} aria-hidden="true" />
                          <span className="id" title={p.train}>{p.source === "hub" ? p.train : o ? `${o.repo} · ${o.branch}` : f.basename(p.train)}</span>
                          {o?.commit && <span className="small mono muted">{o.commit.slice(0, 7)}</span>}
                          {info?.loading && <Spinner />}
                          {total != null && <Badge tone="ink">{t("git.examples", { n: (partRows(p, total) ?? total).toLocaleString() })}</Badge>}
                        </div>
                        <span className="small muted" style={{ overflowWrap: "anywhere" }}>{describe(p, info)}</span>
                        {ocr && p.ocr_task === "formula" && <span className="small muted">{t("examples.ocrTask")}</span>}
                        {capped && (
                          <div className="row wrap" style={{ alignItems: "center" }}>
                            <span className="small">{total != null
                              ? t("parts.limit", { n: p.max_rows!.toLocaleString(), total: total.toLocaleString() })
                              : t("parts.limitSome", { n: p.max_rows!.toLocaleString() })}</span>
                            <button className="btn small" onClick={() => keepAllRows(key)}>{t("data.useAll")}</button>
                          </div>
                        )}
                        {info?.error && (
                          <div className="row wrap" style={{ alignItems: "center" }}>
                            <span className="small mono" style={{ color: "var(--critical)", overflowWrap: "anywhere" }}>{t(info.missing ? "parts.gone" : "parts.unreadable", { error: info.error })}</span>
                            {o && info.missing && <button className="btn small" disabled={refetching[key]} onClick={() => refetchPart(p)}><RotateCw size={13} />{t("git.refetch")}</button>}
                          </div>
                        )}
                        {refetchErrors[key] && <span className="small mono" style={{ color: "var(--critical)", overflowWrap: "anywhere" }}>{refetchErrors[key]}</span>}
                      </div>
                      <div className="row">
                        <button className="btn small ghost" onClick={() => setSelected(key)} aria-label={t("parts.show")} title={t("parts.show")} aria-pressed={key === activeKey}><Eye size={14} /></button>
                        <button className="btn small ghost" onClick={() => removePart(key)} aria-label={t("parts.remove")} title={t("parts.remove")}><X size={14} /></button>
                      </div>
                    </div>
                  );
                })}
              </div>
              {parts.length > 1 && <span className="small muted">{t("parts.firstNote")}</span>}
              {dup && <Notice tone="warn"><span className="small">{t("parts.dup")}</span></Notice>}
              {pair && (
                <Notice tone="danger">
                  <span className="small">{t(draft.task === "sft" || draft.task === "cpt" ? "parts.conflictSft" : "parts.conflictPairs", { a: partName(parts[pair[0]]), b: partName(parts[pair[1]]) })}</span>
                </Notice>
              )}
            </div>
          )}
          {parts.length > 0 && !adding ? (
            <div className="row"><button className="btn" onClick={() => { setAdding(true); setDup(false); setError(null); }}><Plus size={15} />{t("parts.addAnother")}</button></div>
          ) : (
            <div className="stack">
              {parts.length > 0 && (
                <div className="row between">
                  <span className="label">{t("parts.addFrom")}</span>
                  <button className="btn small ghost" onClick={() => { setAdding(false); setDup(false); setError(null); }}>{t("parts.cancel")}</button>
                </div>
              )}
              <Segmented value={addFrom} onChange={(v) => { setAddFrom(v); setDup(false); setError(null); }}
                options={[{ value: "local", label: t("data.local"), icon: ICONS.local }, { value: "hub", label: t("data.hub"), icon: ICONS.hub },
                  { value: "git", label: t("data.git"), icon: ICONS.git }]} />
              {addFrom === "local" && (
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
                  <span className="small muted grow">{ocr ? `${t("data.imagesHelp")} ${t("data.dropHint")}` : `${t("data.formats")} ${t("data.dropHint")}`}</span>
                </div>
              )}
              {addFrom === "hub" && (
                <div className="grid" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1fr) auto", alignItems: "end" }}>
                  <Field label={t("data.hubId")}>
                    <input className="input mono" placeholder="organización/conjunto" value={hubId} onChange={(e) => setHubId(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && addHub(hubId.trim(), hubConfig.trim(), hubSplit.trim())} />
                  </Field>
                  <Field label="config"><input className="input mono" placeholder="default" value={hubConfig} onChange={(e) => setHubConfig(e.target.value)} /></Field>
                  <Field label="split"><input className="input mono" placeholder="train" value={hubSplit} onChange={(e) => setHubSplit(e.target.value)} /></Field>
                  <button className="btn primary" onClick={() => addHub(hubId.trim(), hubConfig.trim(), hubSplit.trim())} disabled={!hubId.includes("/") || hubLoading}>
                    {hubLoading ? <Spinner /> : <Database size={15} />}{t(parts.length ? "parts.add" : "data.load")}
                  </button>
                </div>
              )}
              {addFrom === "git" && <GitSource task={draft.task} addLabel={t(parts.length ? "parts.add" : "examples.use")} onPick={pickGit} />}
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
            {parts.length > 1 && draft.train.ocr_task !== "auto" && <Notice><span className="small">{t("data.ocrGlobalNote")}</span></Notice>}
            {ocrFamily(model) === "kervyn" && <Notice><span className="small">{t("data.ocrCrops")}</span></Notice>}
            {local.some((p) => infos[partKey(p)]?.preview && infos[partKey(p)]?.preview?.kind !== "images") && draft.target.kind !== "local"
              && <Notice><span className="small">{t("data.ocrUpload")}</span></Notice>}
          </div>
        </Panel>
      )}

      {dropping && <div className="drop-zone" aria-live="polite"><Upload size={28} />{t("data.drop")}</div>}

      {showExamples && (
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
                  <button className="btn small primary" disabled={hubLoading} onClick={() => pickExample(example)}><Database size={14} />{t(parts.length ? "parts.add" : "examples.use")}</button>
                  <button className="btn small ghost" onClick={() => openExternal(`https://huggingface.co/datasets/${example.id}`)} aria-label="Hugging Face">
                    <ExternalLink size={14} />
                  </button>
                </span>
              </div>
            ))}
          </div>
        </Panel>
      )}

      {(hubLoading || activeInfo?.loading) && <Spinner />}

      {preview && (
        <Panel title={parts.length > 1 && activePart ? t("parts.previewOf", { name: partName(activePart) }) : t("data.preview")} actions={
          <div className="row">
            {preview.total != null && <Badge tone="ink">{t("data.rows", { n: preview.total.toLocaleString() })}</Badge>}
            {preview.size_mb != null && preview.size_mb > 0 && <Badge>{f.num(preview.size_mb, 1)} MB</Badge>}
          </div>
        }>
          <div className="stack">
            {preview.note && <span className="small muted">{preview.note}</span>}
            {isFirst ? (
              <>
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
                {parts.length > 1 && <span className="small muted">{t("parts.mapHint")}</span>}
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
                          {(mapPreview ?? preview).columns.map((c) => <option key={c} value={c}>{c}</option>)}
                        </select>
                      </Field>
                    );
                  })}
                </div>
              </div>
            )}
              </>
            ) : (
              <div className="stack tight">
                <div className="row wrap">
                  <span className="label">{t("data.detected")}</span>
                  {formatsByPart[activeIndex] ? <Badge tone="ok">{formatsByPart[activeIndex]}</Badge> : <Badge tone="warn">{t("data.unknown")}</Badge>}
                </div>
                <span className="small muted">{t("parts.mapOnFirst", { name: partName(parts[0]) })}</span>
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

      {local.length > 0 && (checking || stats) && <DataCheck checking={checking} hubSkipped={local.length < parts.length} />}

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
  // la evaluación sigue a la primera parte: del Hub, una partición de ese conjunto; si no, un fichero o carpeta propios
  const hub = data.source === "hub";
  const parts = dataParts(data);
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
          <Field label={t("data.evalSplitName")} help={parts.length > 1 ? t("parts.evalOfFirst", { name: partName(parts[0]) }) : undefined}>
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

/** Lo que se ve al revisar los datos: números clave, avisos y la longitud recomendada. `hubSkipped`: hay partes del Hub,
 *  que no se revisan aquí. */
function DataCheck({ checking, hubSkipped }: { checking: boolean; hubSkipped: boolean }) {
  const t = useT();
  const { draft, edit, stats, mode } = useStore();
  const skipped = hubSkipped ? <span className="small muted">{t("check.hubSkipped")}</span> : null;
  if (checking || !stats) return <Panel title={t("check.title")}><div className="row"><Spinner /><span className="small muted">{t("check.running")}</span></div></Panel>;
  if (stats.note && !stats.rows) return <Panel title={t("check.title")}><div className="stack tight"><span className="small muted">{stats.note}</span>{skipped}</div></Panel>;
  const task = draft.task;
  const length = draft.train.max_length;
  const suggestion = suggestLength(stats, task);
  const cut = task === "cpt" ? null : overShare(stats, length);
  const pct = (n: number) => f.num((n / Math.max(1, stats.rows)) * 100, n / Math.max(1, stats.rows) < 0.1 ? 1 : 0);
  const warnings: { tone: "warn" | "danger"; text: string; action?: ReactNode }[] = [];
  if (stats.invalid) warnings.push({ tone: "danger", text: t("check.invalid", { n: stats.invalid.toLocaleString() }) });
  if (task === "ocr" && stats.missing_images) warnings.push({ tone: "danger", text: t("check.missingImages", { n: stats.missing_images.toLocaleString() }) });
  if (task !== "cpt" && stats.rows < 50 && !hubSkipped) warnings.push({ tone: "warn", text: t(task === "ocr" ? "check.fewImages" : "check.few", { n: stats.rows }) });
  if (stats.duplicates > Math.max(1, stats.rows * 0.01)) warnings.push({ tone: "warn", text: t("check.duplicates", { n: stats.duplicates.toLocaleString(), p: pct(stats.duplicates) }) });
  if (stats.empty) warnings.push({ tone: "warn", text: t(task === "ocr" ? "check.noText" : "check.empty", { n: stats.empty.toLocaleString() }) });
  if (task === "sft" && stats.no_reply) warnings.push({ tone: "warn", text: t("check.noReply", { n: stats.no_reply.toLocaleString() }) });
  if (cut != null && cut > 0.02) {
    warnings.push({ tone: "warn", text: t("check.truncated", { p: f.num(cut * 100, cut < 0.1 ? 1 : 0), len: length.toLocaleString() }),
      action: suggestion && suggestion > length ? <button className="btn small" onClick={() => edit((d) => ({ ...d, train: { ...d.train, max_length: suggestion } }))}>
        {t("check.use", { len: suggestion.toLocaleString() })}</button> : undefined });
  }
  // con varias partes, una que el núcleo no pudo revisar (Parquet, JSON enorme) deja una nota aunque haya filas de las demás
  if (stats.note && stats.rows) warnings.push({ tone: "warn", text: t("check.partial", { note: stats.note }) });
  if (task === "classification" && stats.label_kinds === 1 && !hubSkipped) warnings.push({ tone: "danger", text: t("check.oneLabel") });
  if (task === "classification" && stats.labels.length > 1) {
    const [a, na] = stats.labels[0];
    const [b, nb] = stats.labels[stats.labels.length - 1];
    if (stats.label_kinds <= 12 && nb > 0 && na / nb > 10) warnings.push({ tone: "warn", text: t("check.imbalance", { a, na, b, nb }) });
  }
  return (
    <Panel title={<span className="row">{t("check.title")}{!stats.complete && <Badge tone="warn">{t("check.sample")}</Badge>}</span>} hint={t("check.approx")}>
      <div className="stack">
        {skipped}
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
