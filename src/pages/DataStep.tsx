import { useEffect, useState } from "react";
import { Database, FileUp, FolderOpen } from "lucide-react";
import { api, pickFile } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { detect, EXAMPLE, FORMAT_FIELDS, FORMATS_FOR } from "../lib/datafmt";
import * as f from "../lib/format";
import { Badge, DataTable, Field, Notice, NumberInput, Panel, Segmented, Spinner } from "../components/ui";

interface Preview {
  columns: string[];
  rows: Record<string, unknown>[];
  total: number | null;
  note?: string | null;
  size_mb?: number;
}

export function DataStep() {
  const t = useT();
  const { draft, edit, setRows, mode } = useStore();
  const advanced = mode === "advanced";
  const data = draft.data;
  const [preview, setPreview] = useState<Preview | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hubId, setHubId] = useState(data.source === "hub" ? data.train : "");

  const setData = (change: Partial<typeof data>) => edit((d) => ({ ...d, data: { ...d.data, ...change } }));

  const load = async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const p = await api.previewFile(path);
      setPreview({ columns: p.columns, rows: p.rows, total: p.total_rows, note: p.note, size_mb: p.size_mb });
      setRows(p.total_rows);
      autoMap(p.columns, p.rows[0]);
    } catch (e) {
      setPreview(null);
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const loadHub = async () => {
    if (!hubId.includes("/")) return;
    setLoading(true);
    setError(null);
    try {
      const p = await api.hfDatasetPreview(hubId.trim(), data.config || null, data.split || null);
      setPreview({ columns: p.columns, rows: p.rows, total: null });
      setData({ source: "hub", train: hubId.trim(), config: p.config === "default" ? "" : p.config, split: p.split, eval: data.eval ? hubId.trim() : "" });
      setRows(null);
      autoMap(p.columns, p.rows[0]);
    } catch (e) {
      setPreview(null);
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  const autoMap = (columns: string[], row: Record<string, unknown> | undefined) => {
    const found = detect(columns, row, draft.task);
    setData({ format: found?.format ?? "auto", columns: found?.mapping ?? {} });
  };

  useEffect(() => {
    if (data.source === "local" && data.train && !preview) load(data.train);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (preview) autoMap(preview.columns, preview.rows[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft.task]);

  const choose = async (directory: boolean) => {
    const path = await pickFile(directory);
    if (!path) return;
    setData({ source: "local", train: path });
    load(path);
  };

  const formats = FORMATS_FOR[draft.task];
  const fields = FORMAT_FIELDS[data.format] ?? [];
  const detected = preview && formats.includes(data.format);

  return (
    <div className="stack loose">
      <Panel title={t("data.source")}>
        <div className="stack">
          <Segmented value={data.source} onChange={(source) => { setData({ source, train: "", eval: "" }); setPreview(null); }}
            options={[{ value: "local", label: t("data.local") }, { value: "hub", label: t("data.hub") }]} />
          {data.source === "local" ? (
            <div className="row wrap">
              <button className="btn primary" onClick={() => choose(false)}><FileUp size={15} />{t("data.file")}</button>
              {(draft.task === "cpt" || draft.task === "sft") && (
                <button className="btn" onClick={() => choose(true)}><FolderOpen size={15} />{t("data.folder")}</button>
              )}
              {data.train && <span className="mono small grow" title={data.train}>{data.train}</span>}
              {!data.train && <span className="small muted">{t("data.formats")}</span>}
            </div>
          ) : (
            <div className="grid" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(0, 1fr) minmax(0, 1fr) auto", alignItems: "end" }}>
              <Field label={t("data.hubId")}>
                <input className="input mono" placeholder="organización/conjunto" value={hubId} onChange={(e) => setHubId(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && loadHub()} />
              </Field>
              <Field label="config"><input className="input mono" value={data.config} onChange={(e) => setData({ config: e.target.value })} /></Field>
              <Field label="split"><input className="input mono" value={data.split} onChange={(e) => setData({ split: e.target.value })} /></Field>
              <button className="btn primary" onClick={loadHub} disabled={!hubId.includes("/")}><Database size={15} />{t("data.load")}</button>
            </div>
          )}
          {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        </div>
      </Panel>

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
                  onChange={(e) => setData({ format: e.target.value, columns: {} })} aria-label={t("data.format")}>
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
            <DataTable rows={preview.rows} columns={preview.columns} />
          </div>
        </Panel>
      )}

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
  const how = data.eval ? "separate" : "holdout";
  const pickEval = async () => {
    const path = await pickFile(false);
    if (path) setData({ eval: path });
  };
  return (
    <Panel title={t("data.eval")} hint={t("data.evalHelp")}>
      <div className="stack">
        <Field label={t("data.evalMode")}>
          <Segmented value={how} onChange={(v) => setData(v === "holdout" ? { eval: "" } : { eval: hub ? data.train : "", eval_split: data.eval_split || "validation" })}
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
            <button className="btn" onClick={pickEval}><FileUp size={15} />{t("data.evalPick")}</button>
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
