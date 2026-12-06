// Partes de los datos: conjuntos del Hub, ficheros o carpetas de este equipo y repositorios (o ficheros y carpetas de
// ellos), juntos en un solo entrenamiento. Las mismas reglas que el motor (engine/ket/data.py) y el núcleo (jobs.rs).

import { api } from "./api";
import { detect, typedRow } from "./datafmt";
import { EXAMPLES } from "./examples";
import type { DataPart, DataSource, DataSpec, Draft, FilePreview, Task } from "./types";

/** Lo que se sabe de una parte tras leer su vista previa. */
export interface PartSample { columns: string[]; rows: Record<string, unknown>[]; kind?: string }

/** Vista previa de una parte: columnas, unas filas y cuántas tiene (null si no se sabe). */
export interface PartPreview {
  columns: string[];
  rows: Record<string, unknown>[];
  total: number | null;
  note?: string | null;
  size_mb?: number;
  kind?: string;
  images?: FilePreview["images"];
}

/** Una parte con su origen ya resuelto. */
export type Part = DataPart & { source: DataSource };

const SOURCES: DataSource[] = ["local", "hub", "git"];
const known = (source: unknown): source is DataSource => SOURCES.includes(source as DataSource);

export function joinPath(base: string, rel: string): string {
  return `${base.replace(/[\\/]+$/, "")}/${rel.replace(/^[\\/]+/, "")}`;
}

function basename(path: string): string {
  return path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? path;
}

/** Las partes de unos datos, cada una con su origen: `parts` si trae alguna; si no, la única que forman `source`/`train`/
 *  `extensions`/`repo` (y `config`/`split` en el Hub), o ninguna si no hay `train`. Una parte sin origen es de antes: de un
 *  repositorio si trae `repo` y si no, del de `data.source`. Con `data.source` del Hub, una lista sin origen es de cuando el
 *  Hub no tenía partes y se ignora (igual que en el motor). */
export function dataParts(data: DataSpec): Part[] {
  const mirror: DataSource = known(data.source) ? data.source : "local";
  const listed = (data.parts ?? []).filter((p) => p && p.train);
  const legacy = mirror === "hub" && listed.length > 0 && !known(listed[0].source);
  if (listed.length && !legacy) {
    const fallback: DataSource = mirror === "hub" ? "local" : mirror;
    return listed.map((p) => ({ ...p, extensions: p.extensions ?? [], repo: p.repo ?? null, source: known(p.source) ? p.source : p.repo ? "git" : fallback }));
  }
  if (!data.train) return [];
  return [mirror === "hub"
    ? { source: "hub", train: data.train, extensions: [], repo: null, config: data.config ?? "", split: data.split || "train" }
    : { source: mirror, train: data.train, extensions: data.extensions ?? [], repo: data.repo ?? null }];
}

/** Pone las partes y el espejo (`source`, `train`, `extensions`, `repo` y en el Hub `config`/`split` = los de la primera).
 *  La evaluación del Hub es una partición del primer conjunto: si cambia el primero, o se pasa del Hub a otra cosa o al
 *  revés, se quita (una ruta no es un conjunto del Hub ni al contrario). */
export function withParts(data: DataSpec, parts: Part[]): DataSpec {
  const first = parts[0];
  if (!first) return { ...data, parts: [], train: "", extensions: [], repo: null, eval: data.source === "hub" ? "" : data.eval };
  const hub = first.source === "hub";
  const keepEval = data.source !== "hub" && !hub
    || (data.source === "hub" && hub && data.train === first.train && (data.config ?? "") === (first.config ?? ""));
  return {
    ...data, parts, source: first.source, train: first.train, extensions: first.extensions ?? [], repo: first.repo ?? null,
    ...(hub ? { config: first.config ?? "", split: first.split || "train" } : {}),
    eval: keepEval ? data.eval : "",
  };
}

/** Clave de una parte: su ruta o, en el Hub, el conjunto con su configuración y su partición (dos particiones del mismo
 *  conjunto son dos partes). */
export function partKey(part: DataPart): string {
  return part.source === "hub" ? `hub:${part.train}|${part.config ?? ""}|${part.split ?? ""}` : part.train;
}

/** Nombre para mostrar de una parte: el conjunto del Hub (con su configuración y su partición si no es `train`), el
 *  repositorio (y lo que se usa de él) o el nombre del fichero o la carpeta. */
export function partName(part: DataPart): string {
  if (part.source === "hub") return [part.train, ...[part.config, part.split].filter((v) => v && v !== "train")].join(" · ");
  if (!part.repo) return basename(part.train);
  return part.repo.path && part.repo.path !== "." ? `${part.repo.repo} · ${part.repo.path}` : part.repo.repo;
}

/** Nombre corto (el del resumen de los pasos). */
export function shortName(part: DataPart): string {
  if (part.source === "hub") return part.train.split("/").pop() ?? part.train;
  if (part.repo) return part.repo.repo.split("/").pop() ?? part.repo.repo;
  return basename(part.train);
}

/** Filas que se usan de una parte: las que tiene, con su tope si lo hay (null si no se sabe cuántas tiene). */
export function partRows(part: DataPart, total: number | null | undefined): number | null {
  if (total == null) return null;
  return part.max_rows ? Math.min(total, part.max_rows) : total;
}

/** El ejemplo de la lista de ejemplos al que corresponde una parte del Hub (la configuración «default» es la vacía), o null. */
export function exampleOf(task: Task, part: DataPart) {
  if (part.source !== "hub") return null;
  const plain = (c: string | undefined) => (c && c !== "default" ? c : "");
  return EXAMPLES[task]?.find((e) => e.id === part.train && plain(e.config) === plain(part.config) && e.split === (part.split || "train")) ?? null;
}

/** Filas de un conjunto del Hub según la lista de ejemplos (null si no es uno de ellos). */
export function exampleRows(task: Task, id: string, config: string | undefined, split: string | undefined): number | null {
  return exampleOf(task, { source: "hub", train: id, config, split, extensions: [], repo: null })?.rows ?? null;
}

/** Vista previa de una parte, venga de donde venga. Del Hub, el número de filas lo da el servidor de vistas previas; si no
 *  lo sabe y es uno de los conjuntos de ejemplo, el de la lista de ejemplos. */
export async function loadPartPreview(part: DataPart, task: Task): Promise<PartPreview> {
  if (part.source === "hub") {
    const p = await api.hfDatasetPreview(part.train, part.config || null, part.split || null);
    return { columns: p.columns, rows: p.rows, total: p.total ?? exampleRows(task, part.train, part.config, part.split) };
  }
  const p = await api.previewFile(part.train, 8, task, part.extensions);
  return { columns: p.columns, rows: p.rows, total: p.total_rows, note: p.note, size_mb: p.size_mb, kind: p.kind, images: p.images };
}

const CHAT = ["messages", "prompt_completion", "alpaca"];

/** Primera pareja de partes (por posición) que no se pueden juntar, o null. `formats`: el formato de cada parte (null si no se pudo deducir). */
export function incompatiblePair(task: Task, formats: (string | null)[]): [number, number] | null {
  const kind = (format: string | null): string | null => {
    if (!format) return null;
    if (task === "sft" || task === "cpt") return CHAT.includes(format) ? "chat" : format === "text" ? "text" : null;
    if (task === "embeddings" || task === "reranker") return format === "scored_pairs" ? "scored" : format === "pairs" || format === "triplets" ? "pairs" : null;
    return null;
  };
  let first = -1;
  for (let i = 0; i < formats.length; i++) {
    const k = kind(formats[i]);
    if (!k) continue;
    if (first < 0) { first = i; continue; }
    if (k !== kind(formats[first])) return [first, i];
  }
  return null;
}

/** Regla del motor: las partes se pueden juntar salvo texto con conversaciones (SFT/CPT) o pares puntuados con pares/tripletas. */
export function partsCompatible(task: Task, formats: (string | null)[]): boolean {
  return incompatiblePair(task, formats) === null;
}

/** Formato de cada parte como lo decide el motor (choose_format): el elegido vale si están todas sus columnas; si no, se
 *  detecta por su cuenta. En las demás partes, si lo que se detecta en ellas es de otro tipo que lo detectado en la
 *  primera (una puntuación, un negativo, conversaciones…), se leen como lo que son, igual que en el motor.
 *  `samples` va por la clave de cada parte (`partKey`). */
export function formatsOfParts(draft: Draft, parts: DataPart[], samples: Record<string, PartSample>): (string | null)[] {
  const mapped = Object.values(draft.data.columns ?? {}).filter(Boolean);
  const own = (s: PartSample) => detect(s.columns, typedRow(s), draft.task)?.format ?? null;
  const first = parts[0] ? samples[partKey(parts[0])] : undefined;
  const reference = first ? own(first) : null;
  return parts.map((p, i) => {
    const s = samples[partKey(p)];
    if (!s) return null;
    const mine = own(s);
    if (i > 0 && mine && reference && mine !== reference) return mine;
    if (draft.data.format && draft.data.format !== "auto" && mapped.every((c) => s.columns.includes(c))) return draft.data.format;
    return mine;
  });
}

/** Primera pareja de partes (con sus posiciones) que no se pueden juntar; null si hay una sola parte o todo encaja. */
export function partsConflictPair(draft: Draft, samples: Record<string, PartSample>): [number, number] | null {
  const parts = dataParts(draft.data);
  if (parts.length < 2) return null;
  return incompatiblePair(draft.task, formatsOfParts(draft, parts, samples));
}

/** Nombres de las dos partes que no se pueden juntar, o null. */
export function partsConflict(draft: Draft, samples: Record<string, PartSample>): { a: string; b: string } | null {
  const pair = partsConflictPair(draft, samples);
  if (!pair) return null;
  const parts = dataParts(draft.data);
  return { a: partName(parts[pair[0]]), b: partName(parts[pair[1]]) };
}
