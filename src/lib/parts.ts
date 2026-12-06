// Partes de los datos: varios repositorios (o varios ficheros y carpetas de ellos) en un solo entrenamiento.
// Las mismas reglas que el motor (engine/ket/data.py) y el núcleo.

import { detect, typedRow } from "./datafmt";
import type { DataPart, DataSpec, Draft, Task } from "./types";

/** Lo que se sabe de una parte tras leer su vista previa. */
export interface PartSample { columns: string[]; rows: Record<string, unknown>[]; kind?: string }

export function joinPath(base: string, rel: string): string {
  return `${base.replace(/[\\/]+$/, "")}/${rel.replace(/^[\\/]+/, "")}`;
}

function basename(path: string): string {
  return path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? path;
}

/** Las partes de unos datos: `parts` si trae alguna; si no, la única de `train`/`extensions`/`repo` (ninguna si no hay `train`). */
export function dataParts(data: DataSpec): DataPart[] {
  if (data.source === "hub") return [];
  if (data.parts && data.parts.length) return data.parts;
  return data.train ? [{ train: data.train, extensions: data.extensions ?? [], repo: data.repo ?? null }] : [];
}

/** Pone las partes y el espejo (`train`, `extensions`, `repo` = la primera; vacíos si no hay ninguna). */
export function withParts(data: DataSpec, parts: DataPart[]): DataSpec {
  const first = parts[0];
  return { ...data, parts, train: first?.train ?? "", extensions: first?.extensions ?? [], repo: first?.repo ?? null };
}

/** Nombre para mostrar de una parte: repositorio (y lo que se usa de él) o el nombre de la carpeta. */
export function partName(part: DataPart): string {
  if (!part.repo) return basename(part.train);
  return part.repo.path && part.repo.path !== "." ? `${part.repo.repo} · ${part.repo.path}` : part.repo.repo;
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
 *  primera (una puntuación, un negativo, conversaciones…), se leen como lo que son, igual que en el motor. */
export function formatsOfParts(draft: Draft, parts: DataPart[], samples: Record<string, PartSample>): (string | null)[] {
  const mapped = Object.values(draft.data.columns ?? {}).filter(Boolean);
  const own = (s: PartSample) => detect(s.columns, typedRow(s), draft.task)?.format ?? null;
  const first = parts[0] ? samples[parts[0].train] : undefined;
  const reference = first ? own(first) : null;
  return parts.map((p, i) => {
    const s = samples[p.train];
    if (!s) return null;
    const mine = own(s);
    if (i > 0 && mine && reference && mine !== reference) return mine;
    if (draft.data.format && draft.data.format !== "auto" && mapped.every((c) => s.columns.includes(c))) return draft.data.format;
    return mine;
  });
}

/** Primera pareja de partes (con sus posiciones) que no se pueden juntar; null si no es un conjunto de varios repositorios o todo encaja. */
export function partsConflictPair(draft: Draft, samples: Record<string, PartSample>): [number, number] | null {
  if (draft.data.source !== "git") return null;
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
