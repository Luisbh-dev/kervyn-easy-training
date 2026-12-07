// Formatos de datos por tarea (el motor hace lo mismo en engine/ket/data.py; aquí, para orientar en la pantalla).

import type { Key } from "./i18n";
import type { Task } from "./types";

export const FORMAT_FIELDS: Record<string, string[]> = {
  messages: ["messages"],
  prompt_completion: ["prompt", "completion", "system?"],
  alpaca: ["instruction", "input?", "output"],
  text: ["text"],
  pairs: ["anchor", "positive"],
  triplets: ["anchor", "positive", "negative"],
  scored_pairs: ["anchor", "positive", "label"],
  labeled: ["text", "label"],
  image_text: ["image", "text", "task?"],
};

export const FORMATS_FOR: Record<Task, string[]> = {
  sft: ["messages", "prompt_completion", "alpaca", "text"],
  cpt: ["text"],
  embeddings: ["pairs", "triplets", "scored_pairs"],
  reranker: ["pairs", "triplets", "scored_pairs"],
  classification: ["labeled"],
  ocr: ["image_text"],
};

/** Nombre legible de un formato («Pregunta y respuesta»); si no es uno conocido, su identificador. */
export function formatLabel(format: string | null | undefined, t: (key: Key) => string): string {
  if (!format) return "—";
  return format in FORMAT_FIELDS ? t(`fmt.${format}` as Key) : format;
}

const ROLES = ["messages", "prompt", "completion", "system", "instruction", "input", "output", "text", "anchor", "positive", "negative", "label", "image", "task"];
/** Nombre legible de una columna de un formato («Consulta» para anchor); si no es una conocida, su nombre. */
export function columnLabel(role: string, t: (key: Key) => string): string {
  return ROLES.includes(role) ? t(`col.${role}` as Key) : role;
}

const ALIASES: Record<string, string[]> = {
  messages: ["messages", "conversations", "conversation", "chat", "dialog", "turns"],
  system: ["system", "system_prompt"],
  prompt: ["prompt", "question", "query", "input_text", "user", "pregunta"],
  completion: ["completion", "response", "answer", "output", "assistant", "chosen", "respuesta", "target"],
  instruction: ["instruction", "instrucción", "instruccion"],
  input: ["input", "context", "contexto"],
  output: ["output", "response", "answer"],
  text: ["text", "content", "document", "body", "texto", "sentence"],
  anchor: ["anchor", "query", "question", "sentence1", "text1", "premise", "consulta"],
  positive: ["positive", "pos", "passage", "document", "answer", "sentence2", "text2", "hypothesis", "context", "pasaje"],
  negative: ["negative", "neg", "hard_negative", "negativo"],
  label: ["label", "labels", "score", "relevance", "class", "category", "etiqueta", "target"],
  image: ["image", "img", "imagen", "image_path", "image_file", "file_name", "filename", "file", "path", "src", "picture"],
  transcription: ["text", "transcription", "transcripcion", "transcripción", "ground_truth", "gt", "texto", "markdown", "latex", "formula", "ocr",
    "label", "target", "content", "answer", "caption"],
  ocr_task: ["task", "kind", "type", "tipo", "tarea"],
};

function find(columns: string[], role: string, taken: string[] = []): string | undefined {
  const lower = new Map(columns.map((c) => [c.toLowerCase(), c]));
  for (const alias of ALIASES[role]) {
    const hit = lower.get(alias);
    if (hit && !taken.includes(hit)) return hit;
  }
  return undefined;
}

export function detect(columns: string[], row: Record<string, unknown> | undefined, task: Task): { format: string; mapping: Record<string, string> } | null {
  if (task === "sft" || task === "cpt") {
    const messages = find(columns, "messages");
    if (task === "sft" && messages && Array.isArray(row?.[messages])) return { format: "messages", mapping: { messages } };
    const instruction = find(columns, "instruction");
    const output = find(columns, "output");
    if (task === "sft" && instruction && output) {
      const input = find(columns, "input", [instruction, output]);
      return { format: "alpaca", mapping: { instruction, output, ...(input ? { input } : {}) } };
    }
    const prompt = find(columns, "prompt");
    const completion = find(columns, "completion", prompt ? [prompt] : []);
    if (task === "sft" && prompt && completion) {
      const system = find(columns, "system");
      return { format: "prompt_completion", mapping: { prompt, completion, ...(system ? { system } : {}) } };
    }
    const text = find(columns, "text");
    if (text) return { format: "text", mapping: { text } };
  } else if (task === "embeddings" || task === "reranker") {
    const anchor = find(columns, "anchor");
    const positive = find(columns, "positive", anchor ? [anchor] : []);
    if (anchor && positive) {
      const label = find(columns, "label", [anchor, positive]);
      if (label && typeof row?.[label] === "number") return { format: "scored_pairs", mapping: { anchor, positive, label } };
      const negative = find(columns, "negative", [anchor, positive]);
      return negative ? { format: "triplets", mapping: { anchor, positive, negative } } : { format: "pairs", mapping: { anchor, positive } };
    }
  } else if (task === "classification") {
    const text = find(columns, "text");
    const label = find(columns, "label");
    if (text && label) return { format: "labeled", mapping: { text, label } };
  } else if (task === "ocr") {
    const image = find(columns, "image");
    const text = find(columns, "transcription", image ? [image] : []);
    if (!image || !text) return null;
    const kind = find(columns, "ocr_task", [image, text]);
    return { format: "image_text", mapping: { image, text, ...(kind ? { task: kind } : {}) } };
  }
  if (columns.length === 1 && typeof row?.[columns[0]] === "string") return { format: "text", mapping: { text: columns[0] } };
  return null;
}

export const EXAMPLE: Record<Task, string> = {
  sft: `{"messages": [{"role": "system", "content": "Eres el asistente de Acme."},
              {"role": "user", "content": "¿Cómo cambio mi contraseña?"},
              {"role": "assistant", "content": "Ve a Perfil → Seguridad…"}]}
— o —  {"prompt": "…", "completion": "…"}   — o —   {"instruction": "…", "input": "…", "output": "…"}`,
  cpt: `Un fichero .txt o .md (cada párrafo es un ejemplo), una carpeta de textos, o un JSONL con {"text": "…"}`,
  embeddings: `{"query": "plazo de preaviso del contrato", "positive": "El contrato podrá resolverse con 30 días…"}
— y opcional —  "negative": "un pasaje que parece relevante pero no lo es"`,
  reranker: `{"query": "…", "positive": "pasaje relevante"}   (los negativos se toman de otras filas)
— o —  {"query": "…", "passage": "…", "label": 1}`,
  classification: `{"text": "El pedido llegó roto", "label": "queja"}`,
  ocr: `Una carpeta con cada imagen junto a su texto:
  factura-001.png   factura-001.txt   (o .gt.txt, o .md)
— o —  un JSONL/CSV junto a las imágenes: {"image": "recortes/001.png", "text": "Total: 128,40 €"}
Tablas en Markdown o HTML y fórmulas entre $$…$$ (o una columna "task": text, table, formula).`,
};

/** Celdas de un CSV/TSV que son números → números (la vista previa las trae como texto; el motor, con pandas, las lee como números). */
export function numericCells(row: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  if (!row) return row;
  return Object.fromEntries(Object.entries(row).map(([k, v]) =>
    [k, typeof v === "string" && /^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*$/.test(v) ? Number(v) : v]));
}

/** Primera fila de una vista previa con los tipos que verá el motor. */
export function typedRow(preview: { kind?: string; rows: Record<string, unknown>[] }): Record<string, unknown> | undefined {
  const row = preview.rows[0];
  return preview.kind === "csv" || preview.kind === "tsv" ? numericCells(row) : row;
}
