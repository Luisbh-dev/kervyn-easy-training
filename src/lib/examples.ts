// Conjuntos de Hugging Face para probar la aplicación sin datos propios (comprobados en el Hub: existen, están en
// Parquet y sus columnas las reconoce el motor). La licencia de cada uno está en su ficha.

import type { Task } from "./types";

export interface ExampleDataset {
  id: string;
  config: string;
  split: string;
  lang: "es" | "en";
  /** Filas del split de entrenamiento. */
  rows: number;
  /** Para ir rápido en una primera prueba: se usan como mucho estas filas (se puede quitar). */
  maxRows: number | null;
  about: [string, string];
  /** OCR: qué hay en las imágenes, si el texto no lo dice (fórmulas en LaTeX sin $$). */
  ocrTask?: "text" | "table" | "formula";
}

export const EXAMPLES: Partial<Record<Task, ExampleDataset[]>> = {
  sft: [
    { id: "bertin-project/alpaca-spanish", config: "", split: "train", lang: "es", rows: 51_900, maxRows: 5000,
      about: ["Instrucciones y respuestas (Alpaca traducido al español)", "Instructions and answers (Alpaca translated to Spanish)"] },
    { id: "HuggingFaceH4/no_robots", config: "", split: "train", lang: "en", rows: 9500, maxRows: null,
      about: ["Instrucciones y respuestas escritas por personas", "Instructions and answers written by people"] },
  ],
  embeddings: [
    { id: "sentence-transformers/natural-questions", config: "pair", split: "train", lang: "en", rows: 100_200, maxRows: 10_000,
      about: ["Preguntas y el pasaje que las responde", "Questions and the passage that answers them"] },
    { id: "sentence-transformers/all-nli", config: "pair", split: "train", lang: "en", rows: 314_300, maxRows: 10_000,
      about: ["Pares de frases que dicen lo mismo", "Pairs of sentences that mean the same"] },
  ],
  reranker: [
    { id: "sentence-transformers/natural-questions", config: "pair", split: "train", lang: "en", rows: 100_200, maxRows: 5000,
      about: ["Preguntas y el pasaje que las responde (los negativos se sacan solos)", "Questions and the passage that answers them (negatives are drawn automatically)"] },
  ],
  classification: [
    { id: "mteb/MassiveIntentClassification", config: "es", split: "train", lang: "es", rows: 11_500, maxRows: null,
      about: ["Peticiones a un asistente y su intención (unas 60 clases)", "Requests to an assistant and their intent (about 60 classes)"] },
    { id: "stanfordnlp/imdb", config: "plain_text", split: "train", lang: "en", rows: 25_000, maxRows: 5000,
      about: ["Reseñas de cine positivas o negativas", "Positive or negative film reviews"] },
  ],
  ocr: [
    { id: "linxy/LaTeX_OCR", config: "default", split: "train", lang: "en", rows: 76_318, maxRows: 3000, ocrTask: "formula",
      about: ["Fórmulas impresas y su LaTeX", "Printed formulas and their LaTeX"] },
    { id: "Teklia/IAM-line", config: "", split: "train", lang: "en", rows: 6482, maxRows: null,
      about: ["Líneas manuscritas en inglés (Kervyn OCR no lee manuscrito: para modelos de chat con imagen o TrOCR)",
        "Handwritten English lines (Kervyn OCR doesn't read handwriting: for vision chat models or TrOCR)"] },
  ],
};
