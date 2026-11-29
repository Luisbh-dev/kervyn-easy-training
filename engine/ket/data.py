"""Datos de entrenamiento: carga (ficheros locales o conjuntos de Hugging Face), detección del formato y paso a la forma
que necesita cada tarea.

Formatos que se reconocen solos (y se pueden forzar con ``data.format`` y ``data.columns``):

- ``messages``: una columna con la conversación, lista de ``{"role", "content"}`` (también ShareGPT: ``from``/``value``).
- ``prompt_completion``: pregunta y respuesta (``prompt``/``completion``, ``question``/``answer``, ``input``/``output``…).
- ``alpaca``: ``instruction``, ``input`` (opcional) y ``output``.
- ``text``: texto suelto (``text``, ``content``…), para seguir preentrenando.
- ``pairs`` / ``triplets``: consulta y pasaje relevante (y uno que no lo es), para embeddings y rerankers.
- ``scored_pairs``: dos textos y una puntuación o etiqueta 0/1.
- ``labeled``: texto y etiqueta, para clasificación.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

TASKS = ("sft", "cpt", "embeddings", "reranker", "classification")

ALIASES: dict[str, tuple[str, ...]] = {
    "messages": ("messages", "conversations", "conversation", "chat", "dialog", "turns"),
    "system": ("system", "system_prompt"),
    "prompt": ("prompt", "question", "query", "input_text", "user", "pregunta"),
    "completion": ("completion", "response", "answer", "output", "assistant", "chosen", "respuesta", "target"),
    "instruction": ("instruction", "instrucción", "instruccion"),
    "input": ("input", "context", "contexto"),
    "output": ("output", "response", "answer"),
    "text": ("text", "content", "document", "body", "texto", "sentence"),
    "anchor": ("anchor", "query", "question", "sentence1", "text1", "premise", "consulta"),
    "positive": ("positive", "pos", "passage", "document", "answer", "sentence2", "text2", "hypothesis", "context",
                 "pasaje"),
    "negative": ("negative", "neg", "hard_negative", "negativo"),
    "label": ("label", "labels", "score", "relevance", "class", "category", "etiqueta", "target"),
}

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
            "model": "assistant", "system": "system", "tool": "tool"}


# ---------------------------------------------------------------------------------------------- carga


def load_dataset_spec(spec: dict[str, Any], base: Path | None = None, which: str = "train"):
    """``datasets.Dataset`` de la parte ``which`` (``train`` o ``eval``) de ``data``. ``None`` si no hay."""

    import datasets

    source = spec.get(which)
    if not source:
        return None
    if spec.get("source", "local") == "hub":
        split = spec.get("split", "train") if which == "train" else spec.get("eval_split", "validation")
        ds = datasets.load_dataset(source, spec.get("config") or None, split=split)
    else:
        ds = load_local(Path(source) if Path(source).is_absolute() or base is None else base / source)
    limit = spec.get("max_rows")
    if limit and len(ds) > int(limit):
        ds = ds.shuffle(seed=int(spec.get("seed", 42))).select(range(int(limit)))
    return ds


def load_local(path: Path):
    import datasets

    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in (".txt", ".md") and p.is_file())
        if not files:
            raise ValueError(f"La carpeta {path} no tiene ficheros .txt ni .md")
        return datasets.Dataset.from_dict({"text": [p.read_text(encoding="utf-8", errors="replace") for p in files]})
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        return datasets.load_dataset("json", data_files=str(path), split="train")
    if suffix in (".csv", ".tsv"):
        return datasets.load_dataset("csv", data_files=str(path), split="train", delimiter="\t" if suffix == ".tsv" else ",")
    if suffix == ".parquet":
        return datasets.load_dataset("parquet", data_files=str(path), split="train")
    if suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        parts = [part.strip() for part in text.split("\n\n") if part.strip()]
        return datasets.Dataset.from_dict({"text": parts})
    raise ValueError(f"Formato de fichero no reconocido: {path.name} (usa .jsonl, .json, .csv, .tsv, .parquet, .txt o .md)")


# ---------------------------------------------------------------------------------------------- formato


def find(columns: list[str], role: str, taken: set[str] | None = None) -> str | None:
    lower = {column.lower(): column for column in columns}
    for alias in ALIASES[role]:
        if alias in lower and (not taken or lower[alias] not in taken):
            return lower[alias]
    return None


def detect_format(columns: list[str], row: dict[str, Any], task: str) -> tuple[str, dict[str, str]]:
    """Formato y columnas que se van a usar, a partir de los nombres de columna y una fila de ejemplo."""

    if task in ("sft", "cpt"):
        messages = find(columns, "messages")
        if messages and isinstance(row.get(messages), list):
            mapping = {"messages": messages}
            return "messages", mapping
        instruction, output = find(columns, "instruction"), find(columns, "output")
        if instruction and output:
            mapping = {"instruction": instruction, "output": output}
            if find(columns, "input", {instruction, output}):
                mapping["input"] = find(columns, "input", {instruction, output})
            return "alpaca", mapping
        prompt = find(columns, "prompt")
        completion = find(columns, "completion", {prompt} if prompt else None)
        if prompt and completion:
            mapping = {"prompt": prompt, "completion": completion}
            if find(columns, "system"):
                mapping["system"] = find(columns, "system")
            return "prompt_completion", mapping
        text = find(columns, "text")
        if text:
            return "text", {"text": text}
    elif task == "embeddings" or task == "reranker":
        anchor = find(columns, "anchor")
        positive = find(columns, "positive", {anchor} if anchor else None)
        label = find(columns, "label", {anchor, positive})
        if anchor and positive and label and isinstance(row.get(label), (int, float, bool)):
            return "scored_pairs", {"anchor": anchor, "positive": positive, "label": label}
        if anchor and positive:
            negative = find(columns, "negative", {anchor, positive})
            if negative:
                return "triplets", {"anchor": anchor, "positive": positive, "negative": negative}
            return "pairs", {"anchor": anchor, "positive": positive}
    elif task == "classification":
        text, label = find(columns, "text"), find(columns, "label")
        if text and label:
            return "labeled", {"text": text, "label": label}
    if len(columns) == 1 and isinstance(row.get(columns[0]), str):
        return "text", {"text": columns[0]}
    raise ValueError(f"No reconozco el formato de los datos para la tarea «{task}». Columnas: {', '.join(columns)}. "
                     "Indica qué columna es cada cosa en la pantalla de datos.")


def to_messages(value: Any) -> list[dict[str, str]]:
    """Conversación en forma ``[{"role", "content"}]`` (acepta ShareGPT y cadenas JSON)."""

    if isinstance(value, str):
        value = json.loads(value)
    out = []
    for turn in value or []:
        role = turn.get("role", turn.get("from", ""))
        content = turn.get("content", turn.get("value", ""))
        role = ROLE_MAP.get(str(role).lower(), str(role).lower())
        if isinstance(content, list):  # contenido por partes (texto e imágenes): solo el texto
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        out.append({"role": role, "content": "" if content is None else str(content)})
    return out


def normalize(ds, task: str, fmt: str, mapping: dict[str, str], seed: int = 42):
    """Columnas canónicas por tarea: ``messages`` o ``text`` (modelos de lenguaje), ``anchor``/``positive``/
    ``negative`` (embeddings), ``query``/``passage``/``label`` (rerankers), ``text``/``label`` (clasificación)."""

    if task in ("sft", "cpt"):
        if fmt == "text" or task == "cpt":
            if fmt != "text":
                raise ValueError("Para seguir preentrenando hace falta una columna de texto")
            return ds.map(lambda row: {"text": str(row[mapping["text"]] or "")}, remove_columns=ds.column_names)

        def convert(row):
            if fmt == "messages":
                messages = to_messages(row[mapping["messages"]])
            elif fmt == "alpaca":
                prompt = str(row[mapping["instruction"]] or "")
                extra = str(row.get(mapping.get("input", ""), "") or "") if mapping.get("input") else ""
                if extra.strip():
                    prompt = f"{prompt}\n\n{extra}"
                messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": str(row[mapping["output"]] or "")}]
            else:
                messages = []
                if mapping.get("system") and row.get(mapping["system"]):
                    messages.append({"role": "system", "content": str(row[mapping["system"]])})
                messages += [{"role": "user", "content": str(row[mapping["prompt"]] or "")},
                             {"role": "assistant", "content": str(row[mapping["completion"]] or "")}]
            return {"messages": messages}

        out = ds.map(convert, remove_columns=ds.column_names)
        return out.filter(lambda row: any(turn["role"] == "assistant" and turn["content"].strip() for turn in row["messages"]))

    if task == "embeddings":
        if fmt == "scored_pairs":
            return ds.map(lambda row: {"sentence1": str(row[mapping["anchor"]]), "sentence2": str(row[mapping["positive"]]),
                                       "score": float(row[mapping["label"]])}, remove_columns=ds.column_names)
        keep = ["anchor", "positive"] + (["negative"] if fmt == "triplets" else [])
        return ds.map(lambda row: {name: str(row[mapping[name]]) for name in keep}, remove_columns=ds.column_names)

    if task == "reranker":
        if fmt == "scored_pairs":
            return ds.map(lambda row: {"query": str(row[mapping["anchor"]]), "passage": str(row[mapping["positive"]]),
                                       "label": float(row[mapping["label"]])}, remove_columns=ds.column_names)
        # Pares (y tripletes) sin etiqueta: el pasaje bueno con etiqueta 1 y, por cada uno, un negativo con 0 (el
        # negativo del triplete o un pasaje de otra fila).
        import datasets

        rng = random.Random(seed)
        passages = [str(value) for value in ds[mapping["positive"]]]
        rows: dict[str, list] = {"query": [], "passage": [], "label": []}
        for index, row in enumerate(ds):
            query = str(row[mapping["anchor"]])
            rows["query"].append(query)
            rows["passage"].append(passages[index])
            rows["label"].append(1.0)
            negative = str(row[mapping["negative"]]) if fmt == "triplets" else None
            if negative is None and len(passages) > 1:
                other = rng.randrange(len(passages) - 1)
                negative = passages[other + (other >= index)]
            if negative is not None:
                rows["query"].append(query)
                rows["passage"].append(negative)
                rows["label"].append(0.0)
        return datasets.Dataset.from_dict(rows)

    if task == "classification":
        return ds.map(lambda row: {"text": str(row[mapping["text"]]), "label": row[mapping["label"]]}, remove_columns=ds.column_names)
    raise ValueError(f"Tarea desconocida: {task}")


def with_system(ds, system: str):
    """Pone ``system`` como primer mensaje de las conversaciones que no traen uno propio."""

    def add(row):
        messages = list(row["messages"])
        if not messages or messages[0]["role"] != "system":
            messages = [{"role": "system", "content": system}] + messages
        return {"messages": messages}

    return ds.map(add)


def prepare(spec: dict[str, Any], task: str, base: Path | None = None, seed: int = 42):
    """Carga, detecta el formato, normaliza y separa la evaluación. Devuelve ``(train, eval, info)``."""

    train = load_dataset_spec(spec, base, "train")
    if train is None or len(train) == 0:
        raise ValueError("No hay datos de entrenamiento")
    row = train[0]
    fmt = spec.get("format") or "auto"
    mapping = dict(spec.get("columns") or {})
    if fmt == "auto" or not mapping:
        detected, found = detect_format(list(train.column_names), row, task)
        fmt = detected if fmt == "auto" else fmt
        mapping = {**found, **mapping}
    train = normalize(train, task, fmt, mapping, seed)
    evaluation = load_dataset_spec(spec, base, "eval")
    if evaluation is not None:
        evaluation = normalize(evaluation, task, fmt, mapping, seed)
    else:
        fraction = float(spec.get("eval_fraction", 0.0) or 0.0)
        if fraction > 0 and len(train) >= 20:
            size = max(1, min(int(len(train) * fraction), 2000))
            split = train.train_test_split(test_size=size, seed=seed)
            train, evaluation = split["train"], split["test"]
    system = str(spec.get("system_prompt") or "").strip()
    if system and "messages" in train.column_names:
        train = with_system(train, system)
        evaluation = with_system(evaluation, system) if evaluation is not None else None
    info = {"format": fmt, "columns": mapping, "rows_train": len(train), "rows_eval": len(evaluation) if evaluation is not None else 0}
    return train, evaluation, info


def preview(spec: dict[str, Any], task: str, base: Path | None = None, rows: int = 5) -> dict[str, Any]:
    """Lo que la pantalla de datos enseña: columnas, formato detectado, filas normalizadas y recuentos."""

    raw = load_dataset_spec(spec, base, "train")
    if raw is None:
        raise ValueError("No hay datos de entrenamiento")
    columns = list(raw.column_names)
    fmt, mapping = detect_format(columns, raw[0], task) if (spec.get("format") or "auto") == "auto" else (spec["format"], spec.get("columns") or {})
    sample = raw.select(range(min(len(raw), max(rows, 50))))
    normalized = normalize(sample, task, fmt, mapping)
    return {"columns": columns, "rows": len(raw), "format": fmt, "mapping": mapping,
            "raw": [dict(raw[i]) for i in range(min(rows, len(raw)))],
            "normalized": [dict(normalized[i]) for i in range(min(rows, len(normalized)))]}
