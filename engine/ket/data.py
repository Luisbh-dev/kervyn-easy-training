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
- ``image_text``: imagen (ruta, relativa al fichero de datos, o la imagen de un conjunto del Hub) y su transcripción,
  para OCR; con una columna ``task`` opcional (``text``, ``table`` o ``formula``). También una carpeta de imágenes con
  su texto al lado (``foto.png`` + ``foto.txt``, ``foto.gt.txt`` o ``foto.md``) o con un ``metadata.jsonl``.

Una carpeta de textos se lee entera (cada fichero es un documento): por defecto los ``.txt`` y ``.md``; con
``data.extensions``, los de esas extensiones (un repositorio de GitHub o GitLab: código y documentación).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

TASKS = ("sft", "cpt", "embeddings", "reranker", "classification", "ocr")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif")
TEXT_EXTENSIONS = (".txt", ".md")
#: Carpetas que no son contenido (dependencias, compilados, entornos) y tamaño máximo de un documento de una carpeta.
SKIP_DIRS = {".git", "node_modules", "dist", "build", "target", "vendor", "__pycache__", ".venv", "venv", ".next", ".cache", ".idea", ".vscode"}
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024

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
    "image": ("image", "img", "imagen", "image_path", "image_file", "file_name", "filename", "file", "path", "src", "picture"),
    "transcription": ("text", "transcription", "transcripcion", "transcripción", "ground_truth", "gt", "texto", "markdown", "latex",
                      "formula", "ocr", "label", "target", "content", "answer", "caption"),
    "ocr_task": ("task", "kind", "type", "tipo", "tarea"),
}

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
            "model": "assistant", "system": "system", "tool": "tool"}


# ---------------------------------------------------------------------------------------------- carga


def local_path(spec: dict[str, Any], base: Path | None, which: str) -> Path | None:
    """Ruta local de la parte ``which`` (``None`` si es del Hub o no hay)."""

    source = spec.get(which)
    if not source or spec.get("source", "local") == "hub":
        return None
    return Path(source) if Path(source).is_absolute() or base is None else base / source


def data_root(spec: dict[str, Any], base: Path | None, which: str) -> Path | None:
    """Carpeta desde la que se leen las rutas relativas de las imágenes: la de los datos (o la que los contiene)."""

    path = local_path(spec, base, which)
    if path is None:
        return None
    return path if path.is_dir() else path.parent


def load_dataset_spec(spec: dict[str, Any], base: Path | None = None, which: str = "train", task: str | None = None):
    """``datasets.Dataset`` de la parte ``which`` (``train`` o ``eval``) de ``data``. ``None`` si no hay."""

    import datasets

    source = spec.get(which)
    if not source:
        return None
    if spec.get("source", "local") == "hub":
        split = spec.get("split", "train") if which == "train" else spec.get("eval_split", "validation")
        ds = datasets.load_dataset(source, spec.get("config") or None, split=split)
    else:
        ds = load_local(local_path(spec, base, which), task, spec.get("extensions"))
    limit = spec.get("max_rows")
    if limit and len(ds) > int(limit):
        ds = ds.shuffle(seed=int(spec.get("seed", 42))).select(range(int(limit)))
    return ds


def extensions_of(value: Any) -> tuple[str, ...]:
    """``["py", ".MD"]`` → ``(".py", ".md")``; vacío → las de texto de siempre."""

    items = value if isinstance(value, list) else str(value or "").replace(";", ",").split(",")
    found = tuple(dict.fromkeys(f".{str(item).strip().lower().lstrip('.')}" for item in items if str(item).strip()))
    return found or TEXT_EXTENSIONS


def folder_files(path: Path, extensions: tuple[str, ...], repository: bool = False) -> list[Path]:
    """Ficheros de la carpeta con esas extensiones. En un repositorio (extensiones elegidas), sin las carpetas de
    dependencias, compilados u ocultas ni los ficheros de más de 2 MB (suelen ser generados)."""

    out = []
    for file in sorted(path.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in extensions:
            continue
        if repository:
            parts = file.relative_to(path).parts[:-1]
            if any(part in SKIP_DIRS or part.startswith(".") for part in parts) or file.stat().st_size > MAX_DOCUMENT_BYTES:
                continue
        out.append(file)
    return out


def sidecar_text(image: Path) -> str | None:
    """El texto de una imagen en una carpeta de OCR: ``foto.gt.txt`` (como en tesstrain), ``foto.txt`` o ``foto.md``."""

    for candidate in (image.with_suffix(".gt.txt"), image.with_suffix(".txt"), image.with_suffix(".md")):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace").rstrip("\r\n")
    return None


def load_image_folder(path: Path):
    """Carpeta de OCR: con un ``metadata.jsonl`` (o ``.csv``) que nombra cada imagen y su texto, como el
    ``imagefolder`` de Hugging Face, o con cada imagen junto a su texto."""

    import datasets

    for name in ("metadata.jsonl", "metadata.csv", "metadata.json"):
        if (path / name).is_file():
            return load_local(path / name)
    rows: dict[str, list[str]] = {"image": [], "text": []}
    for image in sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        text = sidecar_text(image)
        if text is not None:
            rows["image"].append(str(image))
            rows["text"].append(text)
    if not rows["image"]:
        raise ValueError(f"La carpeta {path} no tiene imágenes con su texto al lado (foto.png + foto.txt) ni un metadata.jsonl")
    return datasets.Dataset.from_dict(rows)


def load_local(path: Path, task: str | None = None, extensions: Any = None):
    import datasets

    if path.is_dir():
        if task == "ocr":
            return load_image_folder(path)
        wanted = extensions_of(extensions)
        files = folder_files(path, wanted, repository=bool(extensions))
        if not files:
            raise ValueError(f"La carpeta {path} no tiene ficheros {', '.join(wanted)}")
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
    elif task == "ocr":
        image = find(columns, "image")
        text = find(columns, "transcription", {image} if image else None)
        if image and text:
            mapping = {"image": image, "text": text}
            kind = find(columns, "ocr_task", {image, text})
            if kind:
                mapping["task"] = kind
            return "image_text", mapping
        raise ValueError(f"Para OCR hace falta una columna con la imagen y otra con su texto. Columnas: {', '.join(columns)}. "
                         "Indica qué columna es cada cosa en la pantalla de datos.")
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


def ocr_columns(ds, mapping: dict[str, str], root: Path | None = None):
    """``image``/``text`` (y ``task`` si la hay), sin tocar las imágenes: si son rutas relativas, se hacen absolutas
    desde ``root`` (la carpeta de los datos); si son imágenes de un conjunto del Hub, se quedan como están."""

    import datasets

    if not mapping.get("image") or not mapping.get("text"):
        raise ValueError("Para OCR hace falta saber qué columna es la imagen y cuál su texto")
    keep = {mapping["image"]: "image", mapping["text"]: "text"}
    if mapping.get("task"):
        keep[mapping["task"]] = "task"
    ds = ds.select_columns(list(keep))
    renames = {old: new for old, new in keep.items() if old != new}
    if renames:
        ds = ds.rename_columns(renames)
    if "task" in ds.column_names:  # ``ClassLabel`` (Hub): el nombre de la tarea, no su número
        ds = label_names(ds, "task")
    feature = ds.features["image"]
    if root is not None and not isinstance(feature, datasets.Image):
        base = Path(root)

        def resolve(value):
            # las rutas de Windows (``imgs\a.png``) se escriben con «/», que vale también en Linux
            if isinstance(value, str) and value and not Path(value).is_absolute():
                return str(base / value.replace("\\", "/"))
            return value

        def absolute(row):
            value = row["image"]
            if isinstance(value, dict) and isinstance(value.get("path"), str):  # ``{"path": ..., "bytes": ...}``
                return {"image": {**value, "path": resolve(value["path"])}}
            return {"image": resolve(value)}

        ds = ds.map(absolute)
    return ds


def normalize(ds, task: str, fmt: str, mapping: dict[str, str], seed: int = 42, root: Path | None = None):
    """Columnas canónicas por tarea: ``messages`` o ``text`` (modelos de lenguaje), ``anchor``/``positive``/
    ``negative`` (embeddings), ``query``/``passage``/``label`` (rerankers), ``text``/``label`` (clasificación),
    ``image``/``text`` (OCR)."""

    if task == "ocr":
        return ocr_columns(ds, mapping, root)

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

        import datasets

        # tipo canónico: sin heredar el de la columna de origen (claves extra como ``weight`` o ``name``)
        features = datasets.Features({"messages": [{"role": datasets.Value("string"), "content": datasets.Value("string")}]})
        out = ds.map(convert, remove_columns=ds.column_names, features=features)
        return out.filter(lambda row: any(turn["role"] == "assistant" and turn["content"].strip() for turn in row["messages"]))

    if task == "embeddings":
        if fmt == "scored_pairs":
            import datasets

            features = datasets.Features({"sentence1": datasets.Value("string"), "sentence2": datasets.Value("string"),
                                          "score": datasets.Value("float64")})
            return ds.map(lambda row: {"sentence1": str(row[mapping["anchor"]]), "sentence2": str(row[mapping["positive"]]),
                                       "score": float(row[mapping["label"]])}, remove_columns=ds.column_names, features=features)
        keep = ["anchor", "positive"] + (["negative"] if fmt == "triplets" else [])
        return ds.map(lambda row: {name: str(row[mapping[name]]) for name in keep}, remove_columns=ds.column_names)

    if task == "reranker":
        if fmt == "scored_pairs":
            import datasets

            features = datasets.Features({"query": datasets.Value("string"), "passage": datasets.Value("string"),
                                          "label": datasets.Value("float64")})
            return ds.map(lambda row: {"query": str(row[mapping["anchor"]]), "passage": str(row[mapping["positive"]]),
                                       "label": float(row[mapping["label"]])}, remove_columns=ds.column_names, features=features)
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
        # una columna ``ClassLabel`` se queda como está (``map`` conserva su tipo al llamarse igual): los nombres se
        # ponen solo cuando hay que casar con otras partes o con la evaluación (``label_names``)
        import datasets

        # con otro nombre de columna (``category``, ``intent``…) ``map`` no conserva el ``ClassLabel``: se dice a mano
        features = None
        origin = ds.features.get(mapping["label"])
        if isinstance(origin, datasets.ClassLabel):
            features = datasets.Features({"text": datasets.Value("string"), "label": origin})
        return ds.map(lambda row: {"text": str(row[mapping["text"]]), "label": row[mapping["label"]]},
                      remove_columns=ds.column_names, features=features)
    raise ValueError(f"Tarea desconocida: {task}")


def is_class_label(ds, column: str) -> bool:
    import datasets

    return isinstance(ds.features.get(column), datasets.ClassLabel)


def is_string_column(ds, column: str) -> bool:
    import datasets

    feature = ds.features.get(column)
    return isinstance(feature, datasets.Value) and feature.dtype in ("string", "large_string")


def label_names(ds, column: str, by_index: bool = False):
    """Pasa una columna ``ClassLabel`` a sus nombres (texto); lo que cae fuera de rango se queda como ``str(valor)``.
    Con ``by_index`` se queda con el número escrito (``"0"``, ``"1"``…), para casar con etiquetas que son números en
    texto. Si la columna no es ``ClassLabel``, devuelve el conjunto tal cual."""

    import datasets

    feature = ds.features.get(column)
    if not isinstance(feature, datasets.ClassLabel):
        return ds
    names = feature.names

    def convert(row):
        value = row[column]
        if by_index:
            return {column: str(value)}
        return {column: names[value] if isinstance(value, int) and 0 <= value < len(names) else str(value)}

    # con el tipo dicho: si no, ``map`` conserva el ``ClassLabel`` y vuelve a codificar los nombres como números
    features = ds.features.copy()
    features[column] = datasets.Value("string")
    return ds.map(convert, features=features)


def unify_labels(datasets_list: list) -> list:
    """Clasificación: etiquetas que casen entre conjuntos (partes, o entrenamiento y evaluación).

    - ``ClassLabel`` con nombres distintos entre sí, o junto a etiquetas de texto: todas pasan a nombres. Si el texto
      son solo números que caben en el ``ClassLabel`` (``"0"``, ``"1"``) y no son nombres suyos, pasan a su número
      escrito, que es lo que ya casaba antes."""

    classes = [ds for ds in datasets_list if is_class_label(ds, "label")]
    if not classes:
        return list(datasets_list)
    texts = [ds for ds in datasets_list if is_string_column(ds, "label")]
    different = len({tuple(ds.features["label"].names) for ds in classes}) > 1
    if not texts and not different:
        return list(datasets_list)
    by_index = False
    if texts:
        values = {str(value) for ds in texts for value in ds.unique("label")}
        names = {name for ds in classes for name in ds.features["label"].names}
        top = max(ds.features["label"].num_classes for ds in classes)
        by_index = bool(values) and not values & names and all(value.isdigit() and int(value) < top for value in values)
    return [label_names(ds, "label", by_index) for ds in datasets_list]


def with_system(ds, system: str):
    """Pone ``system`` como primer mensaje de las conversaciones que no traen uno propio."""

    def add(row):
        messages = list(row["messages"])
        if not messages or messages[0]["role"] != "system":
            messages = [{"role": "system", "content": system}] + messages
        return {"messages": messages}

    return ds.map(add)


def part_name(part: dict[str, Any]) -> str:
    """Nombre en llano de una parte, para mensajes: ``repositorio · ruta``, el conjunto del Hub (con su configuración y
    su partición si no es ``train``) o, si es una ruta de este equipo, el nombre del fichero o la carpeta."""

    if part.get("source") == "hub":
        extra = [str(value) for value in (part.get("config"), part.get("split")) if value and value != "train"]
        return " · ".join([str(part.get("train") or "")] + extra)
    origin = part.get("repo") or {}
    if origin.get("repo"):
        inner = str(origin.get("path") or ".")
        return str(origin["repo"]) if inner in (".", "") else f"{origin['repo']} · {inner}"
    return Path(str(part.get("train") or "").replace("\\", "/")).name or str(part.get("train") or "")


SOURCES = ("local", "hub", "git")


def data_parts(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Las partes de los datos de entrenamiento, en orden, cada una con su origen: ``data.parts`` o, si falta o está
    vacía, la única que forman ``source``/``train``/``extensions``/``repo`` (y ``config``/``split`` en el Hub).

    Una parte sin ``source`` es de un trabajo de antes: de un repositorio si trae ``repo`` y si no, de este equipo. Antes
    el Hub no tenía partes y las que hubiera se ignoraban: con ``data.source`` del Hub, una lista sin ``source`` se sigue
    ignorando. ``max_rows`` de una parte: como mucho esas filas de ella (al azar); el ``max_rows`` de ``data`` es para el
    total."""

    def extensions(value: Any) -> list[str]:
        items = value if isinstance(value, list) else str(value or "").replace(";", ",").split(",")
        return [str(item).strip() for item in items if str(item).strip()]

    def one(item: dict[str, Any], fallback: str) -> dict[str, Any]:
        origin = item.get("repo") if isinstance(item.get("repo"), dict) and item.get("repo") else None
        source = item.get("source") if item.get("source") in SOURCES else "git" if origin else fallback
        hub = source == "hub"
        limit = item.get("max_rows")
        return {"source": source, "train": str(item["train"]), "extensions": [] if hub else extensions(item.get("extensions")),
                "repo": origin if source == "git" else None, "config": str(item.get("config") or "") if hub else "",
                "split": str(item.get("split") or "train") if hub else "",
                "max_rows": int(limit) if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0 else None,
                "ocr_task": item.get("ocr_task") if item.get("ocr_task") in ("text", "table", "formula") else None}

    mirror = spec.get("source") if spec.get("source") in SOURCES else "local"
    listed = [item for item in spec.get("parts") or [] if isinstance(item, dict) and item.get("train")]
    legacy = mirror == "hub" and listed and listed[0].get("source") not in SOURCES
    if listed and not legacy:
        return [one(item, "local" if mirror == "hub" else mirror) for item in listed]
    if spec.get("train"):
        return [one({**spec, "source": mirror, "max_rows": None, "ocr_task": None}, mirror)]
    return []


def with_part_task(ds, part: dict[str, Any]):
    """OCR: lo que hay en las imágenes de una parte que lo dice (``ocr_task``: el ejemplo de fórmulas en LaTeX, cuyo texto
    no lo dice) para sus filas sin columna ``task``. Así no cambia lo de las demás partes, que siguen el ajuste."""

    import datasets

    kind = part.get("ocr_task")
    if not kind:
        return ds
    if "task" not in ds.column_names:
        return ds.add_column("task", [kind] * len(ds))
    ds = ds.cast_column("task", datasets.Value("string"))
    return ds.map(lambda row: {"task": row["task"] or kind})


def cap(ds, limit: Any, seed: int = 42):
    """Como mucho ``limit`` filas, al azar (con la semilla); sin tope, todas."""

    if limit and len(ds) > int(limit):
        return ds.shuffle(seed=seed).select(range(int(limit)))
    return ds


def load_part(part: dict[str, Any], base: Path | None, task: str | None, seed: int = 42):
    """``datasets.Dataset`` de una parte (de ``data_parts``): del Hub, o un fichero o carpeta de este equipo (o del
    servidor, ya subido), con su propio tope de filas."""

    if part["source"] == "hub":
        import datasets

        ds = datasets.load_dataset(part["train"], part.get("config") or None, split=part.get("split") or "train")
    else:
        ds = load_local(local_path({"train": part["train"]}, base, "train"), task, part.get("extensions"))
    return cap(ds, part.get("max_rows"), seed)


def part_root(part: dict[str, Any], base: Path | None) -> Path | None:
    """Carpeta desde la que se leen las rutas relativas de las imágenes de una parte (ninguna en el Hub)."""

    return None if part["source"] == "hub" else data_root({"train": part["train"]}, base, "train")


# columnas que hacen falta en cada formato (las que lee ``normalize``)
REQUIRED = {"messages": ("messages",), "alpaca": ("instruction", "output"), "prompt_completion": ("prompt", "completion"),
            "text": ("text",), "scored_pairs": ("anchor", "positive", "label"), "pairs": ("anchor", "positive"),
            "triplets": ("anchor", "positive", "negative"), "labeled": ("text", "label"), "image_text": ("image", "text")}


def choose_format(ds, spec: dict[str, Any], task: str, reference: str | None = None) -> tuple[str, dict[str, str]]:
    """Formato y columnas de unos datos. Las columnas indicadas a mano valen solo si existen todas en estos datos; si no
    (otra parte con otros nombres), se detecta el formato de estos datos por su cuenta. Un formato elegido a mano sin
    columnas que lo cubran también se detecta. ``reference`` es el formato detectado en la primera parte: en las demás
    partes, si lo suyo es de otro tipo (puntuación, negativo, conversaciones...) se lee como lo que es para que se
    rechace o avise al unir; si es del mismo tipo, valen las columnas a mano y además las opcionales que traiga."""

    columns = list(ds.column_names)
    fmt = spec.get("format") or "auto"
    mapping = dict(spec.get("columns") or {})
    if any(value and value not in columns for value in mapping.values()):
        fmt, mapping = "auto", {}

    def covers(columns_map: dict[str, str], kind: str) -> bool:
        return all(columns_map.get(key) for key in REQUIRED.get(kind, ()))

    if fmt != "auto" and covers(mapping, fmt) and reference is None:
        return fmt, mapping
    try:
        detected, found = detect_format(columns, ds[0], task)
    except ValueError:
        if fmt == "auto" or not covers(mapping, fmt):
            raise
        return fmt, mapping
    if fmt == "auto":
        return detected, {**found, **mapping}
    if reference is not None and detected != reference:
        return detected, found
    extra = {key: value for key, value in found.items() if key not in mapping and value not in mapping.values()}
    merged = {**mapping, **extra} if mapping else dict(found)
    if covers(merged, fmt):
        return fmt, merged
    return detected, found


def first_format(ds, task: str) -> str | None:
    """Formato que se detecta por su cuenta en la primera parte (``None`` si no se reconoce)."""

    if not len(ds):
        return None
    try:
        return detect_format(list(ds.column_names), ds[0], task)[0]
    except ValueError:
        return None


def _incompatible(task: str, first: tuple[str, str], other: tuple[str, str]) -> ValueError:
    (name_a, fmt_a), (name_b, fmt_b) = first, other
    what = f"«{name_a}» se lee como «{fmt_a}» y «{name_b}» como «{fmt_b}»"
    if task == "sft":
        fix = ("En un mismo ajuste SFT no se mezclan código como texto y conversaciones: entrena primero con «Conocimiento» (cpt) "
               "sobre el código y después con SFT sobre las conversaciones, o elige partes del mismo tipo.")
    else:
        fix = "Elige partes del mismo tipo (mismas columnas) o entrena con cada una por separado."
    return ValueError(f"No se pueden combinar los datos de «{name_a}» y «{name_b}»: {what}. {fix}")


def combine_parts(datasets_list: list, names: list[str], formats: list[str], task: str, warnings: list[str]):
    """Une las partes ya normalizadas en un solo conjunto: alinea sus columnas y tipos o avisa de que no se puede."""

    import datasets

    parts = list(datasets_list)
    # lo que no tiene arreglo, con las dos partes por su nombre
    for index in range(1, len(parts)):
        a, b = (names[0], formats[0]), (names[index], formats[index])
        if task in ("embeddings", "reranker") and (formats[0] == "scored_pairs") != (formats[index] == "scored_pairs"):
            raise _incompatible(task, a, b)
        if task == "sft" and ("text" in parts[0].column_names) != ("text" in parts[index].column_names):
            raise _incompatible(task, a, b)
    if task == "ocr":
        if any("task" in ds.column_names for ds in parts):
            parts = [ds if "task" in ds.column_names else ds.add_column("task", [None] * len(ds)) for ds in parts]
            parts = [ds.cast_column("task", datasets.Value("string")) for ds in parts]

        def kind(ds) -> str:
            feature = ds.features["image"]
            return "text" if isinstance(feature, datasets.Value) else "image" if isinstance(feature, datasets.Image) else "dict"

        def plain(row):  # ``{"path", "bytes"}`` sin bytes → la ruta sola, como en las partes que las traen así
            value = row["image"]
            if isinstance(value, dict) and value.get("path") and not value.get("bytes"):
                return {"image": value["path"]}
            return {}

        if {"text", "dict"} <= {kind(ds) for ds in parts}:
            parts = [ds.map(plain) if kind(ds) == "dict" else ds for ds in parts]
        kinds = {kind(ds) for ds in parts}
        if "image" in kinds and len(kinds) > 1:
            # un conjunto del Hub trae las imágenes ya como imágenes: las rutas (o ``{path, bytes}``) de las demás partes
            # pasan a ser imágenes también, que se abren al leerlas
            parts = [ds.cast_column("image", datasets.Image()) for ds in parts]
    if task == "embeddings" and any("negative" in ds.column_names for ds in parts) and not all("negative" in ds.column_names for ds in parts):
        parts = [ds.remove_columns("negative") if "negative" in ds.column_names else ds for ds in parts]
        warnings.append("Algunas partes traen un negativo por ejemplo y otras no: se ha dejado de usar el negativo en todas.")
    if task == "classification":
        parts = unify_labels(parts)
        is_text = [is_string_column(ds, "label") for ds in parts]
        if any(is_text) and not all(is_text):
            parts = [ds if text else ds.cast_column("label", datasets.Value("string")) for ds, text in zip(parts, is_text)]
            warnings.append("Unas partes traen las etiquetas con número y otras con nombre: se tratan como etiquetas distintas. "
                            "Usa en todas lo mismo.")
    first = parts[0]
    for index in range(1, len(parts)):
        if set(parts[index].column_names) != set(first.column_names):
            raise ValueError(f"No se pueden combinar los datos de «{names[0]}» y «{names[index]}»: tienen columnas distintas "
                             f"({', '.join(first.column_names)} frente a {', '.join(parts[index].column_names)}). "
                             "Elige partes del mismo tipo.")
    def numeric(feature) -> bool:
        return isinstance(feature, datasets.Value) and (feature.dtype == "bool" or feature.dtype.startswith(("int", "uint", "float")))

    target = first.features.copy()
    for column in first.column_names:
        kinds = [ds.features[column] for ds in parts]
        # mismo dato numérico con tipos distintos (enteros en una parte, decimales en otra): todo a float64
        if all(numeric(feature) for feature in kinds) and len({feature.dtype for feature in kinds}) > 1:
            target[column] = datasets.Value("float64")
    if task == "classification":
        # ``ClassLabel`` junto a enteros (da igual el orden): se queda el ``ClassLabel``, con sus nombres
        labels = [ds.features["label"] for ds in parts]
        classes = [feature for feature in labels if isinstance(feature, datasets.ClassLabel)]
        if classes and all(isinstance(f, datasets.ClassLabel) or (isinstance(f, datasets.Value) and f.dtype.startswith(("int", "uint")))
                           for f in labels):
            target["label"] = classes[0]
    aligned = []
    for index, part in enumerate(parts):
        ds = part.select_columns(list(first.column_names))
        if ds.features != target:
            try:
                ds = ds.cast(target)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"No se pueden combinar los datos de «{names[0]}» y «{names[index]}»: sus columnas tienen "
                                 f"tipos distintos ({exc}). Elige partes del mismo tipo.") from exc
        aligned.append(ds)
    return datasets.concatenate_datasets(aligned)


def prepare(spec: dict[str, Any], task: str, base: Path | None = None, seed: int = 42):
    """Carga, detecta el formato, normaliza y separa la evaluación. Devuelve ``(train, eval, info)``.

    Con varias partes (``data.parts``, de cualquier origen: Hub, ficheros de este equipo o repositorios) cada una se
    carga, se detecta y se normaliza por su cuenta y luego se unen."""

    parts = data_parts(spec)
    sample_seed = int(spec.get("seed", seed))
    warnings: list[str] = []
    part_info: list[dict[str, Any]] = []
    if len(parts) <= 1:
        if not parts:
            raise ValueError("No hay datos de entrenamiento")
        # la única parte manda sobre el espejo (train/extensions) por si no coinciden
        train = cap(load_part(parts[0], base, task, sample_seed), spec.get("max_rows"), sample_seed)
        if len(train) == 0:
            raise ValueError("No hay datos de entrenamiento")
        fmt, mapping = choose_format(train, spec, task)
        train = normalize(train, task, fmt, mapping, seed, part_root(parts[0], base))
        if task == "ocr":
            train = with_part_task(train, parts[0])
    else:
        loaded, names, formats, maps = [], [], [], []
        reference = None
        for index, part in enumerate(parts):
            name = part_name(part)
            try:
                raw = load_part(part, base, task, sample_seed)
                if len(raw) == 0:
                    raise ValueError("no tiene datos")
                if index == 0:
                    reference = first_format(raw, task)
                one_fmt, one_map = choose_format(raw, spec, task, reference=reference if index else None)
                ds = normalize(raw, task, one_fmt, one_map, seed, part_root(part, base))
                if task == "ocr":
                    ds = with_part_task(ds, part)
            except KeyError as exc:
                raise ValueError(f"Datos de «{name}»: no tienen la columna {exc}. Deja el formato en automático o "
                                 "elige partes del mismo tipo.") from exc
            except (ValueError, FileNotFoundError) as exc:
                raise ValueError(f"Datos de «{name}»: {exc}") from exc
            loaded.append(ds)
            names.append(name)
            formats.append(one_fmt)
            maps.append(one_map)
            part_info.append({"name": name, "rows": len(ds), "format": one_fmt})
        fmt, mapping = formats[0], maps[0]
        train = cap(combine_parts(loaded, names, formats, task, warnings), spec.get("max_rows"), sample_seed)
        if len(train) == 0:
            raise ValueError("No hay datos de entrenamiento")
    # el tope de filas de la evaluación también con la semilla del entrenamiento
    evaluation = load_dataset_spec({**spec, "seed": sample_seed}, base, "eval", task)
    if evaluation is not None:
        if len(evaluation) == 0:
            raise ValueError("Los datos de evaluación están vacíos")
        eval_fmt, eval_map = choose_format(evaluation, spec, task)
        evaluation = normalize(evaluation, task, eval_fmt, eval_map, seed, data_root(spec, base, "eval"))
        if task == "ocr" and spec.get("source") == "hub":  # otra partición del primer conjunto: lo mismo que él
            evaluation = with_part_task(evaluation, parts[0])
        if task == "classification":  # mismas etiquetas a los dos lados: nombres si uno las trae como nombres
            train, evaluation = unify_labels([train, evaluation])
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
    info: dict[str, Any] = {"format": fmt, "columns": mapping, "rows_train": len(train),
                            "rows_eval": len(evaluation) if evaluation is not None else 0}
    if len(part_info) >= 2:
        info["parts"] = part_info
    if warnings:
        info["warnings"] = warnings
    return train, evaluation, info


def preview(spec: dict[str, Any], task: str, base: Path | None = None, rows: int = 5) -> dict[str, Any]:
    """Lo que la pantalla de datos enseña: columnas, formato detectado, filas normalizadas y recuentos."""

    parts = data_parts(spec)
    listing: list[dict[str, Any]] = []
    total = None
    if not parts:
        raise ValueError("No hay datos de entrenamiento")
    if len(parts) > 1:
        raws = []
        for part in parts:
            try:
                raws.append(load_part(part, base, task))
            except (ValueError, FileNotFoundError) as exc:
                raise ValueError(f"Datos de «{part_name(part)}»: {exc}") from exc
        raw = raws[0]
        reference = first_format(raws[0], task)
        for index, (part, ds) in enumerate(zip(parts, raws)):
            try:
                one = choose_format(ds, spec, task, reference=reference if index else None)[0] if len(ds) else None
            except ValueError:
                one = None
            listing.append({"name": part_name(part), "rows": len(ds), "format": one})
        total = sum(len(ds) for ds in raws)
    else:
        raw = cap(load_part(parts[0], base, task), spec.get("max_rows"), int(spec.get("seed", 42)))
    columns = list(raw.column_names)
    fmt, mapping = choose_format(raw, spec, task)
    sample = raw.select(range(min(len(raw), max(rows, 50))))
    normalized = normalize(sample, task, fmt, mapping, root=part_root(parts[0], base))
    out = {"columns": columns, "rows": len(raw) if total is None else total, "format": fmt, "mapping": mapping,
           "raw": [dict(raw[i]) for i in range(min(rows, len(raw)))],
           "normalized": [dict(normalized[i]) for i in range(min(rows, len(normalized)))]}
    if listing:
        out["parts"] = listing
    return out
