"""Modelos de OCR: de la imagen de un texto (una línea, un párrafo, una tabla o una fórmula) a su transcripción.

Tres familias, según el ``config.json`` del modelo:

- **Kervyn OCR** (``model_type: kervyn-ocr``): el OCR propio de Kervyn. Trae su código en el repositorio
  (``kervyn_ocr/``) y se entrena entero (130 M de parámetros) con sus mismas piezas: el recorte de texto llevado al
  tamaño de letra que conoce, la degradación leve de documento, un lienzo de lados múltiplos de 32 y la petición de
  la tarea tras el ``<|bos|>`` (texto; tabla, que escribe en OTSL; fórmula, en LaTeX). El resultado es una carpeta
  como la del modelo base y se usa igual (``KervynOCR.load``). Aprende de recortes, no de páginas enteras: la
  maquetación de la página la sigue haciendo el modelo base.
- **Codificador–decodificador de visión** (``vision-encoder-decoder``: TrOCR, Donut…): se entrena entero.
- **Visión y lenguaje con plantilla de chat** (``image-text-to-text``: Qwen2-VL, olmOCR, PaddleOCR-VL…): la imagen y
  una instrucción en el turno del usuario y la transcripción en el del asistente, que es lo único que cuenta en la
  pérdida. LoRA, QLoRA o completo.

Los datos son pares imagen–texto (formato ``image_text`` de ``data.py``). Si hay datos de evaluación, antes y después
de entrenar se leen unos cuantos ejemplos y se mide la tasa de error por carácter (CER): el «antes y después».
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from .common import count_parameters, dtype_kwargs, events_callback, extra_callbacks, pick_device_dtype, total_steps, training_arguments
from .events import Events

KERVYN_ORG = "Kervyn-AI"
#: Lo más grande que lee de una vez el OCR de Kervyn (ancho, alto), como en ``kervyn_ocr.ocr_page.read_page``.
KERVYN_MAX = (1280, 768)
DEFAULT_PROMPT = "Transcribe el texto de la imagen."
OCR_TASKS = ("text", "table", "formula")
TASK_ALIASES = {"texto": "text", "line": "text", "linea": "text", "línea": "text", "paragraph": "text", "parrafo": "text",
                "párrafo": "text", "tabla": "table", "fórmula": "formula", "latex": "formula", "math": "formula", "equation": "formula",
                "ecuacion": "formula", "ecuación": "formula"}
FAMILIES = {"kervyn": "kervyn-ocr", "seq2seq": "vision-encoder-decoder", "vlm": "image-text-to-text"}


# ---------------------------------------------------------------------------------------------- piezas comunes


def model_config(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """``config.json`` del modelo: de una carpeta local o del repositorio del Hub."""

    source = Path(str(model_cfg["id"]))
    if source.is_dir():
        path = source / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(model_cfg["id"], "config.json", revision=model_cfg.get("revision") or None))
    return json.loads(path.read_text(encoding="utf-8"))


def model_kind(config: dict[str, Any]) -> str:
    """``kervyn``, ``seq2seq`` o ``vlm``."""

    kind = str(config.get("model_type") or "")
    if kind == "kervyn-ocr":
        return "kervyn"
    if kind == "vision-encoder-decoder":
        return "seq2seq"
    return "vlm"


def open_image(value: Any, root: Path | None = None):
    """Una imagen de PIL a partir de lo que traiga la fila: la imagen ya abierta (conjuntos del Hub), sus bytes o la
    ruta del fichero (relativa a ``root`` si no es absoluta). Lo transparente es papel."""

    from PIL import Image

    if isinstance(value, Image.Image):
        picture = value
    elif isinstance(value, dict) and value.get("bytes"):
        picture = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, (bytes, bytearray)):
        picture = Image.open(io.BytesIO(value))
    else:
        text = value.get("path") if isinstance(value, dict) else value
        if not text:
            raise ValueError("Una fila no tiene imagen")
        path = Path(str(text))
        if not path.is_absolute():
            # rutas relativas escritas en Windows (``imgs\\a.png``): con «/» valen en todos los sistemas
            path = Path(str(text).replace("\\", "/"))
            if root is not None:
                path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"No encuentro la imagen {path}")
        picture = Image.open(path)
    picture.load()
    from PIL import ImageOps

    picture = ImageOps.exif_transpose(picture) or picture  # la foto de móvil se ve derecha, no de lado
    if picture.mode.startswith("I;16") or picture.mode in ("I", "F"):
        # gris de 16 bits (escaneos TIFF/PNG): se reescala a 8 bits; ``convert("L")`` recortaría todo lo que pasa de 255
        import numpy as np

        values = np.asarray(picture, dtype=np.float32)
        top = 65535.0 if picture.mode.startswith("I;16") else (255.0 if float(values.max()) <= 255.0 else max(1.0, float(values.max())))
        picture = Image.fromarray(np.clip(values * (255.0 / top), 0, 255).astype(np.uint8), "L")
    if picture.mode in ("RGBA", "LA", "P", "PA"):
        rgba = picture.convert("RGBA")
        sheet = Image.new("RGBA", rgba.size, "white")
        sheet.alpha_composite(rgba)
        picture = sheet.convert("RGB")
    return picture


def first_page(path: str):
    """La imagen de un fichero; de un PDF, su primera página a 150 ppp."""

    if str(path).lower().endswith(".pdf"):
        from PIL import Image

        try:
            import pymupdf as fitz
        except ImportError:  # PyMuPDF anterior al cambio de nombre
            import fitz
        with fitz.open(str(path)) as document:
            pix = document[0].get_pixmap(dpi=150, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return open_image(path)


def row_task(text: str, given: Any, default: str) -> str:
    """La tarea de una fila: la de su columna ``task`` si la trae, la del ajuste si no es ``auto``, o la que se
    deduce del texto (una tabla en HTML, Markdown u OTSL; una fórmula entre ``$$``)."""

    name = TASK_ALIASES.get(str(given or "").strip().lower(), str(given or "").strip().lower())
    if name in OCR_TASKS:
        return name
    if default in OCR_TASKS:
        return default
    stripped = text.strip()
    if stripped.lower().startswith("<table") or "<fcel>" in stripped or "<ched>" in stripped or markdown_rows(stripped):
        return "table"
    if (stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4) or (stripped.startswith("\\[") and stripped.endswith("\\]")):
        return "formula"
    return "text"


def strip_math(text: str) -> str:
    stripped = text.strip()
    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if stripped.startswith(left) and stripped.endswith(right) and len(stripped) > len(left) + len(right):
            return stripped[len(left):-len(right)].strip()
    return stripped


def markdown_rows(text: str) -> list[list[str]] | None:
    """Celdas de una tabla en Markdown (``| a | b |`` con la línea de guiones bajo la cabecera), o ``None``."""

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) < 2 or not all(line.startswith("|") for line in lines):
        return None
    separator = lines[1].replace("|", "").replace(":", "").replace("-", "").strip()
    if separator or "-" not in lines[1]:
        return None
    return [[cell.strip() for cell in line.strip("|").split("|")] for index, line in enumerate(lines) if index != 1]


def cer(pred: str, truth: str) -> float:
    """Tasa de error por carácter: distancia de edición / longitud de la verdad (como mucho 1 por ejemplo)."""

    pred, truth = pred.strip()[:2000], truth.strip()[:2000]
    if not truth:
        return 0.0 if not pred else 1.0
    previous = list(range(len(pred) + 1))
    for i, a in enumerate(truth, 1):
        current = [i]
        for j, b in enumerate(pred, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return min(1.0, previous[-1] / len(truth))


def mean_cer(pairs: list[tuple[str, str]]) -> float | None:
    return round(sum(cer(pred, truth) for pred, truth in pairs) / len(pairs), 4) if pairs else None


class Rows(torch.utils.data.Dataset):
    """Las filas útiles de un conjunto (``keep``) con lo que se les ha calculado al revisarlas (``extra``); la imagen
    se abre al pedir la fila, no antes."""

    def __init__(self, ds, keep: list[int], extra: dict[str, list]):
        self.ds, self.keep, self.extra = ds, keep, extra

    def __len__(self) -> int:
        return len(self.keep)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = dict(self.ds[self.keep[index]])
        row.update({key: values[index] for key, values in self.extra.items()})
        return row


def probe(rows: Rows | None, count: int) -> list[dict[str, Any]]:
    """Unos cuantos ejemplos de evaluación para medir el CER antes y después."""

    if rows is None or count <= 0 or len(rows) == 0:
        return []
    picks = sorted(random.Random(7).sample(range(len(rows)), min(count, len(rows))))
    return [rows[index] for index in picks]


def report_skipped(skipped: dict[str, int], total: int, events: Events, first_error: str | None, required: bool = True) -> None:
    """Avisa de las filas descartadas. Si no queda ninguna, falla con los datos de entrenamiento (``required``); un
    conjunto de evaluación inservible solo se avisa y se entrena sin él."""

    if not total:
        return
    kept = total - sum(skipped.values())
    if kept <= 0 and not required:
        events.log("Ninguna fila de evaluación sirve" + (f": {first_error}" if first_error else "") + "; se entrena sin evaluación ni CER.", "warn")
        return
    if kept <= 0:
        raise ValueError("Ninguna fila sirve para entrenar el OCR" + (f": {first_error}" if first_error else "")
                         + ". Revisa que cada fila tenga su imagen y su texto.")
    reasons = {"empty": "sin texto", "unreadable": "con la imagen ausente o ilegible", "long": "con más texto del que cabe",
               "tall": "demasiado altas para leerlas de una vez (usa recortes de líneas o párrafos, no páginas enteras)"}
    parts = [f"{count} {reasons[key]}" for key, count in skipped.items() if count]
    if parts:
        events.log(f"Se descartan {sum(skipped.values())} de {total} filas: {'; '.join(parts)}."
                   + (f" Primer error: {first_error}" if first_error and skipped.get("unreadable") else ""), "warn")


# ---------------------------------------------------------------------------------------------- Kervyn OCR


def kervyn_folder(model_cfg: dict[str, Any]) -> Path:
    """Carpeta del modelo: la local tal cual o la descarga del Hub (sin la ficha ni sus imágenes). El código del
    modelo se ejecuta: el de Kervyn-AI y el de una carpeta tuya, sí; el de otro autor, solo con trust_remote_code."""

    source = Path(str(model_cfg["id"]))
    if source.is_dir():
        return source
    if str(model_cfg["id"]).split("/")[0] != KERVYN_ORG and not model_cfg.get("trust_remote_code"):
        raise RuntimeError(f"«{model_cfg['id']}» es un Kervyn OCR publicado por otro autor: trae su propio código (kervyn_ocr) "
                           "y hay que activar trust_remote_code para usarlo.")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_cfg["id"], revision=model_cfg.get("revision") or None,
                                  allow_patterns=["*.json", "*.py", "*.txt", "*.safetensors"]))


def kervyn_modules(folder: str | Path) -> SimpleNamespace:
    """Los módulos de ``kervyn_ocr`` de esa carpeta (si ya había otros cargados, de otra carpeta, se cambian)."""

    import importlib

    folder = os.path.abspath(str(folder))
    loaded = sys.modules.get("kervyn_ocr")
    if loaded is not None and os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(loaded.__file__)))) != os.path.normcase(folder):
        for name in [name for name in sys.modules if name == "kervyn_ocr" or name.startswith("kervyn_ocr.")]:
            del sys.modules[name]
    if folder in sys.path:
        sys.path.remove(folder)
    sys.path.insert(0, folder)

    def load(name: str):
        return importlib.import_module(f"kervyn_ocr.{name}")

    return SimpleNamespace(model=load("ocr_model"), tasks=load("ocr_tasks"), data=load("ocr_data"), page=load("ocr_page"),
                           tables=load("ocr_tables"), eval=load("ocr_eval"), tokenizer=load("tokenizer"), folder=Path(folder))


def load_kervyn(folder: Path, mods: SimpleNamespace):
    """``(modelo, tokenizer, config)`` como ``KervynOCR.load``, pero en modo de entrenamiento y en fp32."""

    from safetensors.torch import load_file

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = mods.model.KervynOCR(mods.model.OCRConfig(**config["ocr_config"]))
    missing, unexpected = model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=False)
    if unexpected or set(missing) - set(config.get("tied", [])):
        raise ValueError(f"Los pesos no encajan con el modelo: faltan {sorted(missing)[:5]}, sobran {sorted(unexpected)[:5]}")
    return model, mods.tokenizer.OCRTokenizer(folder / "tokenizer.json"), config


def kervyn_target(text: str, task: str, mods: SimpleNamespace) -> tuple[str, str]:
    """``(tarea, texto)`` como los escribe el modelo: la tabla en OTSL (desde HTML o Markdown) y la fórmula en LaTeX
    sin delimitadores. Una «tabla» que no se puede leer como tal se entrena como texto."""

    text = text.strip()
    if task == "table":
        if mods.tables.OTSL_SPLIT.search(text):
            return "table", text
        if "<table" in text.lower():
            table = mods.tables.from_html(text)
        else:
            cells = markdown_rows(text)
            table = mods.tables.Table([[mods.tables.Cell(cell, header=index == 0) for cell in row] for index, row in enumerate(cells)]) if cells else None
        if table is None or not table.rows:
            return "text", text
        return "table", mods.tables.to_otsl(table)
    if task == "formula":
        return "formula", strip_math(text)
    return "text", text


def kervyn_image(value: Any, task: str, mods: SimpleNamespace, rng: random.Random | None = None, augment: bool = False):
    """``(imagen, demasiado alta)``: el recorte en gris, el texto al tamaño de letra que conoce el modelo, reducido si
    pasa de lo que lee de una vez, con la degradación leve de documento si se pide y en un lienzo de lados múltiplos
    de 32. «Demasiado alta» es un recorte de texto que habría que reducir por debajo del tamaño de letra que lee."""

    import numpy as np
    from PIL import Image

    array = np.asarray(open_image(value).convert("L"), dtype=np.uint8)
    if task == "text":
        array = mods.page.normalize_text_crop(array)
    width, height = KERVYN_MAX
    tall = task == "text" and array.shape[0] > height
    scale = min(1.0, width / array.shape[1], height / array.shape[0])
    if scale < 1.0:
        size = (max(8, round(array.shape[1] * scale)), max(8, round(array.shape[0] * scale)))
        array = np.asarray(Image.fromarray(array).resize(size, Image.LANCZOS))
    if augment and rng is not None:
        array = mods.data.augment(np.ascontiguousarray(array), rng, 0.6)
    return mods.data.pad_to_grid(np.ascontiguousarray(array), rng, width_step=32, height_step=32), tall


def kervyn_rows(ds, mods: SimpleNamespace, tokenizer, cfg: dict[str, Any], augment: bool, events: Events, required: bool = True) -> Rows | None:
    """Revisa cada fila (imagen legible, texto no vacío, que quepa) y le calcula sus tokens y su petición."""

    if ds is None:
        return None
    default = str(cfg.get("ocr_task") or "auto")
    max_tokens = int(cfg.get("max_length") or 1024)
    keep: list[int] = []
    extra: dict[str, list] = {"ids": [], "prompt": [], "task": [], "target": [], "augment": [], "shape": []}
    skipped = {"empty": 0, "unreadable": 0, "long": 0, "tall": 0}
    first_error = None
    prompts: dict[str, list[int]] = {}
    for index in range(len(ds)):
        row = ds[index]
        text = "" if row.get("text") is None else str(row["text"])
        task, target = kervyn_target(text, row_task(text, row.get("task"), default), mods)
        if not target:
            skipped["empty"] += 1
            continue
        try:
            array, tall = kervyn_image(row["image"], task, mods)
        except (OSError, ValueError) as exc:
            skipped["unreadable"] += 1
            first_error = first_error or str(exc)
            continue
        if tall:
            skipped["tall"] += 1
            continue
        ids = tokenizer.encode(target)
        if not ids or len(ids) > max_tokens or len(ids) > mods.data.max_output_tokens(task, *array.shape):
            skipped["long"] += 1
            continue
        if task not in prompts:
            prompts[task] = mods.tasks.prompt_ids(tokenizer, task)
        keep.append(index)
        for key, value in (("ids", ids), ("prompt", prompts[task]), ("task", task), ("target", target), ("augment", augment), ("shape", list(array.shape))):
            extra[key].append(value)
    report_skipped(skipped, len(ds), events, first_error, required)
    return Rows(ds, keep, extra)


class GroupedSampler(torch.utils.data.Sampler):
    """Orden de entrenamiento que junta recortes de un tamaño parecido: se baraja todo, se ordena por área dentro de
    bloques de ~50 lotes y se baraja el orden de los lotes. Así una línea no va en un lienzo del tamaño de una tabla."""

    def __init__(self, areas: list[int], batch_size: int, seed: int = 42):
        self.areas, self.batch_size, self.seed, self.epoch = list(areas), max(1, int(batch_size)), seed, 0

    def __len__(self) -> int:
        return len(self.areas)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1  # cada pasada por los datos, otro orden
        order = list(range(len(self.areas)))
        rng.shuffle(order)
        size = self.batch_size * 50
        batches: list[list[int]] = []
        for start in range(0, len(order), size):
            chunk = sorted(order[start:start + size], key=lambda index: -self.areas[index])
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        rng.shuffle(batches)
        return iter([index for batch in batches for index in batch])


class KervynCollator:
    """Lote de Kervyn OCR: cada recorte preparado (con degradación en el entrenamiento), todos en un lienzo común
    (en una posición al azar al entrenar) y la petición de la tarea tras el ``<|bos|>``, fuera de la pérdida."""

    def __init__(self, folder: str, bos: int, eos: int, pad: int, seed: int):
        self.folder, self.bos, self.eos, self.pad, self.seed = folder, bos, eos, pad, seed
        self._mods = None
        self._rng = random.Random(seed)

    def __getstate__(self):  # los procesos de carga reciben la carpeta y vuelven a importar el código
        state = dict(self.__dict__)
        state["_mods"] = None
        return state

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        import numpy as np

        if self._mods is None:
            self._mods = kervyn_modules(self.folder)
        mods = self._mods
        arrays = []
        for row in rows:
            rng = self._rng if row.get("augment") else None
            arrays.append(kervyn_image(row["image"], row["task"], mods, rng, bool(row.get("augment")))[0])
        height = max(array.shape[0] for array in arrays)
        width = max(array.shape[1] for array in arrays)
        placed = []
        for array, row in zip(arrays, rows):
            if array.shape == (height, width):
                placed.append(array)
                continue
            paper = int(np.median(np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])))
            canvas = np.full((height, width), paper, dtype=np.uint8)
            top = self._rng.randint(0, height - array.shape[0]) if row.get("augment") else 0
            left = self._rng.randint(0, width - array.shape[1]) if row.get("augment") else 0
            canvas[top:top + array.shape[0], left:left + array.shape[1]] = array
            placed.append(canvas)
        batch = mods.data.collate([(array, list(row["ids"]), row["task"], list(row["prompt"])) for array, row in zip(placed, rows)],
                                  self.bos, self.eos, self.pad)
        return {"images": mods.model.normalize_images(batch["images"]), "input_ids": batch["input_ids"], "targets": batch["targets"]}


def kervyn_cer(model, tokenizer, mods: SimpleNamespace, rows: list[dict[str, Any]], device: str) -> float | None:
    """CER de la lectura del modelo (la de ``kervyn_ocr``: voraz y con el corte de bucles) sobre esos ejemplos."""

    if not rows:
        return None
    items = [{"array": kervyn_image(row["image"], row["task"], mods)[0], "task": row["task"], "page": "", "subset": "", "gt": row["target"]}
             for row in rows]
    readings = mods.eval.read_blocks(model, tokenizer, items, torch.device(device), amp=device == "cuda", max_new=1024, batch=1)
    return mean_cer([(reading["pred"], item["gt"]) for reading, item in zip(readings, items)])


def save_kervyn(base: Path, model, target: Path, config: dict[str, Any]) -> None:
    """Carpeta del modelo ajustado, como la del base: su código, su tokenizer y su configuración, con los pesos nuevos
    (sin las copias de los pesos atados, como el original). Sin la ficha del base: al publicar se escribe la suya."""

    from safetensors.torch import save_file

    target.mkdir(parents=True, exist_ok=True)
    for item in base.iterdir():
        if item.is_dir() and item.name == "kervyn_ocr":
            shutil.copytree(item, target / "kervyn_ocr", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        elif item.is_file() and item.suffix in (".json", ".py", ".txt") and item.name != "kervyn_job.json":
            shutil.copy2(item, target / item.name)
    tied = set(config.get("tied", []))
    state = {key.removeprefix("_orig_mod."): value.detach().to("cpu").contiguous() for key, value in model.state_dict().items()
             if key.removeprefix("_orig_mod.") not in tied}
    save_file(state, str(target / "model.safetensors"), metadata={"format": "pt"})


def train_kervyn(job: dict[str, Any], train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    from safetensors.torch import save_file
    from transformers import Trainer, TrainingArguments

    cfg = dict(job.get("train") or {})
    cfg["gradient_checkpointing"] = False  # no es un modelo de transformers; con 130 M no hace falta
    model_cfg = dict(job.get("model") or {})
    if job.get("method", "full") != "full":
        events.log("Kervyn OCR se entrena entero (130 M de parámetros): se usa entrenamiento completo.", "warn")
    device, _, precision = pick_device_dtype(cfg.get("precision", "auto"))
    events.stage("loading_model", model_cfg["id"])
    folder = kervyn_folder(model_cfg)
    mods = kervyn_modules(folder)
    model, tokenizer, config = load_kervyn(folder, mods)
    model._keys_to_ignore_on_save = None  # al recargar un punto de control (mejor modelo, reanudar) el Trainer lo consulta
    tied = set(config.get("tied", []))
    augment = bool(cfg.get("ocr_augment", True))
    train_rows = kervyn_rows(train_ds, mods, tokenizer, cfg, augment, events)
    eval_rows = kervyn_rows(eval_ds, mods, tokenizer, cfg, False, events, required=False) if eval_ds is not None else None
    if eval_rows is not None and len(eval_rows) == 0:
        eval_rows = None
    tasks: dict[str, int] = {}
    for task in train_rows.extra["task"]:
        tasks[task] = tasks.get(task, 0) + 1
    events.emit("data", rows_train=len(train_rows), rows_eval=len(eval_rows) if eval_rows is not None else 0, ocr_tasks=tasks,
                max_length=int(cfg.get("max_length") or 1024))
    total, trainable = count_parameters(model)
    events.emit("model", params=total, trainable_params=trainable, device=device, precision=precision, method="full", family=FAMILIES["kervyn"])
    checks = probe(eval_rows, int(cfg.get("ocr_eval_samples", 32) or 0))
    before = None
    if checks:
        events.stage("measuring", f"CER del modelo base en {len(checks)} ejemplos")
        model.to(device)
        before = kervyn_cer(model, tokenizer, mods, checks, device)
        events.log(f"CER del modelo base: {before:.2%}" if before is not None else "Sin CER del modelo base")

    class KervynTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            logits, loss = model(inputs["images"], inputs["input_ids"], inputs["targets"])
            return (loss, {"logits": logits}) if return_outputs else loss

        def _get_train_sampler(self, *args, **kwargs):
            # la firma cambia entre versiones de transformers: se acepta cualquiera
            areas = [int(shape[0]) * int(shape[1]) for shape in self.train_dataset.extra["shape"]]
            return GroupedSampler(areas, self.args.train_batch_size, int(self.args.seed))

        def floating_point_ops(self, inputs):
            return 0  # solo es una cuenta para el registro; ``KervynOCR.num_parameters`` no es el de transformers

        def _save(self, output_dir=None, state_dict=None):
            # Los pesos atados (la salida del decoder es su tabla de embeddings) no se pueden guardar dos veces en
            # safetensors: se guarda una, como el modelo original, y al cargar se vuelven a atar.
            output_dir = output_dir or self.args.output_dir
            os.makedirs(output_dir, exist_ok=True)
            state = state_dict if state_dict is not None else self.model.state_dict()
            save_file({key: value.detach().to("cpu").contiguous() for key, value in state.items() if key not in tied},
                      os.path.join(output_dir, "model.safetensors"), metadata={"format": "pt"})
            torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    steps = total_steps(len(train_rows), cfg)
    has_eval = eval_rows is not None
    args = training_arguments(TrainingArguments, out, cfg, steps, precision, has_eval, events=events, grouping=False,
                              label_names=["targets"], prediction_loss_only=True)
    collator = KervynCollator(str(folder), tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id, int(cfg.get("seed", 42)))
    trainer = KervynTrainer(model=model, args=args, train_dataset=train_rows, eval_dataset=eval_rows, data_collator=collator,
                            callbacks=[events_callback(events, out, steps, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))),
                                       *extra_callbacks(cfg, has_eval)])
    result = trainer.train(resume_from_checkpoint=job.get("resume_from") or None)
    events.stage("saving")
    target = out / "model"
    save_kervyn(folder, trainer.model, target, config)
    summary: dict[str, Any] = {"final_loss": round(float(result.training_loss), 5), "train_runtime_s": round(float(result.metrics.get("train_runtime", 0)), 1),
                               "steps": int(result.global_step), "kind": "model", "path": str(target), "family": FAMILIES["kervyn"]}
    if has_eval:
        summary["eval_loss"] = round(float(trainer.evaluate().get("eval_loss", 0.0)), 5)
    if checks:
        events.stage("measuring", "CER del modelo ajustado")
        summary["cer_before"] = before
        summary["cer"] = kervyn_cer(trainer.model, tokenizer, mods, checks, device)
    return summary


# ---------------------------------------------------------------------------------------------- transformers


def fit(image, max_side: int):
    """La imagen en RGB con su lado mayor en ``max_side`` como mucho (las grandes dan miles de tokens visuales)."""

    from PIL import Image

    image = image.convert("RGB")
    side = max(image.size)
    if max_side and side > max_side:
        scale = max_side / side
        image = image.resize((max(16, round(image.width * scale)), max(16, round(image.height * scale))), Image.LANCZOS)
    return image


def load_parts(model_cfg: dict[str, Any], kind: str, source: str | None = None) -> SimpleNamespace:
    """Procesador del modelo: en los de chat, el ``AutoProcessor``; en los codificador–decodificador, su procesador
    de imagen y su tokenizer (de su ``AutoProcessor`` o sueltos, que hay repositorios sin él)."""

    from transformers import AutoProcessor

    source = source or model_cfg["id"]
    kwargs = {"revision": model_cfg.get("revision") if source == model_cfg["id"] else None, "trust_remote_code": bool(model_cfg.get("trust_remote_code"))}
    problem = None
    try:
        processor = AutoProcessor.from_pretrained(source, **kwargs)
    except Exception as exc:  # noqa: BLE001  (algunos repositorios solo traen el tokenizer y el procesador de imagen)
        processor, problem = None, exc
    if kind == "vlm":
        if processor is None or not hasattr(processor, "apply_chat_template") or not hasattr(processor, "tokenizer"):
            raise ValueError(f"No se puede cargar el procesador de imagen y texto de «{source}» (AutoProcessor)"
                             + (f": {type(problem).__name__}: {problem}" if problem else ""))
        tokenizer = processor.tokenizer
        if not getattr(processor, "chat_template", None) and not getattr(tokenizer, "chat_template", None):
            raise ValueError(f"«{source}» no trae plantilla de chat: no sé cómo darle la imagen y la instrucción.")
        return SimpleNamespace(processor=processor, tokenizer=tokenizer, image_processor=getattr(processor, "image_processor", None))
    from transformers import AutoImageProcessor, AutoTokenizer

    image_processor = getattr(processor, "image_processor", None) or AutoImageProcessor.from_pretrained(source, **kwargs)
    tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(source, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    return SimpleNamespace(processor=processor, tokenizer=tokenizer, image_processor=image_processor)


def save_parts(parts: SimpleNamespace, target: Path) -> None:
    if parts.processor is not None and hasattr(parts.processor, "save_pretrained"):
        parts.processor.save_pretrained(str(target))
    for piece in (parts.tokenizer, parts.image_processor):
        if piece is not None:
            piece.save_pretrained(str(target))


def load_generic(model_cfg: dict[str, Any], kind: str, method: str, precision: str, lora: dict[str, Any] | None = None,
                 events: Events | None = None, source: str | None = None):
    """``(modelo, dispositivo, precisión)``; con QLoRA, en 4 bits (solo GPU NVIDIA)."""

    from transformers import AutoModelForImageTextToText, VisionEncoderDecoderModel

    from .causal import attention_implementation

    lora = lora or {}
    device, dtype, name = pick_device_dtype(precision)
    source = source or model_cfg["id"]
    kwargs: dict[str, Any] = {"revision": model_cfg.get("revision") if source == model_cfg["id"] else None,
                              "trust_remote_code": bool(model_cfg.get("trust_remote_code")), **dtype_kwargs(dtype)}
    attention = attention_implementation((model_cfg.get("attention") or None), device, events)
    if attention:
        kwargs["attn_implementation"] = attention
    if method == "qlora":
        if device != "cuda":
            raise RuntimeError("QLoRA (bitsandbytes, 4 bits) necesita una GPU NVIDIA")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=str(lora.get("quant_type") or "nf4"), bnb_4bit_use_double_quant=bool(lora.get("double_quant", True)),
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16)
        kwargs["device_map"] = {"": 0}
    cls = VisionEncoderDecoderModel if kind == "seq2seq" else AutoModelForImageTextToText
    model = cls.from_pretrained(source, **kwargs)
    if method != "qlora":
        model.to(device)
    return model, device, name


def prepare_seq2seq(model, tokenizer) -> None:
    """Un codificador–decodificador necesita saber con qué token empieza a escribir, cuál es el relleno y cuál el fin
    (muchos repositorios no lo dicen): se toman del tokenizer, en la configuración y en la de generación."""

    start = getattr(model.config, "decoder_start_token_id", None)
    if start is None:
        start = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    values = {"decoder_start_token_id": start,
              "pad_token_id": getattr(model.config, "pad_token_id", None) if getattr(model.config, "pad_token_id", None) is not None else tokenizer.pad_token_id,
              "eos_token_id": getattr(model.config, "eos_token_id", None) if getattr(model.config, "eos_token_id", None) is not None else tokenizer.eos_token_id}
    generation = getattr(model, "generation_config", None)
    for name, value in values.items():
        setattr(model.config, name, value)
        if generation is not None and getattr(generation, name, None) is None:
            setattr(generation, name, value)


def vlm_text(processor, prompt: str, target: str | None = None) -> str:
    """La conversación con la imagen y la instrucción del usuario (y, al entrenar, la respuesta del asistente)."""

    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    if target is None:
        return processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    return processor.apply_chat_template([user, {"role": "assistant", "content": [{"type": "text", "text": target}]}], tokenize=False)


def vlm_inputs(processor, texts: list[str], images: list):
    """Las entradas del procesador (cada texto con su imagen). Unos procesadores quieren las imágenes de cada texto
    en su propia lista y otros, todas seguidas: se prueba de la primera forma y, si no, de la segunda."""

    try:
        return processor(text=texts, images=[[image] for image in images], padding=True, return_tensors="pt")
    except (ValueError, TypeError, IndexError):
        return processor(text=texts, images=images, padding=True, return_tensors="pt")


class Seq2SeqCollator:
    """Lote de un codificador–decodificador: la imagen procesada y el texto con su fin, el relleno fuera de la pérdida."""

    def __init__(self, image_processor, tokenizer, max_length: int):
        self.image_processor, self.tokenizer, self.max_length = image_processor, tokenizer, max_length

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        pixels = self.image_processor(images=[open_image(row["image"]).convert("RGB") for row in rows], return_tensors="pt").pixel_values
        eos = self.tokenizer.eos_token_id
        ids = []
        for row in rows:
            tokens = self.tokenizer(row["target"], truncation=True, max_length=self.max_length)["input_ids"]
            if eos is not None and (not tokens or tokens[-1] != eos):
                tokens = tokens[: self.max_length - 1] + [eos]
            ids.append(tokens)
        longest = max(len(tokens) for tokens in ids)
        labels = torch.full((len(ids), longest), -100, dtype=torch.long)
        for row, tokens in enumerate(ids):
            labels[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        return {"pixel_values": pixels, "labels": labels}


class VlmCollator:
    """Lote de un modelo de chat: la conversación entera, con la pérdida solo en la respuesta (lo del usuario, la
    imagen incluida, y el relleno quedan fuera)."""

    def __init__(self, processor, prompt: str, max_side: int):
        self.processor, self.prompt, self.max_side = processor, prompt, max_side

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [fit(open_image(row["image"]), self.max_side) for row in rows]
        batch = vlm_inputs(self.processor, [vlm_text(self.processor, self.prompt, row["target"]) for row in rows], images)
        labels = batch["input_ids"].clone()
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        for row, image in enumerate(images):
            prefix = vlm_inputs(self.processor, [vlm_text(self.processor, self.prompt)], [image])["input_ids"].shape[1]
            labels[row, :prefix] = -100
        batch["labels"] = labels
        return dict(batch)


def decoder_limit(config: Any) -> int | None:
    """Cuántas posiciones tiene el decodificador de un codificador–decodificador (TrOCR, vit-gpt2: 512), si lo dice."""

    data = config.to_dict() if hasattr(config, "to_dict") else dict(config or {})
    decoder = data.get("decoder") or {}
    for key in ("max_position_embeddings", "n_positions", "max_target_positions"):
        if isinstance(decoder.get(key), int) and decoder[key] > 0:
            return int(decoder[key])
    return None


def generic_rows(ds, tokenizer, cfg: dict[str, Any], events: Events, required: bool = True, limit: int | None = None) -> Rows | None:
    """Revisa cada fila (imagen legible, texto no vacío y no más largo que la longitud máxima)."""

    if ds is None:
        return None
    max_tokens = int(cfg.get("max_length") or 1024)
    if limit:
        max_tokens = min(max_tokens, limit - 2)  # cabe además el fin (y el inicio) del texto
    keep: list[int] = []
    extra: dict[str, list] = {"target": [], "task": []}
    skipped = {"empty": 0, "unreadable": 0, "long": 0, "tall": 0}
    first_error = None
    for index in range(len(ds)):
        row = ds[index]
        text = "" if row.get("text") is None else str(row["text"]).strip()
        if not text:
            skipped["empty"] += 1
            continue
        try:
            open_image(row["image"])
        except (OSError, ValueError) as exc:
            skipped["unreadable"] += 1
            first_error = first_error or str(exc)
            continue
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) > max_tokens:
            skipped["long"] += 1
            continue
        keep.append(index)
        extra["target"].append(text)
        extra["task"].append(row_task(text, row.get("task"), str(cfg.get("ocr_task") or "auto")))
    report_skipped(skipped, len(ds), events, first_error, required)
    return Rows(ds, keep, extra)


@torch.inference_mode()
def read_generic(model, parts: SimpleNamespace, kind: str, image, prompt: str = DEFAULT_PROMPT, max_new: int = 1024, max_side: int = 1280) -> str:
    """Lectura voraz de una imagen con un modelo de transformers (o con su adaptador puesto)."""

    was_training = model.training
    model.eval()
    weights = next(model.parameters())
    if kind == "seq2seq":
        pixels = parts.image_processor(images=[image.convert("RGB")], return_tensors="pt").pixel_values.to(weights.device)
        if pixels.is_floating_point() and weights.is_floating_point():
            pixels = pixels.to(weights.dtype)
        limit = decoder_limit(model.config)
        if limit:
            max_new = min(max_new, limit - 1)  # más allá de sus posiciones, el decodificador falla
        out = model.generate(pixel_values=pixels, max_new_tokens=max_new, do_sample=False)
        text = parts.tokenizer.decode(out[0], skip_special_tokens=True)
    else:
        inputs = vlm_inputs(parts.processor, [vlm_text(parts.processor, prompt)], [fit(image, max_side)]).to(weights.device)
        if "pixel_values" in inputs and inputs["pixel_values"].is_floating_point() and weights.is_floating_point():
            inputs["pixel_values"] = inputs["pixel_values"].to(weights.dtype)
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        text = parts.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    model.train(was_training)
    return text.strip()


def generic_cer(model, parts: SimpleNamespace, kind: str, rows: list[dict[str, Any]], prompt: str, max_new: int, max_side: int) -> float | None:
    if not rows:
        return None
    return mean_cer([(read_generic(model, parts, kind, open_image(row["image"]), prompt, max_new, max_side), row["target"]) for row in rows])


def train_generic(job: dict[str, Any], kind: str, train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    from transformers import Trainer, TrainingArguments

    cfg = dict(job.get("train") or {})
    model_cfg = dict(job.get("model") or {})
    model_cfg.setdefault("attention", cfg.get("attention"))
    method = job.get("method", "lora")
    if kind == "seq2seq" and method != "full":
        events.log("Los modelos codificador–decodificador de visión (TrOCR, Donut…) se entrenan enteros: se usa entrenamiento completo.", "warn")
        method = "full"
    lora = dict(job.get("lora") or {})
    prompt = str(cfg.get("ocr_prompt") or "").strip() or DEFAULT_PROMPT
    max_side = int(cfg.get("ocr_max_side") or 1280)
    max_new = max(16, min(2048, int(cfg.get("max_length") or 1024)))
    events.stage("loading_model", model_cfg["id"])
    parts = load_parts(model_cfg, kind)
    limit = decoder_limit(model_config(model_cfg)) if kind == "seq2seq" else None
    train_rows = generic_rows(train_ds, parts.tokenizer, cfg, events, limit=limit)
    eval_rows = generic_rows(eval_ds, parts.tokenizer, cfg, events, required=False, limit=limit) if eval_ds is not None else None
    if eval_rows is not None and len(eval_rows) == 0:
        eval_rows = None
    events.emit("data", rows_train=len(train_rows), rows_eval=len(eval_rows) if eval_rows is not None else 0, max_length=int(cfg.get("max_length") or 1024))
    model, device, precision = load_generic(model_cfg, kind, method, cfg.get("precision", "auto"), lora, events)
    if kind == "seq2seq":
        prepare_seq2seq(model, parts.tokenizer)
    checks = probe(eval_rows, int(cfg.get("ocr_eval_samples", 32) or 0))
    before = None
    if checks:
        events.stage("measuring", f"CER del modelo base en {len(checks)} ejemplos")
        before = generic_cer(model, parts, kind, checks, prompt, max_new, max_side)
        events.log(f"CER del modelo base: {before:.2%}" if before is not None else "Sin CER del modelo base")
    if method in ("lora", "qlora"):
        from peft import get_peft_model, prepare_model_for_kbit_training

        from .causal import lora_config

        if method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)))
        elif cfg.get("gradient_checkpointing"):
            model.enable_input_require_grads()
        model = get_peft_model(model, lora_config(lora))
    total, trainable = count_parameters(model)
    events.emit("model", params=total, trainable_params=trainable, device=device, precision=precision, method=method, family=FAMILIES[kind])
    if kind == "vlm":
        for holder in (parts.processor, parts.tokenizer):
            if hasattr(holder, "padding_side"):
                holder.padding_side = "right"  # la respuesta, al final; el relleno, detrás (cuenta en la máscara de la pérdida)
        collator: Any = VlmCollator(parts.processor, prompt, max_side)
    else:
        collator = Seq2SeqCollator(parts.image_processor, parts.tokenizer,
                                   min(int(cfg.get("max_length") or 1024), limit) if limit else int(cfg.get("max_length") or 1024))
    steps = total_steps(len(train_rows), cfg)
    has_eval = eval_rows is not None
    args = training_arguments(TrainingArguments, out, cfg, steps, precision, has_eval, events=events, grouping=False, prediction_loss_only=True,
                              default_optim="paged_adamw_8bit" if method == "qlora" else "adamw_torch")
    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=eval_rows, data_collator=collator,
                      callbacks=[events_callback(events, out, steps, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))),
                                 *extra_callbacks(cfg, has_eval)])
    result = trainer.train(resume_from_checkpoint=job.get("resume_from") or None)
    events.stage("saving")
    adapter = method in ("lora", "qlora")
    target = out / ("adapter" if adapter else "model")
    trainer.model.save_pretrained(str(target), safe_serialization=True)
    save_parts(parts, target)
    summary: dict[str, Any] = {"final_loss": round(float(result.training_loss), 5), "train_runtime_s": round(float(result.metrics.get("train_runtime", 0)), 1),
                               "steps": int(result.global_step), "kind": "adapter" if adapter else "model", "path": str(target), "family": FAMILIES[kind]}
    if has_eval:
        summary["eval_loss"] = round(float(trainer.evaluate().get("eval_loss", 0.0)), 5)
    if checks:
        events.stage("measuring", "CER del modelo ajustado")
        summary["cer_before"] = before
        summary["cer"] = generic_cer(trainer.model, parts, kind, checks, prompt, max_new, max_side)
    return summary


# ---------------------------------------------------------------------------------------------- entradas


def train(job: dict[str, Any], train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    kind = model_kind(model_config(dict(job.get("model") or {})))
    if kind == "kervyn":
        return train_kervyn(job, train_ds, eval_ds, out, events)
    return train_generic(job, kind, train_ds, eval_ds, out, events)


def merge(base_id: str, adapter: Path, target: Path, model_cfg: dict[str, Any] | None = None, events: Events | None = None) -> Path:
    """Une el adaptador LoRA de un modelo de chat con imagen con su base y guarda el modelo completo (y su procesador)."""

    from peft import PeftModel

    model_cfg = {**(model_cfg or {}), "id": base_id}
    if events:
        events.stage("merging", str(target))
    model, device, _ = load_generic(model_cfg, "vlm", "full", "auto")
    if device == "cpu":
        model = model.float()
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(target), safe_serialization=True)
    save_parts(load_parts(model_cfg, "vlm", source=str(adapter)), target)
    return target


def read_file(model_id: str, path: str, adapter: str | None = None, model_cfg: dict[str, Any] | None = None, mode: str = "page",
              prompt: str | None = None, task: str = "text", max_side: int | None = None) -> str:
    """Lo que lee un modelo (o el ajustado) en una imagen o un PDF, para comparar antes y después. Kervyn OCR lee la
    página entera (maquetación y regiones) o, en ``mode="block"``, la imagen como un solo recorte de texto."""

    model_cfg = {**(model_cfg or {}), "id": model_id}
    kind = model_kind(model_config(model_cfg))
    if kind == "kervyn":
        folder = kervyn_folder(model_cfg)
        mods = kervyn_modules(folder)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if mode == "block":
            model, tokenizer, _ = load_kervyn(folder, mods)
            model.to(device).eval()
            task = task if task in OCR_TASKS else "text"
            item = {"array": kervyn_image(first_page(path), task, mods)[0], "task": task, "page": "", "subset": "", "gt": ""}
            pred = mods.eval.read_blocks(model, tokenizer, [item], torch.device(device), amp=device == "cuda", max_new=1024, batch=1)[0]["pred"]
            if task == "table":  # el modelo escribe la tabla en OTSL: se enseña en Markdown
                try:
                    table = mods.tables.from_otsl(pred)
                except Exception:  # noqa: BLE001 - si no se deja leer como tabla, tal cual
                    return pred
                # from_otsl no falla con lo que no es una tabla: da una sin filas; entonces, lo leído tal cual
                return mods.page.table_markdown(table) if table.rows else pred
            return pred
        import importlib

        return importlib.import_module("kervyn_ocr").KervynOCR.load(folder).markdown(path, pages=[0])  # como las demás familias: solo la primera página
    parts = load_parts(model_cfg, kind, source=adapter if adapter and Path(adapter).is_dir() else None)
    model, _, _ = load_generic(model_cfg, kind, "full", "auto")
    if kind == "seq2seq":
        prepare_seq2seq(model, parts.tokenizer)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return read_generic(model, parts, kind, first_page(path), (prompt or "").strip() or DEFAULT_PROMPT, max_side=int(max_side or 1280))
