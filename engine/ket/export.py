"""Publicar el resultado en Hugging Face (repositorio privado por defecto) con una ficha que dice de qué modelo sale,
con qué datos y cómo se ha entrenado."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

TASK_TAGS = {"sft": "text-generation", "cpt": "text-generation", "embeddings": "sentence-similarity",
             "reranker": "text-ranking", "classification": "text-classification", "ocr": "image-to-text"}

#: Cómo se usa el resultado de un ajuste de OCR, según la familia del modelo.
OCR_USAGE = {
    "kervyn-ocr": ["```python", "import sys", "from huggingface_hub import snapshot_download", "",
                   "folder = snapshot_download(\"<este repositorio>\")", "sys.path.insert(0, folder)", "from kervyn_ocr import KervynOCR", "",
                   "ocr = KervynOCR.load(folder)", "print(ocr.markdown(\"documento.pdf\"))", "```"],
    "vision-encoder-decoder": ["```python", "from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel", "",
                               "model = VisionEncoderDecoderModel.from_pretrained(\"<este repositorio>\")",
                               "processor = AutoImageProcessor.from_pretrained(\"<este repositorio>\")",
                               "tokenizer = AutoTokenizer.from_pretrained(\"<este repositorio>\")", "```"],
    "image-text-to-text": ["```python", "from transformers import AutoModelForImageTextToText, AutoProcessor", "",
                           "model = AutoModelForImageTextToText.from_pretrained(\"<este repositorio>\")",
                           "processor = AutoProcessor.from_pretrained(\"<este repositorio>\")", "```"],
}


def model_card(job: dict[str, Any], summary: dict[str, Any], kind: str) -> str:
    base = job["model"]["id"]
    data = job.get("data") or {}
    train = job.get("train") or {}
    dataset = data.get("train") if data.get("source") == "hub" else "datos propios"
    lines = ["---", f"base_model: {base}", f"pipeline_tag: {TASK_TAGS.get(job['task'], 'text-generation')}"]
    if kind == "adapter":
        lines += ["library_name: peft"]
    lines += ["tags:", "  - kervyn-easy-training", f"  - {job.get('method', 'lora')}", "---", "",
              f"# {job.get('name') or Path(summary.get('path', 'modelo')).name}", "",
              f"Ajuste fino de [{base}](https://huggingface.co/{base}) hecho con Kervyn Easy Training.", "",
              "| | |", "|---|---|", f"| Tarea | {job['task']} |", f"| Método | {job.get('method', 'lora')} |",
              f"| Datos | {dataset} |", f"| Épocas | {train.get('epochs')} |", f"| Tasa de aprendizaje | {train.get('lr')} |",
              f"| Pérdida final | {summary.get('final_loss')} |"]
    if summary.get("eval_loss") is not None:
        lines.append(f"| Pérdida de evaluación | {summary['eval_loss']} |")
    if summary.get("cer") is not None:
        before = f" (antes: {summary['cer_before']:.2%})" if summary.get("cer_before") is not None else ""
        lines.append(f"| Error por carácter (CER) | {summary['cer']:.2%}{before} |")
    if job["task"] == "ocr" and kind == "adapter":
        lines += ["", "## Uso", "", "```python", "from peft import PeftModel", "from transformers import AutoModelForImageTextToText, AutoProcessor", "",
                  f"model = AutoModelForImageTextToText.from_pretrained(\"{base}\")",
                  "model = PeftModel.from_pretrained(model, \"<este repositorio>\")",
                  "processor = AutoProcessor.from_pretrained(\"<este repositorio>\")", "```"]
    elif job["task"] == "ocr" and summary.get("family") in OCR_USAGE:
        lines += ["", "## Uso", "", *OCR_USAGE[summary["family"]]]
    elif kind == "adapter":
        lines += ["", "## Uso", "", "```python", "from peft import AutoPeftModelForCausalLM", "from transformers import AutoTokenizer", "",
                  "model = AutoPeftModelForCausalLM.from_pretrained(\"<este repositorio>\")",
                  "tokenizer = AutoTokenizer.from_pretrained(\"<este repositorio>\")", "```"]
    return "\n".join(lines) + "\n"


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    """El trabajo tal como se publica (``kervyn_job.json``): sin secretos y, en datos propios, sin el repositorio (servidor,
    nombre, rama, commit) ni las rutas de este equipo, de ninguna de las partes."""

    published = {k: v for k, v in job.items() if k not in ("secrets",)}
    data = dict(published.get("data") or {})
    if data.get("source") != "hub":
        git = data.get("source") == "git"

        def name_of(path: Any) -> str:
            return Path(str(path).replace("\\", "/")).name

        def inner_name(origin: dict[str, Any]) -> str:
            # la carpeta bajada se llama «<rama>-<commit>»: tampoco sale; solo el fichero o carpeta usado dentro
            inner = str(origin.get("path") or ".")
            return name_of(inner) if inner and inner != "." else "repositorio"

        origin = data.pop("repo", None) or {}
        for key in ("train", "eval"):
            if isinstance(data.get(key), str) and data[key]:
                if git:
                    data[key] = inner_name(origin) if key == "train" else "repositorio"
                else:
                    data[key] = name_of(data[key])
        if isinstance(data.get("parts"), list):
            data["parts"] = [{"train": inner_name(part.get("repo") or {}) if git else name_of(part.get("train") or ""),
                              "extensions": list(part.get("extensions") or [])}
                             for part in data["parts"] if isinstance(part, dict)]
    published["data"] = data
    return published


def push(folder: Path, repo: str, private: bool, job: dict[str, Any], summary: dict[str, Any], kind: str) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo, private=private, exist_ok=True)
    card = folder / "README.md"
    if not card.exists():
        card.write_text(model_card(job, summary, kind), encoding="utf-8")
    published = public_job(job)
    (folder / "kervyn_job.json").write_text(json.dumps(published, indent=1, ensure_ascii=False), encoding="utf-8")
    api.upload_folder(folder_path=str(folder), repo_id=repo, commit_message="Kervyn Easy Training")
    return f"https://huggingface.co/{repo}"
