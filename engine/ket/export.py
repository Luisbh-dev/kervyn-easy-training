"""Publicar el resultado en Hugging Face (repositorio privado por defecto) con una ficha que dice de qué modelo sale,
con qué datos y cómo se ha entrenado."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

TASK_TAGS = {"sft": "text-generation", "cpt": "text-generation", "embeddings": "sentence-similarity",
             "reranker": "text-ranking", "classification": "text-classification"}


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
    if kind == "adapter":
        lines += ["", "## Uso", "", "```python", "from peft import AutoPeftModelForCausalLM", "from transformers import AutoTokenizer", "",
                  "model = AutoPeftModelForCausalLM.from_pretrained(\"<este repositorio>\")",
                  "tokenizer = AutoTokenizer.from_pretrained(\"<este repositorio>\")", "```"]
    return "\n".join(lines) + "\n"


def push(folder: Path, repo: str, private: bool, job: dict[str, Any], summary: dict[str, Any], kind: str) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo, private=private, exist_ok=True)
    card = folder / "README.md"
    if not card.exists():
        card.write_text(model_card(job, summary, kind), encoding="utf-8")
    (folder / "kervyn_job.json").write_text(json.dumps({k: v for k, v in job.items() if k not in ("secrets",)}, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    api.upload_folder(folder_path=str(folder), repo_id=repo, commit_message="Kervyn Easy Training")
    return f"https://huggingface.co/{repo}"
