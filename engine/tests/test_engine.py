"""Pruebas del motor con modelos diminutos de Hugging Face, en CPU (un par de minutos en total).

    cd engine && CUDA_VISIBLE_DEVICES= python -m pytest tests -q
"""

from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from ket import cli  # noqa: E402
from ket.data import detect_format, normalize, to_messages  # noqa: E402

TINY_CAUSAL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TINY_ENCODER = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
TINY_BERT = "hf-internal-testing/tiny-random-BertModel"
TINY_VLM = "trl-internal-testing/tiny-Qwen2VLForConditionalGeneration"
TINY_VED = "hf-internal-testing/tiny-random-VisionEncoderDecoderModel-vit-gpt2"
KERVYN_OCR = "Kervyn-AI/Kervyn-OCR-130M-Preview"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def run_train(tmp_path: Path, job: dict) -> list[dict]:
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = cli.cmd_train(SimpleNamespace(job=str(tmp_path / "job.json"), events=str(tmp_path / "events.jsonl"),
                                             out=str(tmp_path / "output"), no_stdout=False))
    events = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    errors = [event for event in events if event["type"] == "error"]
    assert code == 0 and not errors, errors[:1]
    assert (tmp_path / "events.jsonl").read_text(encoding="utf-8").count("\n") == len(events)  # el fichero lleva lo mismo
    return events


# ---------------------------------------------------------------------------------------------- datos


def test_formats_are_recognised_from_their_columns():
    assert detect_format(["messages"], {"messages": [{"role": "user", "content": "hola"}]}, "sft")[0] == "messages"
    assert detect_format(["conversations"], {"conversations": [{"from": "human", "value": "hola"}]}, "sft")[0] == "messages"
    assert detect_format(["instruction", "input", "output"], {}, "sft") == ("alpaca", {"instruction": "instruction", "output": "output", "input": "input"})
    assert detect_format(["question", "answer"], {}, "sft") == ("prompt_completion", {"prompt": "question", "completion": "answer"})
    assert detect_format(["text"], {"text": "x"}, "cpt") == ("text", {"text": "text"})
    assert detect_format(["query", "positive", "negative"], {}, "embeddings")[0] == "triplets"
    assert detect_format(["sentence1", "sentence2", "score"], {"score": 0.4}, "embeddings")[0] == "scored_pairs"
    assert detect_format(["text", "label"], {}, "classification")[0] == "labeled"
    with pytest.raises(ValueError):
        detect_format(["a", "b"], {"a": 1, "b": 2}, "sft")
    assert to_messages([{"from": "gpt", "value": "hola"}]) == [{"role": "assistant", "content": "hola"}]


def test_reranker_pairs_get_a_negative_each():
    import datasets

    ds = datasets.Dataset.from_dict({"query": ["a", "b", "c"], "passage": ["pa", "pb", "pc"]})
    out = normalize(ds, "reranker", "pairs", {"anchor": "query", "positive": "passage"})
    assert len(out) == 6 and sorted(out["label"]) == [0.0] * 3 + [1.0] * 3
    for row in out:
        assert (row["label"] == 1.0) == (row["passage"] == "p" + row["query"])  # el negativo es el pasaje de otra fila


def test_only_assistant_turns_are_learned():
    from ket.causal import encode_chat, load_tokenizer

    tokenizer = load_tokenizer(TINY_CAUSAL, {}, need_template=True)
    messages = [{"role": "system", "content": "Eres Kervyn."}, {"role": "user", "content": "¿Capital de Francia?"},
                {"role": "assistant", "content": "París."}, {"role": "user", "content": "¿Y de España?"},
                {"role": "assistant", "content": "Madrid."}]
    enc = encode_chat(messages, tokenizer, 512, assistant_only=True)
    assert enc["masked"]
    learned = tokenizer.decode([token for token, label in zip(enc["input_ids"], enc["labels"]) if label != -100])
    assert "París" in learned and "Madrid" in learned and "Francia" not in learned and "Kervyn" not in learned


# ---------------------------------------------------------------------------------------------- entrenamiento


def test_lora_chat_fine_tuning_runs_end_to_end(tmp_path):
    rows = [{"messages": [{"role": "user", "content": f"Pregunta {i}"}, {"role": "assistant", "content": f"Respuesta {i}"}]} for i in range(40)]
    write_jsonl(tmp_path / "train.jsonl", rows)
    job = {"task": "sft", "model": {"id": TINY_CAUSAL}, "method": "lora", "data": {"train": "train.jsonl", "eval_fraction": 0.1},
           "lora": {"r": 4, "alpha": 8}, "train": {"epochs": 1, "batch_size": 4, "grad_accum": 1, "lr": 1e-3, "max_length": 64, "logging_steps": 2},
           "output": {"merge": True}}
    events = run_train(tmp_path, job)
    kinds = [event["type"] for event in events]
    assert kinds[0] == "start" and kinds[-1] == "done" and "progress" in kinds and "eval" in kinds
    done = events[-1]
    assert done["kind"] == "adapter" and (tmp_path / "output" / "adapter" / "adapter_config.json").exists()
    assert (tmp_path / "output" / "merged" / "config.json").exists() and done["merged_path"].endswith("merged")
    model = next(event for event in events if event["type"] == "model")
    assert 0 < model["trainable_params"] < model["params"]
    progress = [event for event in events if event["type"] == "progress"]
    assert progress[-1]["total_steps"] >= progress[-1]["step"] > 0 and "loss" in progress[0]


def test_continued_pretraining_with_plain_text(tmp_path):
    (tmp_path / "corpus.txt").write_text("\n\n".join(f"Párrafo número {i} del corpus de prueba." * 5 for i in range(30)), encoding="utf-8")
    job = {"task": "cpt", "model": {"id": TINY_CAUSAL}, "method": "full", "data": {"train": "corpus.txt"},
           "train": {"epochs": 1, "batch_size": 2, "max_length": 32, "logging_steps": 1, "max_steps": 4}}
    events = run_train(tmp_path, job)
    assert events[-1]["kind"] == "model" and (tmp_path / "output" / "model" / "config.json").exists()


def test_embeddings_and_reranker_and_classifier(tmp_path):
    pairs = [{"query": f"consulta {i}", "positive": f"pasaje que responde a {i}"} for i in range(24)]
    write_jsonl(tmp_path / "pairs.jsonl", pairs)
    base = {"data": {"train": "pairs.jsonl"}, "train": {"epochs": 1, "batch_size": 4, "lr": 5e-5, "max_length": 32, "logging_steps": 2}}
    for task, model in (("embeddings", TINY_ENCODER), ("reranker", TINY_BERT)):
        folder = tmp_path / task
        folder.mkdir()
        write_jsonl(folder / "pairs.jsonl", pairs)
        events = run_train(folder, {"task": task, "model": {"id": model}, "method": "full", **base})
        assert events[-1]["type"] == "done" and (folder / "output" / "model").exists()
    folder = tmp_path / "classification"
    folder.mkdir()
    write_jsonl(folder / "labeled.jsonl", [{"text": f"texto {i}", "label": "bueno" if i % 2 else "malo"} for i in range(24)])
    events = run_train(folder, {"task": "classification", "model": {"id": TINY_BERT}, "method": "full",
                                "data": {"train": "labeled.jsonl", "eval_fraction": 0.2}, "train": base["train"]})
    data = [event for event in events if event["type"] == "data" and "labels" in event]
    assert data and data[0]["labels"] == ["bueno", "malo"] and "accuracy" in events[-1]


def test_a_stop_file_ends_training_early_and_saves(tmp_path):
    rows = [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(64)]
    write_jsonl(tmp_path / "train.jsonl", rows)
    (tmp_path / "output").mkdir()
    job = {"task": "sft", "model": {"id": TINY_CAUSAL}, "method": "lora", "data": {"train": "train.jsonl"},
           "train": {"epochs": 3, "batch_size": 2, "max_length": 32, "logging_steps": 1}}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")

    from ket import common

    original = common.events_callback

    def stopping(events, out, total, examples):
        callback = original(events, out, total, examples)
        step_end = callback.on_step_end

        def on_step_end(args, state, control, **kwargs):
            if state.global_step == 3:
                (out / "STOP").write_text("", encoding="utf-8")
            return step_end(args, state, control, **kwargs)

        callback.on_step_end = on_step_end
        return callback

    import ket.causal as causal

    causal.events_callback = stopping
    try:
        events = run_train(tmp_path, job)
    finally:
        causal.events_callback = original
    assert events[-1]["type"] == "done" and events[-1]["steps"] == 3
    assert any(event["type"] == "log" and "Parada" in event["message"] for event in events)


# ---------------------------------------------------------------------------------------------- ajustes avanzados


def test_advanced_options_reach_the_trainer_and_the_adapter(tmp_path):
    """Modo avanzado: optimizador, programación con tasa mínima, rsLoRA + DoRA en capas concretas, NEFTune, mensaje de
    sistema, agrupar por longitud y parada temprana con el mejor punto."""

    rows = [{"messages": [{"role": "user", "content": f"Pregunta {i}"}, {"role": "assistant", "content": f"Respuesta {i}"}]} for i in range(48)]
    write_jsonl(tmp_path / "train.jsonl", rows)
    job = {"task": "sft", "model": {"id": TINY_CAUSAL}, "method": "lora",
           "data": {"train": "train.jsonl", "eval_fraction": 0.2, "system_prompt": "Eres el asistente de Acme."},
           "lora": {"r": 4, "alpha": 8, "rslora": True, "dora": True, "target_modules": "q_proj, v_proj"},
           "train": {"epochs": 2, "batch_size": 4, "grad_accum": 1, "lr": 1e-3, "max_length": 64, "logging_steps": 1, "optimizer": "adamw_torch",
                     "scheduler": "cosine_with_min_lr", "min_lr_ratio": 0.2, "neftune": 5, "group_by_length": True, "eval_steps": 2,
                     "early_stopping": 2, "save_total_limit": 1, "adam_beta2": 0.98, "attention": "eager"}}
    seen = {}
    from transformers import Trainer

    original = Trainer.__init__

    def spy(self, *args, **kwargs):
        seen["args"] = kwargs["args"]
        seen["callbacks"] = [type(callback).__name__ for callback in kwargs.get("callbacks") or []]
        seen["first"] = kwargs["train_dataset"][0]
        original(self, *args, **kwargs)

    Trainer.__init__ = spy
    try:
        events = run_train(tmp_path, job)
    finally:
        Trainer.__init__ = original
    args = seen["args"]
    assert args.lr_scheduler_type.value == "cosine_with_min_lr" and args.lr_scheduler_kwargs == {"min_lr_rate": 0.2}
    assert args.neftune_noise_alpha == 5 and args.load_best_model_at_end and args.save_steps == args.eval_steps == 2
    assert args.adam_beta2 == 0.98 and args.save_total_limit == 1 and "EarlyStoppingCallback" in seen["callbacks"]
    assert getattr(args, "train_sampling_strategy", "group_by_length") == "group_by_length" or getattr(args, "group_by_length", False)
    config = json.loads((tmp_path / "output" / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["use_rslora"] and config["use_dora"] and sorted(config["target_modules"]) == ["q_proj", "v_proj"]
    assert events[-1]["type"] == "done"


def test_system_prompt_is_added_only_where_missing():
    import datasets

    from ket.data import with_system

    ds = datasets.Dataset.from_dict({"messages": [[{"role": "user", "content": "hola"}],
                                                  [{"role": "system", "content": "propio"}, {"role": "user", "content": "hola"}]]})
    out = with_system(ds, "Eres Kervyn.")
    assert out[0]["messages"][0] == {"role": "system", "content": "Eres Kervyn."}
    assert out[1]["messages"][0]["content"] == "propio" and len(out[1]["messages"]) == 2


def test_embedding_losses_matryoshka_and_label_smoothing(tmp_path):
    from ket.encoders import matryoshka_dims

    assert matryoshka_dims("768, 256,64", 512) == [512, 256, 64] and matryoshka_dims("", 512) == [] and matryoshka_dims("128", 128) == []
    pairs = [{"query": f"consulta {i}", "positive": f"pasaje que responde a {i}"} for i in range(24)]
    write_jsonl(tmp_path / "pairs.jsonl", pairs)
    train = {"epochs": 1, "batch_size": 8, "lr": 5e-5, "max_length": 32, "logging_steps": 1, "embed_loss": "cached_mnrl", "mini_batch_size": 4,
             "matryoshka_dims": "64, 32"}
    events = run_train(tmp_path, {"task": "embeddings", "model": {"id": TINY_ENCODER}, "method": "full", "data": {"train": "pairs.jsonl"}, "train": train})
    model = next(event for event in events if event["type"] == "model")
    assert model["loss"].startswith("Matryoshka(CachedMultipleNegativesRankingLoss") and events[-1]["type"] == "done"

    # una pérdida que no casa con los datos es un error claro, no un fallo a mitad
    (tmp_path / "bad").mkdir()
    write_jsonl(tmp_path / "bad" / "pairs.jsonl", pairs)
    (tmp_path / "bad" / "job.json").write_text(json.dumps({"task": "embeddings", "model": {"id": TINY_ENCODER}, "method": "full",
                                                           "data": {"train": "pairs.jsonl"}, "train": {**train, "embed_loss": "cosent"}}), encoding="utf-8")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = cli.cmd_train(SimpleNamespace(job=str(tmp_path / "bad" / "job.json"), events=None, out=str(tmp_path / "bad" / "output"), no_stdout=False))
    errors = [json.loads(line) for line in buffer.getvalue().splitlines() if '"error"' in line]
    assert code != 0 and errors and "puntuación" in errors[-1]["message"]

    folder = tmp_path / "classification"
    folder.mkdir()
    write_jsonl(folder / "labeled.jsonl", [{"text": f"texto {i}", "label": "bueno" if i % 2 else "malo"} for i in range(24)])
    seen = {}
    from transformers import Trainer

    original = Trainer.__init__

    def spy(self, *args, **kwargs):
        seen["args"] = kwargs["args"]
        original(self, *args, **kwargs)

    Trainer.__init__ = spy
    try:
        run_train(folder, {"task": "classification", "model": {"id": TINY_BERT}, "method": "full", "data": {"train": "labeled.jsonl"},
                           "train": {"epochs": 1, "batch_size": 4, "lr": 5e-5, "max_length": 32, "label_smoothing": 0.1, "neftune": 5}})
    finally:
        Trainer.__init__ = original
    assert seen["args"].label_smoothing_factor == 0.1 and seen["args"].neftune_noise_alpha is None


# ---------------------------------------------------------------------------------------------- OCR


def text_image(text: str, path: Path, size: tuple[int, int] = (256, 32), mode: str = "L") -> Path:
    from PIL import Image, ImageDraw

    image = Image.new(mode, size, 255 if mode == "L" else "white")
    ImageDraw.Draw(image).text((4, max(2, size[1] // 2 - 6)), text, fill=0 if mode == "L" else "black")
    image.save(path)
    return path


def ocr_folder(folder: Path, count: int, mode: str = "L", size: tuple[int, int] = (256, 32)) -> Path:
    """Carpeta de OCR: cada imagen de una línea de texto junto a su transcripción (foto.png + foto.gt.txt)."""

    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        text = f"Linea {i} del documento"
        text_image(text, folder / f"linea-{i:02d}.png", size, mode)
        (folder / f"linea-{i:02d}.gt.txt").write_text(text + "\n", encoding="utf-8")
    return folder


def tiny_kervyn_ocr(folder: Path) -> Path:
    """Un Kervyn OCR diminuto con pesos al azar: el código y el tokenizer del de verdad, la arquitectura en pequeño."""

    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from tokenizers import Tokenizer

    from ket.ocr import kervyn_modules

    source = Path(snapshot_download(KERVYN_OCR, allow_patterns=["kervyn_ocr/*", "tokenizer.json", "ocr.py"]))
    shutil.copytree(source, folder)
    vocab = Tokenizer.from_file(str(folder / "tokenizer.json")).get_vocab_size(with_added_tokens=True)
    config = {"model_type": "kervyn-ocr", "tied": ["decoder.lm_head.weight"], "tasks": ["text", "table", "formula", "layout"],
              "ocr_config": {"enc_dim": 32, "enc_layers": 1, "enc_heads": 2, "enc_ffn": 64, "stem_channels": [8, 8, 16], "in_channels": 1,
                             "merge": 2, "rope_theta": 100.0, "proj_hidden": 64, "decoder_layers": [0],
                             "decoder": {"vocab_size": vocab, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "ffn_hidden": 64,
                                         "max_seq_len": 4096, "rope_theta": 10000.0, "tie_embeddings": True, "dropout": 0.0, "norm_eps": 1e-5}}}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    mods = kervyn_modules(folder)
    model = mods.model.KervynOCR(mods.model.OCRConfig(**config["ocr_config"]))
    save_file({key: value.contiguous() for key, value in model.state_dict().items() if key not in config["tied"]}, str(folder / "model.safetensors"))
    return folder


def test_ocr_data_is_recognised_from_files_and_folders(tmp_path):
    from ket.data import load_local, prepare
    from ket.ocr import cer, markdown_rows, row_task, strip_math

    assert detect_format(["file_name", "transcription"], {}, "ocr") == ("image_text", {"image": "file_name", "text": "transcription"})
    assert detect_format(["image", "text", "task"], {}, "ocr")[1]["task"] == "task"
    with pytest.raises(ValueError):
        detect_format(["text"], {"text": "x"}, "ocr")
    # carpeta con cada imagen junto a su texto (la imagen que no lo tiene no cuenta)
    folder = ocr_folder(tmp_path / "lineas", 3)
    text_image("sin texto", folder / "suelta.png")
    ds = load_local(folder, "ocr")
    assert len(ds) == 3 and ds[0]["text"] == "Linea 0 del documento" and Path(ds[0]["image"]).is_absolute()
    # fichero con las rutas de las imágenes relativas a su carpeta
    write_jsonl(folder / "datos.jsonl", [{"file_name": f"linea-{i:02d}.png", "transcription": f"Linea {i} del documento"} for i in range(3)])
    train, _, info = prepare({"train": str(folder / "datos.jsonl")}, "ocr")
    assert info["format"] == "image_text" and Path(train[1]["image"]) == folder / "linea-01.png"
    assert row_task("| a | b |\n|---|---|\n| 1 | 2 |", None, "auto") == "table" and row_task("$$x^2$$", None, "auto") == "formula"
    assert row_task("hola", "tabla", "auto") == "table" and row_task("hola", None, "formula") == "formula"
    assert markdown_rows("| a | b |\n|:--|--:|\n| 1 | 2 |") == [["a", "b"], ["1", "2"]] and markdown_rows("a | b") is None
    assert strip_math("$$ \\frac{1}{2} $$") == "\\frac{1}{2}"
    assert cer("hola", "hola") == 0 and abs(cer("hola", "hila") - 0.25) < 1e-9 and cer("", "abc") == 1.0


def test_repository_folders_read_code_and_skip_dependencies(tmp_path):
    from ket.data import load_local

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hola')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Proyecto\n", encoding="utf-8")
    (tmp_path / "node_modules" / "x").mkdir(parents=True)
    (tmp_path / "node_modules" / "x" / "index.js").write_text("module.exports = 1\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")
    assert sorted(load_local(tmp_path, "cpt", ["py", "md", "js"])["text"]) == ["# Proyecto\n", "print('hola')\n"]
    assert load_local(tmp_path, "cpt")["text"] == ["# Proyecto\n"]  # sin extensiones: los .txt y .md de siempre


def test_kervyn_ocr_fine_tuning_runs_end_to_end(tmp_path):
    model = tiny_kervyn_ocr(tmp_path / "kervyn-ocr-mini")
    from ket.ocr import kervyn_modules, kervyn_target, load_kervyn

    mods = kervyn_modules(model)
    assert kervyn_target("| a | b |\n|---|---|\n| 1 | 2 |", "table", mods) == ("table", "<ched>a<ched>b<nl><fcel>1<fcel>2<nl>")
    assert kervyn_target("<table><tr><td>x</td></tr></table>", "table", mods) == ("table", "<fcel>x<nl>")
    assert kervyn_target("$$x^2$$", "formula", mods) == ("formula", "x^2")
    data = ocr_folder(tmp_path / "datos", 24)
    text_image("a   b", data / "tabla.png", (128, 64))
    (data / "tabla.md").write_text("| a | b |\n|---|---|\n| 1 | 2 |", encoding="utf-8")
    job = {"task": "ocr", "model": {"id": str(model)}, "method": "full", "data": {"train": str(data), "eval_fraction": 0.2},
           "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "max_length": 64, "logging_steps": 1, "save_steps": 2, "ocr_eval_samples": 2}}
    events = run_train(tmp_path, job)
    done = events[-1]
    assert done["kind"] == "model" and done["family"] == "kervyn-ocr" and done["cer_before"] is not None and 0 <= done["cer"] <= 1
    assert "eval_loss" in done and any(event["type"] == "eval" for event in events)
    assert next(event for event in events if event["type"] == "data" and "ocr_tasks" in event)["ocr_tasks"]["text"] > 0
    out = tmp_path / "output" / "model"
    assert (out / "kervyn_ocr" / "ocr_model.py").exists() and (out / "tokenizer.json").exists() and not (out / "README.md").exists()
    assert list((tmp_path / "output" / "checkpoints").glob("checkpoint-*/model.safetensors"))  # los pesos atados se guardan una vez
    reloaded, _, _ = load_kervyn(out, kervyn_modules(out))  # se carga igual que el modelo base
    assert sum(parameter.numel() for parameter in reloaded.parameters()) > 0


def test_vision_language_ocr_with_lora_and_merge(tmp_path):
    data = ocr_folder(tmp_path / "datos", 24, mode="RGB", size=(64, 64))
    job = {"task": "ocr", "model": {"id": TINY_VLM}, "method": "lora", "lora": {"r": 4, "alpha": 8}, "output": {"merge": True},
           "data": {"train": str(data), "eval_fraction": 0.2},
           "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "max_length": 64, "logging_steps": 1, "ocr_eval_samples": 2, "ocr_prompt": "OCR"}}
    events = run_train(tmp_path, job)
    done = events[-1]
    assert done["kind"] == "adapter" and done["family"] == "image-text-to-text" and done["merged_path"].endswith("merged") and "cer" in done
    assert (tmp_path / "output" / "adapter" / "adapter_config.json").exists() and (tmp_path / "output" / "merged" / "config.json").exists()
    model = next(event for event in events if event["type"] == "model")
    assert 0 < model["trainable_params"] < model["params"]

    from ket.ocr import read_file

    assert isinstance(read_file(TINY_VLM, str(data / "linea-00.png"), str(tmp_path / "output" / "adapter"), prompt="OCR"), str)


def test_vision_encoder_decoder_ocr_trains_whole(tmp_path):
    data = ocr_folder(tmp_path / "datos", 12, mode="RGB", size=(64, 32))
    job = {"task": "ocr", "model": {"id": TINY_VED}, "method": "lora", "data": {"train": str(data)},
           "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "max_length": 32, "logging_steps": 1}}
    events = run_train(tmp_path, job)
    assert events[-1]["kind"] == "model" and events[-1]["family"] == "vision-encoder-decoder"
    assert any(event["type"] == "log" and "enteros" in event["message"] for event in events)
    assert (tmp_path / "output" / "model" / "config.json").exists()


def test_kervyn_ocr_best_at_end_and_groups_batches_by_size(tmp_path):
    model = tiny_kervyn_ocr(tmp_path / "kervyn-ocr-mini")
    data = ocr_folder(tmp_path / "datos", 24)
    text_image("a   b", data / "tabla.png", (256, 96))
    (data / "tabla.gt.txt").write_text("a b", encoding="utf-8")
    job = {"task": "ocr", "model": {"id": str(model)}, "method": "full", "data": {"train": str(data), "eval_fraction": 0.2},
           "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "max_length": 64, "logging_steps": 1, "save_steps": 2, "eval_steps": 2,
                     "best_at_end": True, "ocr_eval_samples": 2}}
    events = run_train(tmp_path, job)  # antes fallaba al recargar el mejor punto de control
    assert events[-1]["kind"] == "model" and (tmp_path / "output" / "model" / "model.safetensors").exists()

    from ket.ocr import GroupedSampler

    areas = [100] * 20 + [10000] * 20
    order = list(GroupedSampler(areas, 4, seed=1))
    assert sorted(order) == list(range(40))
    batches = [order[i:i + 4] for i in range(0, 40, 4)]
    assert all(len({areas[index] for index in batch}) == 1 for batch in batches)  # lienzos del mismo tamaño en cada lote


def test_an_unusable_eval_set_is_dropped_with_a_warning(tmp_path):
    model = tiny_kervyn_ocr(tmp_path / "kervyn-ocr-mini")
    data = ocr_folder(tmp_path / "datos", 12)
    write_jsonl(tmp_path / "eval.jsonl", [{"image": "no-existe.png", "text": "texto"}])
    job = {"task": "ocr", "model": {"id": str(model)}, "method": "full", "data": {"train": str(data), "eval": str(tmp_path / "eval.jsonl")},
           "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "max_length": 64, "logging_steps": 1}}
    events = run_train(tmp_path, job)
    assert events[-1]["kind"] == "model"
    assert any(event["type"] == "log" and "evaluación" in event["message"] for event in events)


def test_image_paths_with_backslashes_and_path_objects_and_odd_pixels(tmp_path):
    from PIL import Image

    from ket.data import prepare
    from ket.ocr import open_image

    folder = ocr_folder(tmp_path / "datos", 2)
    (folder / "imgs").mkdir()
    text_image("x", folder / "imgs" / "a.png")
    write_jsonl(folder / "datos.jsonl", [{"file_name": "imgs" + chr(92) + "a.png", "transcription": "x"},
                                         {"file_name": {"path": "linea-00.png"}, "transcription": "y"}])
    train, _, _ = prepare({"train": str(folder / "datos.jsonl")}, "ocr")
    for row in train:
        assert open_image(row["image"]).size[0] > 0
    assert open_image("imgs" + chr(92) + "a.png", folder).size[0] > 0
    # foto de móvil (orientación EXIF 6): se endereza
    photo = Image.new("RGB", (40, 10), "white")
    exif = Image.Exif()
    exif[274] = 6
    photo.save(tmp_path / "foto.jpg", exif=exif)
    assert open_image(str(tmp_path / "foto.jpg")).size == (10, 40)
    # gris de 16 bits: la tinta oscura no se vuelve blanca
    import numpy as np

    scan = np.full((8, 8), 60000, dtype=np.uint16)
    scan[2:4, 2:4] = 1000
    Image.fromarray(scan).save(tmp_path / "scan.tiff")
    values = np.asarray(open_image(str(tmp_path / "scan.tiff")).convert("L"))
    assert values[2, 2] < 20 and values[0, 0] > 200
