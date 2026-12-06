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


# ---------------------------------------------------------------------------------------------- varias partes


def repo_folder(path: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    return path


def git_origin(name: str, inner: str = ".") -> dict:
    return {"provider": "github", "host": "github.com", "repo": name, "branch": "main", "commit": "abc1234", "path": inner}


def git_part(path: Path, name: str, inner: str = ".", extensions: list[str] | None = None) -> dict:
    return {"train": str(path), "extensions": extensions or [], "repo": git_origin(name, inner)}


def local_part(path: Path, extensions: list[str] | None = None) -> dict:
    return {"train": str(path), "extensions": extensions or [], "repo": None}


def multi_spec(parts: list[dict], **extra) -> dict:
    first = parts[0]
    return {"source": "git", "train": first["train"], "extensions": first["extensions"], "repo": first["repo"], "parts": parts, **extra}


def test_several_repositories_are_one_data_set(tmp_path):
    from ket.data import data_parts, prepare

    one = repo_folder(tmp_path / "uno", {"a.py": "x = 1\n", "b.py": "y = 2\n", "node_modules/z/i.py": "no\n", "README.md": "# uno\n"})
    two = repo_folder(tmp_path / "dos", {"c.md": "# c\n", "src/d.js": "d()\n", "vendor/e.js": "no\n", "f.py": "no\n"})
    spec = multi_spec([git_part(one, "acme/uno", extensions=["py"]), git_part(two, "acme/dos", extensions=["md", "js"])])
    assert [part["train"] for part in data_parts(spec)] == [str(one), str(two)]
    train, evaluation, info = prepare(spec, "cpt")
    assert len(train) == 2 + 2 and evaluation is None  # sin node_modules ni vendor, y cada parte con sus extensiones
    assert info["parts"] == [{"name": "acme/uno", "rows": 2, "format": "text"}, {"name": "acme/dos", "rows": 2, "format": "text"}]
    assert info["rows_train"] == 4 and info["format"] == "text" and "warnings" not in info
    # sin partes (o con la lista vacía) hay una sola, la del espejo; con el Hub, una lista de antes (sin origen) se ignora
    old = {"source": "git", "train": str(one), "extensions": ["py"]}
    assert data_parts(old) == data_parts({**old, "parts": []}) == [
        {"source": "git", "train": str(one), "extensions": ["py"], "repo": None, "config": "", "split": "", "max_rows": None, "ocr_task": None}]
    assert data_parts({"source": "hub", "train": "a/b", "config": "es", "parts": [{"train": "x"}]}) == [
        {"source": "hub", "train": "a/b", "extensions": [], "repo": None, "config": "es", "split": "train", "max_rows": None, "ocr_task": None}]
    assert data_parts({}) == []
    train, _, info = prepare(old, "cpt")
    assert len(train) == 2 and "parts" not in info
    assert data_parts(multi_spec([git_part(one, "acme/uno", "src")]))[0]["repo"]["path"] == "src"


def test_chat_parts_are_aligned_and_text_with_chat_is_refused(tmp_path):
    from ket.data import prepare

    chat = write_jsonl(tmp_path / "chat.jsonl", [{"messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "qué tal"}]}] * 3)
    (tmp_path / "qa.csv").write_text("prompt,completion\nuno,dos\ntres,cuatro\n", encoding="utf-8")
    train, _, info = prepare(multi_spec([local_part(chat), local_part(tmp_path / "qa.csv")]), "sft")
    assert len(train) == 5 and train.column_names == ["messages"] and train[4]["messages"][1]["content"] == "cuatro"
    assert [p["format"] for p in info["parts"]] == ["messages", "prompt_completion"]
    code = repo_folder(tmp_path / "codigo", {"a.md": "# doc\n"})
    chats = {"train": str(chat), "extensions": [], "repo": git_origin("acme/charlas")}
    with pytest.raises(ValueError) as error:
        prepare(multi_spec([git_part(code, "acme/codigo", extensions=["md"]), chats]), "sft")
    message = str(error.value)
    assert "acme/codigo" in message and "acme/charlas" in message and "cpt" in message


def test_ocr_parts_fill_missing_task_and_columns_rule_applies_per_part(tmp_path):
    from ket.data import prepare

    one = ocr_folder(tmp_path / "uno", 3)
    two = ocr_folder(tmp_path / "dos", 2)
    for path in two.glob("*.gt.txt"):
        path.unlink()
    write_jsonl(two / "metadata.jsonl", [{"file_name": f"linea-{i:02d}.png", "text": f"Linea {i}", "task": "table" if i else "text"} for i in range(2)])
    train, _, info = prepare(multi_spec([local_part(one), local_part(two)]), "ocr")
    assert len(train) == 5 and train.column_names == ["image", "text", "task"]
    assert [row["task"] for row in train] == [None, None, None, "text", "table"]
    assert Path(train[3]["image"]) == two / "linea-00.png"
    # columnas indicadas a mano: valen donde existen todas; la otra parte se detecta sola
    write_jsonl(tmp_path / "a.jsonl", [{"q": "uno", "a": "dos"}, {"q": "tres", "a": "cuatro"}])
    (tmp_path / "b.csv").write_text("question,answer\ncinco,seis\n", encoding="utf-8")
    spec = multi_spec([local_part(tmp_path / "a.jsonl"), local_part(tmp_path / "b.csv")],
                      format="prompt_completion", columns={"prompt": "q", "completion": "a"})
    train, _, info = prepare(spec, "sft")
    assert len(train) == 3 and info["columns"] == {"prompt": "q", "completion": "a"}
    assert [m["messages"][0]["content"] for m in train] == ["uno", "tres", "cinco"]


def test_embedding_negatives_are_dropped_with_a_warning_and_labels_become_text(tmp_path):
    from ket.data import prepare

    (tmp_path / "t.csv").write_text("anchor,positive,negative\na,b,c\nd,e,f\n", encoding="utf-8")
    (tmp_path / "p.csv").write_text("anchor,positive\ng,h\n", encoding="utf-8")
    train, _, info = prepare(multi_spec([local_part(tmp_path / "t.csv"), local_part(tmp_path / "p.csv")]), "embeddings")
    assert train.column_names == ["anchor", "positive"] and len(train) == 3 and len(info["warnings"]) == 1
    (tmp_path / "s.csv").write_text("anchor,positive,label\na,b,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scored_pairs"):
        prepare(multi_spec([local_part(tmp_path / "s.csv"), local_part(tmp_path / "p.csv")]), "embeddings")
    (tmp_path / "n.csv").write_text("text,label\nhola,1\nadios,0\n", encoding="utf-8")
    (tmp_path / "w.csv").write_text("text,label\nhey,pos\n", encoding="utf-8")
    train, _, _ = prepare(multi_spec([local_part(tmp_path / "n.csv"), local_part(tmp_path / "w.csv")]), "classification")
    assert [row["label"] for row in train] == ["1", "0", "pos"]


def test_max_rows_applies_to_the_combined_parts_and_preview_lists_them(tmp_path):
    from ket.data import prepare, preview

    one = repo_folder(tmp_path / "uno", {f"{i}.md": f"doc {i}\n" for i in range(5)})
    two = repo_folder(tmp_path / "dos", {f"{i}.md": f"otro {i}\n" for i in range(5)})
    parts = [local_part(one, ["md"]), local_part(two, ["md"])]
    train, _, info = prepare(multi_spec(parts, max_rows=4), "cpt")
    assert len(train) == 4 and info["rows_train"] == 4 and [p["rows"] for p in info["parts"]] == [5, 5]
    view = preview(multi_spec(parts), "cpt")
    assert view["rows"] == 10 and view["format"] == "text" and [p["rows"] for p in view["parts"]] == [5, 5]
    assert len(prepare(multi_spec(parts[:1], max_rows=3), "cpt")[0]) == 3  # una sola parte: como siempre


def test_warnings_are_logged_not_sent_in_the_data_event(tmp_path):
    (tmp_path / "t.csv").write_text("anchor,positive,negative\na,b,c\nd,e,f\n", encoding="utf-8")
    (tmp_path / "p.csv").write_text("anchor,positive\ng,h\n", encoding="utf-8")
    job = {"task": "embeddings", "model": {"id": str(tmp_path / "no-existe")},
           "data": multi_spec([local_part(tmp_path / "t.csv"), local_part(tmp_path / "p.csv")])}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    buffer = io.StringIO()
    with redirect_stdout(buffer):  # falla después de los datos (el modelo no existe): solo importan esos eventos
        cli.cmd_train(SimpleNamespace(job=str(tmp_path / "job.json"), events=None, out=str(tmp_path / "output"), no_stdout=False))
    events = [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]
    data = next(event for event in events if event["type"] == "data")
    assert "warnings" not in data and len(data["parts"]) == 2
    assert any(event["type"] == "log" and event.get("level") == "warn" and "negativo" in event["message"] for event in events)


def test_published_job_names_no_repository_host_branch_commit_or_path(tmp_path):
    from ket.export import public_job

    one, two = tmp_path / "main-abc1234", tmp_path / "dev-def5678"
    job = {"name": "t", "task": "cpt", "model": {"id": "x/y"}, "secrets": {"hf": "k"},
           "data": multi_spec([git_part(one, "acme/uno", "src/lib", ["py"]), git_part(two, "acme/dos")], eval=str(one / "e.txt"))}
    published = public_job(job)
    assert published["data"]["parts"] == [{"source": "git", "train": "lib", "extensions": ["py"]},
                                          {"source": "git", "train": "repositorio", "extensions": []}]
    text = json.dumps(published)
    for secret in ("github.com", "acme", "main", "abc1234", "def5678", str(tmp_path).replace("\\", "\\\\"), "secrets", "dev-"):
        assert secret not in text, secret
    assert "repo" not in published["data"] and published["data"]["train"] == "lib"
    local = {"data": {"source": "local", "train": str(one / "datos.jsonl"), "parts": [local_part(one / "a.jsonl")]}}
    assert public_job(local)["data"]["parts"] == [{"source": "local", "train": "a.jsonl", "extensions": []}]


def test_ui_style_explicit_format_keeps_optional_columns_of_later_parts(tmp_path):
    from ket.data import prepare

    # alpaca: la segunda parte trae ``input`` aunque la primera no
    (tmp_path / "al1.csv").write_text("instruction,output\ndi,hola\n", encoding="utf-8")
    (tmp_path / "al2.csv").write_text("instruction,input,output\ntraduce,hola,hello\n", encoding="utf-8")
    spec = multi_spec([local_part(tmp_path / "al1.csv"), local_part(tmp_path / "al2.csv")],
                      format="alpaca", columns={"instruction": "instruction", "output": "output"})
    train, _, _ = prepare(spec, "sft")
    assert train[1]["messages"][0]["content"] == "traduce\n\nhola"
    # prompt/completion con ``system`` en la segunda
    (tmp_path / "pc1.csv").write_text("prompt,completion\nuno,dos\n", encoding="utf-8")
    (tmp_path / "pc2.csv").write_text("prompt,completion,system\ntres,cuatro,sé breve\n", encoding="utf-8")
    spec = multi_spec([local_part(tmp_path / "pc1.csv"), local_part(tmp_path / "pc2.csv")],
                      format="prompt_completion", columns={"prompt": "prompt", "completion": "completion"})
    train, _, _ = prepare(spec, "sft")
    assert train[1]["messages"][0] == {"role": "system", "content": "sé breve"} and len(train[0]["messages"]) == 2
    # OCR: la segunda carpeta trae ``task``
    one = ocr_folder(tmp_path / "uno", 2)
    two = ocr_folder(tmp_path / "dos", 2)
    for path in two.glob("*.gt.txt"):
        path.unlink()
    write_jsonl(two / "metadata.jsonl", [{"file_name": f"linea-{i:02d}.png", "text": f"L{i}", "task": "table"} for i in range(2)])
    spec = multi_spec([local_part(one), local_part(two)], format="image_text", columns={"image": "image", "text": "text"})
    train, _, _ = prepare(spec, "ocr")
    assert [row["task"] for row in train] == [None, None, "table", "table"]


def test_ui_style_explicit_format_refuses_or_warns_for_different_parts(tmp_path):
    from ket.data import prepare

    write_jsonl(tmp_path / "a.jsonl", [{"anchor": "a", "positive": "b"}])
    write_jsonl(tmp_path / "b.jsonl", [{"anchor": "c", "positive": "d", "score": 0.9}])
    write_jsonl(tmp_path / "c.jsonl", [{"anchor": "e", "positive": "f", "negative": "g"}])
    pairs = {"format": "pairs", "columns": {"anchor": "anchor", "positive": "positive"}}
    with pytest.raises(ValueError) as error:
        prepare(multi_spec([local_part(tmp_path / "a.jsonl"), local_part(tmp_path / "b.jsonl")], **pairs), "embeddings")
    assert "a.jsonl" in str(error.value) and "b.jsonl" in str(error.value)
    train, _, info = prepare(multi_spec([local_part(tmp_path / "a.jsonl"), local_part(tmp_path / "c.jsonl")], **pairs), "embeddings")
    assert train.column_names == ["anchor", "positive"] and len(train) == 2 and len(info["warnings"]) == 1


def test_format_chosen_by_hand_without_columns_falls_back_to_detection(tmp_path):
    from ket.data import prepare

    chat = write_jsonl(tmp_path / "chat.jsonl", [{"messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "ey"}]}])
    (tmp_path / "qa.csv").write_text("prompt,completion\nuno,dos\n", encoding="utf-8")
    spec = multi_spec([local_part(chat), local_part(tmp_path / "qa.csv")], format="messages", columns={})
    train, _, info = prepare(spec, "sft")
    assert len(train) == 2 and info["parts"][1]["format"] == "prompt_completion"


def test_sft_parts_with_extra_turn_keys_and_scored_parts_with_mixed_numbers_combine(tmp_path):
    from ket.data import prepare

    (tmp_path / "qa.csv").write_text("prompt,completion\nuno,dos\ntres,cuatro\n", encoding="utf-8")
    weighted = write_jsonl(tmp_path / "w.jsonl", [{"messages": [{"role": "user", "content": "a", "weight": 0},
                                                                {"role": "assistant", "content": "b", "weight": 1}]}] * 2
                           + [{"messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d", "weight": 1}]}])
    for order in ([tmp_path / "qa.csv", weighted], [weighted, tmp_path / "qa.csv"]):
        train, _, _ = prepare(multi_spec([local_part(p) for p in order]), "sft")
        assert len(train) == 5 and all(set(turn) == {"role", "content"} for row in train for turn in row["messages"])
    (tmp_path / "s1.csv").write_text("sentence1,sentence2,score\na,b,1\nc,d,0\n", encoding="utf-8")
    (tmp_path / "s2.csv").write_text("sentence1,sentence2,score\ne,f,0.7\ng,h,0.2\ni,j,0.5\n", encoding="utf-8")
    (tmp_path / "r1.csv").write_text("query,passage,label\na,b,1\nc,d,0\n", encoding="utf-8")
    (tmp_path / "r2.csv").write_text("query,passage,label\ne,f,0.7\ng,h,0.2\ni,j,0.5\n", encoding="utf-8")
    for task, column, names in (("embeddings", "score", ("s1.csv", "s2.csv")), ("reranker", "label", ("r1.csv", "r2.csv"))):
        for order in (names, names[::-1]):
            train, _, _ = prepare(multi_spec([local_part(tmp_path / n) for n in order]), task)
            assert len(train) == 5 and train.features[column].dtype == "float64"


# ---------------------------------------------------------------------------------------------- Hub, ficheros y repositorios juntos


def fake_hub(monkeypatch, sets: dict) -> list:
    """``datasets.load_dataset`` sin red para los conjuntos «del Hub» de ``sets`` (los ficheros locales, como siempre)."""

    import datasets

    real = datasets.load_dataset
    calls = []

    def load(path, name=None, *args, split=None, **kwargs):
        if path in ("json", "csv", "parquet", "text"):
            return real(path, name, *args, split=split, **kwargs)
        calls.append((path, name, split))
        return sets[path]

    monkeypatch.setattr(datasets, "load_dataset", load)
    return calls


def hub_part(name: str, config: str = "", split: str = "train", max_rows: int | None = None) -> dict:
    return {"source": "hub", "train": name, "config": config, "split": split, "extensions": [], "repo": None, "max_rows": max_rows}


def test_hub_datasets_files_and_repositories_in_one_training(tmp_path, monkeypatch):
    import datasets

    from ket.data import data_parts, prepare, preview

    chats = datasets.Dataset.from_dict({"messages": [[{"role": "user", "content": f"p{i}"}, {"role": "assistant", "content": f"r{i}"}]
                                                     for i in range(5)]})
    calls = fake_hub(monkeypatch, {"org/charlas": chats})
    (tmp_path / "qa.csv").write_text("prompt,completion\nuno,dos\ntres,cuatro\n", encoding="utf-8")
    spec = {"source": "hub", "train": "org/charlas", "config": "es", "split": "train",
            "parts": [hub_part("org/charlas", "es", max_rows=3), {**local_part(tmp_path / "qa.csv"), "source": "local"}]}
    parts = data_parts(spec)
    assert [(p["source"], p["max_rows"]) for p in parts] == [("hub", 3), ("local", None)]
    train, _, info = prepare(spec, "sft")
    assert len(train) == 3 + 2 and calls[-1] == ("org/charlas", "es", "train")  # la parte del Hub, con su tope
    assert [p["name"] for p in info["parts"]] == ["org/charlas · es", "qa.csv"] and info["format"] == "messages"
    assert preview(spec, "sft")["rows"] == 3 + 2
    # el tope de una parte no recorta las demás; el de ``data`` es para el total
    assert len(prepare({**spec, "max_rows": 4}, "sft")[0]) == 4
    # una sola parte del Hub en la lista: como un conjunto del Hub de siempre (otra partición)
    one = {"source": "hub", "train": "org/charlas", "parts": [hub_part("org/charlas", split="validation")]}
    assert len(prepare(one, "sft")[0]) == 5 and calls[-1] == ("org/charlas", None, "validation")
    # un repositorio de código con conversaciones del Hub: no se pueden juntar, y se dice cuáles
    code = repo_folder(tmp_path / "codigo", {"a.md": "# doc\n"})
    with pytest.raises(ValueError, match="org/charlas"):
        prepare({"source": "git", "train": str(code), "parts": [git_part(code, "acme/codigo", extensions=["md"]), hub_part("org/charlas")]}, "sft")


def test_hub_labels_by_name_and_hub_images_with_image_files(tmp_path, monkeypatch):
    import datasets
    from PIL import Image

    from ket.data import prepare

    reviews = datasets.Dataset.from_dict({"text": ["bien", "mal"], "label": [1, 0]},
                                         features=datasets.Features({"text": datasets.Value("string"),
                                                                     "label": datasets.ClassLabel(names=["neg", "pos"])}))
    page = Image.new("RGB", (24, 12), "white")
    scans = datasets.Dataset.from_dict({"image": [page, page], "text": ["uno", "dos"]},
                                       features=datasets.Features({"image": datasets.Image(), "text": datasets.Value("string")}))
    fake_hub(monkeypatch, {"org/opiniones": reviews, "org/escaneos": scans})
    (tmp_path / "mias.csv").write_text("text,label\nregular,neg\n", encoding="utf-8")
    train, _, _ = prepare({"source": "hub", "train": "org/opiniones", "parts": [hub_part("org/opiniones"), local_part(tmp_path / "mias.csv")]},
                          "classification")
    assert [row["label"] for row in train] == ["pos", "neg", "neg"]  # por su nombre, como en el fichero propio
    folder = ocr_folder(tmp_path / "lineas", 2)
    for order in ([hub_part("org/escaneos"), local_part(folder)], [local_part(folder), hub_part("org/escaneos")]):
        train, _, info = prepare({"source": order[0].get("source", "local"), "train": order[0]["train"], "parts": order}, "ocr")
        assert len(train) == 4 and isinstance(train.features["image"], datasets.Image)
        assert all(isinstance(row["image"], Image.Image) for row in train)  # las rutas también se abren como imágenes
    # lo que hay en las imágenes de una parte (el ejemplo de fórmulas) vale solo para ella; las demás siguen el ajuste
    formulas = {**hub_part("org/escaneos"), "ocr_task": "formula"}
    train, _, _ = prepare({"source": "hub", "train": "org/escaneos", "parts": [formulas, local_part(folder)]}, "ocr")
    assert train["task"] == ["formula", "formula", None, None]
    train, _, _ = prepare({"source": "hub", "train": "org/escaneos", "parts": [formulas]}, "ocr")
    assert train["task"] == ["formula", "formula"]


def class_label_set(texts, labels, names=("neg", "pos")):
    import datasets

    return datasets.Dataset.from_dict({"text": texts, "label": labels},
                                      features=datasets.Features({"text": datasets.Value("string"),
                                                                  "label": datasets.ClassLabel(names=list(names))}))


def test_classification_labels_agree_between_train_and_eval(tmp_path):
    from ket.data import prepare

    class_label_set(["a", "b", "c", "d"], [0, 1, 0, 1]).to_parquet(str(tmp_path / "train.parquet"))
    (tmp_path / "eval.csv").write_text("text,label\nx,0\ny,1\n", encoding="utf-8")
    train, evaluation, _ = prepare({"source": "local", "train": str(tmp_path / "train.parquet"), "eval": str(tmp_path / "eval.csv")},
                                   "classification")
    assert {str(v) for v in evaluation["label"]} <= {str(v) for v in train["label"]} and len(evaluation) == 2
    # al revés: entrenamiento con ClassLabel y evaluación con nombres → todo por nombre
    (tmp_path / "eval2.csv").write_text("text,label\nx,neg\ny,pos\n", encoding="utf-8")
    train, evaluation, _ = prepare({"source": "local", "train": str(tmp_path / "train.parquet"), "eval": str(tmp_path / "eval2.csv")},
                                   "classification")
    assert set(train["label"]) == {"neg", "pos"} and set(evaluation["label"]) == {"neg", "pos"}


def test_hub_class_label_with_numeric_local_labels(tmp_path, monkeypatch):
    import datasets

    from ket.data import prepare

    fake_hub(monkeypatch, {"org/op": class_label_set(["bien", "mal"], [1, 0])})
    (tmp_path / "n.csv").write_text("text,label\nregular,0\nmuy,1\n", encoding="utf-8")
    train, _, _ = prepare({"source": "hub", "train": "org/op", "parts": [hub_part("org/op"), local_part(tmp_path / "n.csv")]},
                          "classification")
    assert len({str(v) for v in train["label"]}) == 2
    # etiquetas enteras sin nombres en el Hub y nombres en un fichero: se avisa
    plain = datasets.Dataset.from_dict({"text": ["a", "b"], "label": [0, 1]})
    fake_hub(monkeypatch, {"org/num": plain})
    (tmp_path / "t.csv").write_text("text,label\nregular,neg\n", encoding="utf-8")
    _, _, info = prepare({"source": "hub", "train": "org/num", "parts": [hub_part("org/num"), local_part(tmp_path / "t.csv")]},
                         "classification")
    assert any("etiquetas" in w for w in info["warnings"])


def test_class_labels_with_different_names_never_merge_by_number(tmp_path, monkeypatch):
    from ket.data import prepare

    sets = {"org/a": class_label_set(["x1", "x2"], [0, 1]), "org/b": class_label_set(["y1", "y2"], [0, 1], ("pos", "neg")),
            "org/tres": class_label_set(["t1", "t2", "t3"], [0, 1, 2], ("negative", "neutral", "positive")),
            "org/dos": class_label_set(["d1", "d2"], [0, 1], ("negative", "positive"))}
    fake_hub(monkeypatch, sets)
    for first, second, expected in (("org/a", "org/b", ["neg", "pos", "pos", "neg"]),
                                    ("org/dos", "org/tres", ["negative", "positive", "negative", "neutral", "positive"]),
                                    ("org/tres", "org/dos", ["negative", "neutral", "positive", "negative", "positive"])):
        train, _, _ = prepare({"source": "hub", "train": first, "parts": [hub_part(first), hub_part(second)]}, "classification")
        assert [str(v) for v in train["label"]] == expected


def test_class_label_in_other_column_and_numeric_text_labels(tmp_path, monkeypatch):
    import datasets

    from ket.data import prepare

    # la columna no se llama ``label``: los nombres también casan con los de otra parte
    sets = {"org/cat": datasets.Dataset.from_dict({"text": ["a", "b"], "category": [1, 0]}, features=datasets.Features(
        {"text": datasets.Value("string"), "category": datasets.ClassLabel(names=["neg", "pos"])}))}
    fake_hub(monkeypatch, sets)
    (tmp_path / "c.csv").write_text("text,category\nregular,neg\n", encoding="utf-8")
    part = {**hub_part("org/cat")}
    train, _, info = prepare({"source": "hub", "train": "org/cat", "parts": [part, local_part(tmp_path / "c.csv")]}, "classification")
    assert [row["label"] for row in train] == ["pos", "neg", "neg"] and not info.get("warnings")
    # un ClassLabel con una parte de números en texto: se casa por número, no se crean cuatro clases
    class_label_set(["a", "b"], [0, 1]).to_parquet(str(tmp_path / "p.parquet"))
    (tmp_path / "n.jsonl").write_text('{"text": "c", "label": "0"}\n{"text": "d", "label": "1"}\n', encoding="utf-8")
    spec = {"source": "local", "train": str(tmp_path / "p.parquet"), "eval": str(tmp_path / "n.jsonl")}
    train, evaluation, _ = prepare(spec, "classification")
    assert set(train["label"]) == {"0", "1"} == set(evaluation["label"])
    train, _, _ = prepare({"source": "local", "train": str(tmp_path / "p.parquet"),
                           "parts": [local_part(tmp_path / "p.parquet"), local_part(tmp_path / "n.jsonl")]}, "classification")
    assert set(train["label"]) == {"0", "1"}


def test_class_label_and_integers_keep_names_in_any_order(tmp_path, monkeypatch):
    from ket.data import prepare

    fake_hub(monkeypatch, {"org/op": class_label_set(["bien", "mal"], [1, 0])})
    (tmp_path / "n.csv").write_text("text,label\nregular,0\n", encoding="utf-8")
    (tmp_path / "e.csv").write_text("text,label\nx,pos\n", encoding="utf-8")
    train, evaluation, _ = prepare({"source": "local", "train": str(tmp_path / "n.csv"), "eval": str(tmp_path / "e.csv"),
                                    "parts": [local_part(tmp_path / "n.csv"), hub_part("org/op")]}, "classification")
    assert set(train["label"]) == {"neg", "pos"} and set(evaluation["label"]) == {"pos"}


def test_ocr_task_class_label_becomes_names():
    import datasets

    from ket.data import ocr_columns

    ds = datasets.Dataset.from_dict({"image": ["a.png", "b.png"], "text": ["x", "y"], "kind": [1, 0]},
                                    features=datasets.Features({"image": datasets.Value("string"), "text": datasets.Value("string"),
                                                                "kind": datasets.ClassLabel(names=["text", "formula"])}))
    out = ocr_columns(ds, {"image": "image", "text": "text", "task": "kind"})
    assert out["task"] == ["formula", "text"]


def test_published_job_keeps_hub_names_and_hides_local_and_repository_ones(tmp_path):
    from ket.export import model_card, public_job

    repo = tmp_path / "main-abc1234"
    data = {"source": "hub", "train": "org/charlas", "config": "es", "split": "train", "eval": "org/charlas",
            "parts": [hub_part("org/charlas", "es", max_rows=500), git_part(repo, "acme/privado", "datos/a.jsonl"),
                      local_part(tmp_path / "secreto" / "b.jsonl")]}
    job = {"name": "t", "task": "sft", "model": {"id": "x/y"}, "data": data}
    published = public_job(job)
    assert published["data"]["parts"] == [
        {"source": "hub", "train": "org/charlas", "config": "es", "split": "train", "max_rows": 500},
        {"source": "git", "train": "a.jsonl", "extensions": []},
        {"source": "local", "train": "b.jsonl", "extensions": []}]
    text = json.dumps(published)
    for secret in ("acme", "privado", "abc1234", "secreto", str(tmp_path).replace("\\", "\\\\")):
        assert secret not in text, secret
    assert "| Datos | org/charlas, datos propios |" in model_card(job, {}, "adapter")
    assert "| Datos | datos propios |" in model_card({**job, "data": {"source": "local", "train": "x.jsonl"}}, {}, "adapter")
