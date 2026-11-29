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
