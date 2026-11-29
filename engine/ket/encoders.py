"""Modelos que no generan texto: embeddings (sentence-transformers), rerankers (cross-encoder, una puntuación por par
consulta–pasaje) y clasificación de textos. Son modelos pequeños: se entrenan enteros."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (count_parameters, events_callback, extra_callbacks, pick_device_dtype, total_steps, training_arguments)
from .events import Events


def train_embeddings(job: dict[str, Any], train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    try:  # sentence-transformers 5 movió las pérdidas y los muestreadores
        from sentence_transformers.sentence_transformer import losses
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:
        from sentence_transformers import losses
        from sentence_transformers.training_args import BatchSamplers

    cfg = dict(job.get("train") or {})
    model_cfg = dict(job.get("model") or {})
    device, _, precision = pick_device_dtype(cfg.get("precision", "auto"))
    events.stage("loading_model", model_cfg["id"])
    model = SentenceTransformer(model_cfg["id"], revision=model_cfg.get("revision"), device=device,
                                trust_remote_code=bool(model_cfg.get("trust_remote_code")))
    if cfg.get("max_length"):
        model.max_seq_length = int(cfg["max_length"])
    scored = "score" in train_ds.column_names
    loss, name = embedding_loss(losses, model, cfg, scored)
    total, trainable = count_parameters(model)
    events.emit("model", params=total, trainable_params=trainable, device=device, precision=precision, method="full", loss=name)
    events.emit("data", rows_train=len(train_ds), rows_eval=len(eval_ds) if eval_ds is not None else 0)
    steps = total_steps(len(train_ds), cfg)
    extra: dict[str, Any] = {}
    if not scored:
        extra["batch_sampler"] = BatchSamplers.NO_DUPLICATES  # con negativos del propio lote, sin repetir textos
    has_eval = eval_ds is not None
    args = training_arguments(SentenceTransformerTrainingArguments, out, cfg, steps, precision, has_eval, events=events, grouping=False, **extra)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, loss=loss,
                                         callbacks=[events_callback(events, out, steps, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))),
                                                    *extra_callbacks(cfg, has_eval)])
    result = trainer.train(resume_from_checkpoint=job.get("resume_from") or None)
    events.stage("saving")
    target = out / "model"
    model.save_pretrained(str(target))
    return {"final_loss": round(float(result.training_loss), 5), "train_runtime_s": round(float(result.metrics.get("train_runtime", 0)), 1),
            "steps": int(result.global_step), "kind": "model", "path": str(target)}


#: Pérdidas de embeddings que se pueden elegir: las de pares sin puntuación (negativos del propio lote) y las de pares
#: con puntuación.
PAIR_LOSSES = ("mnrl", "cached_mnrl", "symmetric_mnrl")
SCORED_LOSSES = ("cosent", "angle")


def embedding_loss(losses, model, cfg: dict[str, Any], scored: bool):
    """La pérdida pedida (``auto``: MNRL con pares, CoSENT con puntuaciones), envuelta en Matryoshka si se dan
    dimensiones. Devuelve ``(pérdida, nombre)``."""

    choice = str(cfg.get("embed_loss") or "auto")
    if choice == "auto":
        choice = "cosent" if scored else "mnrl"
    if scored and choice in PAIR_LOSSES:
        raise ValueError(f"La pérdida «{choice}» usa pares sin puntuación; estos datos traen una puntuación por par: usa CoSENT o AnglE.")
    if not scored and choice in SCORED_LOSSES:
        raise ValueError(f"La pérdida «{choice}» necesita una puntuación por par; estos datos son pares sin puntuación: usa MNRL.")
    if choice == "mnrl":
        loss = losses.MultipleNegativesRankingLoss(model)
    elif choice == "cached_mnrl":
        loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=max(1, int(cfg.get("mini_batch_size") or 32)))
    elif choice == "symmetric_mnrl":
        loss = losses.MultipleNegativesSymmetricRankingLoss(model)
    elif choice == "cosent":
        loss = losses.CoSENTLoss(model)
    elif choice == "angle":
        loss = losses.AnglELoss(model)
    else:
        raise ValueError(f"Pérdida de embeddings desconocida: {choice}")
    name = type(loss).__name__
    # sentence-transformers 6 renombró get_sentence_embedding_dimension
    size = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dims = matryoshka_dims(cfg.get("matryoshka_dims"), size())
    if dims:
        loss = losses.MatryoshkaLoss(model, loss, matryoshka_dims=dims)
        name = f"Matryoshka({name}; {', '.join(map(str, dims))})"
    return loss, name


def matryoshka_dims(value: Any, full: int | None) -> list[int]:
    """``"768, 256, 64"`` → ``[768, 256, 64]``: de mayor a menor, sin pasar del tamaño del modelo y con el tamaño
    completo siempre incluido. Vacío → sin Matryoshka."""

    if not value:
        return []
    items = value if isinstance(value, list) else str(value).replace(";", ",").split(",")
    dims = {int(str(item).strip()) for item in items if str(item).strip().isdigit()}
    if full:
        dims = {dim for dim in dims if 0 < dim <= full} | {full}
    return sorted(dims, reverse=True) if len(dims) > 1 else []


def _sequence_model(model_cfg: dict[str, Any], num_labels: int, labels: list[str] | None = None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["id"], revision=model_cfg.get("revision"),
                                              trust_remote_code=bool(model_cfg.get("trust_remote_code")))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    kwargs: dict[str, Any] = {"num_labels": num_labels, "ignore_mismatched_sizes": True}
    if labels:
        kwargs["id2label"] = dict(enumerate(labels))
        kwargs["label2id"] = {label: index for index, label in enumerate(labels)}
    model = AutoModelForSequenceClassification.from_pretrained(model_cfg["id"], revision=model_cfg.get("revision"),
                                                               trust_remote_code=bool(model_cfg.get("trust_remote_code")), **kwargs)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def train_sequence(job: dict[str, Any], train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    """Reranker (una salida, pérdida BCE sobre la etiqueta 0–1) o clasificación (una salida por clase)."""

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    task = job["task"]
    cfg = dict(job.get("train") or {})
    model_cfg = dict(job.get("model") or {})
    device, _, precision = pick_device_dtype(cfg.get("precision", "auto"))
    max_length = int(cfg.get("max_length", 512))
    events.stage("loading_model", model_cfg["id"])
    labels = None
    if task == "classification":
        labels = sorted({str(value) for value in train_ds["label"]})
        index = {label: position for position, label in enumerate(labels)}
        train_ds = train_ds.map(lambda row: {"label": index[str(row["label"])]})
        if eval_ds is not None:
            eval_ds = eval_ds.filter(lambda row: str(row["label"]) in index).map(lambda row: {"label": index[str(row["label"])]})
    model, tokenizer = _sequence_model(model_cfg, 1 if task == "reranker" else len(labels), labels)
    model.to(device)

    def encode(batch):
        if task == "reranker":
            enc = tokenizer(batch["query"], batch["passage"], truncation=True, max_length=max_length)
        else:
            enc = tokenizer(batch["text"], truncation=True, max_length=max_length)
        enc["labels"] = batch["label"]
        return enc

    train_ds = train_ds.map(encode, batched=True, remove_columns=train_ds.column_names)
    if eval_ds is not None:
        eval_ds = eval_ds.map(encode, batched=True, remove_columns=eval_ds.column_names)
    total, trainable = count_parameters(model)
    events.emit("model", params=total, trainable_params=trainable, device=device, precision=precision, method="full")
    events.emit("data", rows_train=len(train_ds), rows_eval=len(eval_ds) if eval_ds is not None else 0, labels=labels)

    class PairTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if task != "reranker":
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            target = inputs.pop("labels").float()
            outputs = model(**inputs)
            loss = F.binary_cross_entropy_with_logits(outputs.logits.view(-1), target.view(-1))
            return (loss, outputs) if return_outputs else loss

    def metrics(prediction):
        logits, gold = prediction
        logits = logits[0] if isinstance(logits, tuple) else logits
        if task == "reranker":
            guess = (np.asarray(logits).reshape(-1) > 0).astype(np.float32)
            return {"accuracy": float((guess == (np.asarray(gold).reshape(-1) > 0.5)).mean())}
        return {"accuracy": float((np.asarray(logits).argmax(-1) == np.asarray(gold)).mean())}

    steps = total_steps(len(train_ds), cfg)
    has_eval = eval_ds is not None
    args = training_arguments(TrainingArguments, out, cfg, steps, precision, has_eval, events=events, smoothing=task == "classification")
    trainer = PairTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=DataCollatorWithPadding(tokenizer),
                          compute_metrics=metrics if has_eval else None,
                          callbacks=[events_callback(events, out, steps, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))),
                                     *extra_callbacks(cfg, has_eval)])
    result = trainer.train(resume_from_checkpoint=job.get("resume_from") or None)
    events.stage("saving")
    target = out / "model"
    trainer.model.save_pretrained(str(target), safe_serialization=True)
    tokenizer.save_pretrained(str(target))
    summary = {"final_loss": round(float(result.training_loss), 5), "train_runtime_s": round(float(result.metrics.get("train_runtime", 0)), 1),
               "steps": int(result.global_step), "kind": "model", "path": str(target)}
    if eval_ds is not None:
        final = trainer.evaluate()
        summary.update({key.removeprefix("eval_"): round(float(value), 5) for key, value in final.items()
                        if key in ("eval_loss", "eval_accuracy")})
    del torch
    return summary
