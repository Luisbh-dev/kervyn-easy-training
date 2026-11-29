"""Modelos de lenguaje (causales): ajuste con conversaciones o instrucciones (``sft``) y preentrenamiento continuo con
texto (``cpt``), con LoRA, QLoRA (4 bits, solo GPU NVIDIA) o entrenamiento completo.

En ``sft`` la pérdida cuenta, por defecto, solo las respuestas del asistente: cada turno del asistente se localiza en
el texto que da la plantilla de chat del modelo y se enmascara lo demás. Si el modelo no trae plantilla, se usa ChatML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (count_parameters, dtype_kwargs, events_callback, extra_callbacks, pick_device_dtype, total_steps,
                     training_arguments)
from .events import Events

CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
          "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def load_tokenizer(model_id: str, model_cfg: dict[str, Any], need_template: bool):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_cfg.get("revision"),
                                              trust_remote_code=bool(model_cfg.get("trust_remote_code")))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if need_template and not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = CHATML
    return tokenizer


def assistant_spans(messages: list[dict[str, str]], tokenizer, text: str) -> list[tuple[int, int]] | None:
    """Tramos de ``text`` (en caracteres) que son respuestas del asistente, o ``None`` si la plantilla no deja
    localizarlos (porque reescribe los turnos anteriores, por ejemplo)."""

    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=True) if index else ""
        upto = tokenizer.apply_chat_template(messages[:index + 1], tokenize=False)
        if not text.startswith(before) or not text.startswith(upto) or len(upto) <= len(before):
            return None
        spans.append((len(before), len(upto)))
    return spans


def encode_chat(messages, tokenizer, max_length: int, assistant_only: bool) -> dict[str, list[int]]:
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length, return_offsets_mapping=True)
    ids = enc["input_ids"]
    spans = assistant_spans(messages, tokenizer, text) if assistant_only else None
    if spans is None:
        labels = list(ids)
    else:
        labels = [token if any(start <= begin < end for start, end in spans) else -100
                  for token, (begin, _) in zip(ids, enc["offset_mapping"])]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, "masked": spans is not None}


def tokenize(train, evaluation, tokenizer, task: str, cfg: dict[str, Any], events: Events):
    max_length = int(cfg.get("max_length", 2048))
    if task == "cpt" or "messages" not in train.column_names:  # texto suelto: modelo de lenguaje sobre bloques
        eos = tokenizer.eos_token_id

        def chunk(batch):
            ids = []
            for text in batch["text"]:
                ids += tokenizer(text, add_special_tokens=False)["input_ids"] + ([eos] if eos is not None else [])
            blocks = [ids[i:i + max_length] for i in range(0, max(1, len(ids) - max_length // 8), max_length)]
            return {"input_ids": blocks, "attention_mask": [[1] * len(b) for b in blocks], "labels": [list(b) for b in blocks]}

        train = train.map(chunk, batched=True, remove_columns=train.column_names)
        evaluation = evaluation.map(chunk, batched=True, remove_columns=evaluation.column_names) if evaluation is not None else None
        return train, evaluation, {"blocks": len(train), "max_length": max_length}

    assistant_only = bool(cfg.get("assistant_only_loss", True))
    train = train.map(lambda row: encode_chat(row["messages"], tokenizer, max_length, assistant_only), remove_columns=train.column_names)
    if evaluation is not None:
        evaluation = evaluation.map(lambda row: encode_chat(row["messages"], tokenizer, max_length, assistant_only),
                                    remove_columns=evaluation.column_names)
    lengths = sorted(len(ids) for ids in train["input_ids"])
    masked = sum(train["masked"])
    if assistant_only and masked < len(train):
        events.log(f"En {len(train) - masked} de {len(train)} conversaciones la plantilla no deja separar las respuestas: "
                   "ahí se entrena con todo el texto.", "warn")
    train = train.filter(lambda row: any(label != -100 for label in row["labels"]))
    stats = {"tokens_mean": round(sum(lengths) / max(1, len(lengths)), 1), "tokens_p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
             "truncated": sum(length >= max_length for length in lengths), "max_length": max_length}
    return train.remove_columns(["masked"]), (evaluation.remove_columns(["masked"]) if evaluation is not None else None), stats


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch

        longest = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            gap = longest - len(f["input_ids"])
            batch["input_ids"].append(list(f["input_ids"]) + [self.pad_id] * gap)
            batch["attention_mask"].append(list(f["attention_mask"]) + [0] * gap)
            batch["labels"].append(list(f["labels"]) + [-100] * gap)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def attention_implementation(choice: str | None, device: str, events: Events | None = None) -> str | None:
    """La atención pedida (``auto`` = la que elija transformers). FlashAttention 2 sin su biblioteca o sin GPU NVIDIA
    pasa a ``sdpa`` con un aviso."""

    choice = choice or "auto"
    if choice == "auto":
        return None
    if choice == "flash_attention_2":
        import importlib.util

        if device != "cuda" or importlib.util.find_spec("flash_attn") is None:
            if events:
                events.log("FlashAttention 2 necesita la biblioteca flash-attn y una GPU NVIDIA: se usa sdpa.", "warn")
            return "sdpa"
    return choice


def split_names(value: Any) -> list[str] | None:
    """``"q_proj, v_proj"`` → ``["q_proj", "v_proj"]`` (también acepta una lista); vacío → ``None``."""

    if value is None:
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    names = [str(item).strip() for item in items if str(item).strip()]
    return names or None


def load_model(model_id: str, model_cfg: dict[str, Any], method: str, precision: str, lora: dict[str, Any] | None = None,
               attention: str | None = "auto", events: Events | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    lora = lora or {}
    device, dtype, name = pick_device_dtype(precision)
    kwargs: dict[str, Any] = {"revision": model_cfg.get("revision"), "trust_remote_code": bool(model_cfg.get("trust_remote_code")),
                              **dtype_kwargs(dtype)}
    attn = attention_implementation(attention, device, events)
    if attn:
        kwargs["attn_implementation"] = attn
    if method == "qlora":
        if device != "cuda":
            raise RuntimeError("QLoRA (bitsandbytes, 4 bits) necesita una GPU NVIDIA")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=str(lora.get("quant_type") or "nf4"),
            bnb_4bit_use_double_quant=bool(lora.get("double_quant", True)),
            bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.float16)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if method != "qlora":
        model.to(device)
    return model, device, name


def lora_config(lora: dict[str, Any]):
    """``LoraConfig`` del borrador: rango, alfa, dropout, capas (``all-linear`` o una lista separada por comas),
    rsLoRA, DoRA y capas que se entrenan enteras (``modules_to_save``)."""

    from peft import LoraConfig

    targets = lora.get("target_modules") or "all-linear"
    if targets in ("auto", "all-linear"):
        targets = "all-linear"
    else:
        targets = split_names(targets) or "all-linear"
    return LoraConfig(r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)), lora_dropout=float(lora.get("dropout", 0.05)),
                      bias=str(lora.get("bias") or "none"), task_type="CAUSAL_LM", target_modules=targets,
                      use_rslora=bool(lora.get("rslora")), use_dora=bool(lora.get("dora")),
                      modules_to_save=split_names(lora.get("modules_to_save")))


def train(job: dict[str, Any], train_ds, eval_ds, out: Path, events: Events) -> dict[str, Any]:
    from transformers import Trainer, TrainingArguments

    task = job["task"]
    cfg = dict(job.get("train") or {})
    model_cfg = dict(job.get("model") or {})
    model_id = model_cfg["id"]
    method = job.get("method", "lora")
    events.stage("loading_model", model_id)
    tokenizer = load_tokenizer(model_id, model_cfg, need_template=task == "sft")
    train_ds, eval_ds, stats = tokenize(train_ds, eval_ds, tokenizer, task, cfg, events)
    events.emit("data", rows_train=len(train_ds), rows_eval=len(eval_ds) if eval_ds is not None else 0, **stats)
    lora = dict(job.get("lora") or {})
    model, device, precision = load_model(model_id, model_cfg, method, cfg.get("precision", "auto"), lora, cfg.get("attention"), events)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if method in ("lora", "qlora"):
        from peft import get_peft_model, prepare_model_for_kbit_training

        if method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)))
        elif cfg.get("gradient_checkpointing"):
            model.enable_input_require_grads()
        model = get_peft_model(model, lora_config(lora))
    total, trainable = count_parameters(model)
    events.emit("model", params=total, trainable_params=trainable, device=device, precision=precision, method=method)
    steps = total_steps(len(train_ds), cfg)
    has_eval = eval_ds is not None
    args = training_arguments(TrainingArguments, out, cfg, steps, precision, has_eval, events=events, neftune=task == "sft",
                              default_optim="paged_adamw_8bit" if method == "qlora" else "adamw_torch")
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=PadCollator(tokenizer.pad_token_id),
                      callbacks=[events_callback(events, out, steps, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1))),
                                 *extra_callbacks(cfg, has_eval)])
    result = trainer.train(resume_from_checkpoint=job.get("resume_from") or None)
    events.stage("saving")
    target = out / ("adapter" if method in ("lora", "qlora") else "model")
    trainer.model.save_pretrained(str(target), safe_serialization=True)
    tokenizer.save_pretrained(str(target))
    summary = {"final_loss": round(float(result.training_loss), 5), "train_runtime_s": round(float(result.metrics.get("train_runtime", 0)), 1),
               "steps": int(result.global_step), "kind": "adapter" if method in ("lora", "qlora") else "model", "path": str(target)}
    if eval_ds is not None:
        metrics = trainer.evaluate()
        summary["eval_loss"] = round(float(metrics.get("eval_loss", 0.0)), 5)
    del trainer, model
    return summary


def merge(base_id: str, adapter: Path, target: Path, model_cfg: dict[str, Any] | None = None, events: Events | None = None) -> Path:
    """Une el adaptador LoRA con el modelo base y guarda un modelo completo (safetensors)."""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = model_cfg or {}
    if events:
        events.stage("merging", str(target))
    device, dtype, _ = pick_device_dtype("auto")
    base = AutoModelForCausalLM.from_pretrained(base_id, revision=model_cfg.get("revision"), trust_remote_code=bool(model_cfg.get("trust_remote_code")),
                                                **dtype_kwargs(dtype if dtype != torch.float32 else torch.float16 if device == "cuda" else torch.float32))
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(target), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(target))
    return target


def generate(model_id: str, prompt: str, adapter: str | None = None, max_new_tokens: int = 256, temperature: float = 0.7,
             model_cfg: dict[str, Any] | None = None) -> str:
    """Una respuesta del modelo (con el adaptador, si se da) a un mensaje de usuario: para comparar antes y después."""

    import torch
    from transformers import AutoModelForCausalLM

    model_cfg = model_cfg or {}
    tokenizer = load_tokenizer(adapter or model_id, model_cfg, need_template=True)
    device, dtype, _ = pick_device_dtype("auto")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=model_cfg.get("revision"), trust_remote_code=bool(model_cfg.get("trust_remote_code")),
                                                 **dtype_kwargs(dtype)).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
