"""Piezas comunes: dispositivo y precisión, plan de pasos, el puente entre el ``Trainer`` y los eventos, y la parada a
petición (un fichero ``STOP`` en la carpeta de salida: el entrenamiento guarda y termina en el siguiente paso)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from .events import Events


def device_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "devices": [],
                            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda or torch.version.hip
        info["rocm"] = bool(torch.version.hip)
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["devices"].append({"index": index, "name": props.name, "memory_gb": round(props.total_memory / 2**30, 1),
                                    "capability": f"{props.major}.{props.minor}"})
        info["bf16"] = torch.cuda.is_bf16_supported()
    return info


def pick_device_dtype(precision: str = "auto"):
    """``(dispositivo, dtype, nombre)``: bf16 en GPU que lo soporta, fp16 en las demás GPU NVIDIA, fp32 en CPU y en
    Apple (MPS entrena más estable en fp32)."""

    import torch

    if torch.cuda.is_available():
        if precision in ("auto", "bf16") and torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16, "bf16"
        if precision == "fp32":
            return "cuda", torch.float32, "fp32"
        return "cuda", torch.float16, "fp16"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32, "fp32"
    return "cpu", torch.float32, "fp32"


def dtype_kwargs(dtype) -> dict[str, Any]:
    """``from_pretrained`` cambió ``torch_dtype`` por ``dtype`` (transformers 4.56)."""

    import transformers
    from packaging.version import Version

    return {"dtype": dtype} if Version(transformers.__version__.split("+")[0]) >= Version("4.56") else {"torch_dtype": dtype}


def total_steps(rows: int, cfg: dict[str, Any]) -> int:
    per_step = max(1, int(cfg.get("batch_size", 1)) * int(cfg.get("grad_accum", 1)))
    steps = math.ceil(rows / per_step) * max(1, int(math.ceil(float(cfg.get("epochs", 1)))))
    if int(cfg.get("max_steps", -1) or -1) > 0:
        steps = min(steps, int(cfg["max_steps"]))
    return max(1, steps)


def training_arguments(cls, out: Path, cfg: dict[str, Any], steps: int, precision: str, has_eval: bool, **extra):
    """``TrainingArguments`` (o la subclase ``cls``) con los nombres que valen en las versiones actuales: el
    calentamiento en pasos (``warmup_ratio`` está en retirada) y ``eval_strategy``."""

    import inspect

    eval_steps = int(cfg.get("eval_steps") or max(10, steps // 10))
    save_steps = int(cfg.get("save_steps") or max(50, steps // 5))
    kwargs: dict[str, Any] = dict(
        output_dir=str(out / "checkpoints"), num_train_epochs=float(cfg.get("epochs", 1)),
        max_steps=int(cfg.get("max_steps", -1) or -1), per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        per_device_eval_batch_size=int(cfg.get("batch_size", 1)), gradient_accumulation_steps=int(cfg.get("grad_accum", 1)),
        learning_rate=float(cfg.get("lr", 2e-4)), lr_scheduler_type=cfg.get("scheduler", "cosine"),
        warmup_steps=int(round(steps * float(cfg.get("warmup_ratio", 0.03)))), weight_decay=float(cfg.get("weight_decay", 0.0)),
        logging_steps=int(cfg.get("logging_steps", 5)), save_strategy="steps", save_steps=save_steps, save_total_limit=2,
        bf16=precision == "bf16", fp16=precision == "fp16", seed=int(cfg.get("seed", 42)), report_to=[],
        dataloader_num_workers=0, remove_unused_columns=False, disable_tqdm=True, max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
    )
    names = inspect.signature(cls.__init__).parameters
    # transformers 5 llama «activation_checkpointing» a lo que antes era «gradient_checkpointing»
    checkpointing = "activation_checkpointing" if "activation_checkpointing" in names else "gradient_checkpointing"
    kwargs[checkpointing] = bool(cfg.get("gradient_checkpointing", False))
    if kwargs[checkpointing] and f"{checkpointing}_kwargs" in names:
        kwargs[f"{checkpointing}_kwargs"] = {"use_reentrant": False}
    strategy = "eval_strategy" if "eval_strategy" in names else "evaluation_strategy"
    kwargs[strategy] = "steps" if has_eval else "no"
    if has_eval:
        kwargs["eval_steps"] = eval_steps
    kwargs.update(extra)
    return cls(**{key: value for key, value in kwargs.items() if key in names or key in extra})


def events_callback(events: Events, out: Path, total: int, examples_per_step: int):
    """``TrainerCallback`` que traduce el registro del entrenamiento a eventos ``progress``/``eval``/``checkpoint`` y
    atiende la parada a petición."""

    from transformers import TrainerCallback

    class EventsCallback(TrainerCallback):
        def __init__(self):
            self.started = time.time()
            self.last = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.time()
            events.stage("training", f"{state.max_steps or total} pasos")

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = dict(logs or {})
            step = state.global_step
            steps = state.max_steps or total
            elapsed = time.time() - self.started
            rate = step / elapsed if elapsed > 0 and step else 0.0
            payload: dict[str, Any] = {"step": step, "total_steps": steps, "epoch": round(float(logs.get("epoch", state.epoch or 0)), 3),
                                       "elapsed_s": round(elapsed, 1), "eta_s": round((steps - step) / rate, 1) if rate else None,
                                       "samples_per_s": round(rate * examples_per_step, 2) if rate else None}
            memory = gpu_memory_gb()
            if memory is not None:
                payload["gpu_mem_gb"] = memory
            if "eval_loss" in logs:
                events.emit("eval", step=step, eval_loss=round(float(logs["eval_loss"]), 5),
                            **{k: round(float(v), 5) for k, v in logs.items() if k.startswith("eval_") and isinstance(v, (int, float)) and k != "eval_loss"})
                return
            for key, name in (("loss", "loss"), ("learning_rate", "lr"), ("grad_norm", "grad_norm")):
                if key in logs and logs[key] is not None:
                    payload[name] = float(logs[key])
            if "loss" in payload or "lr" in payload:
                events.emit("progress", **payload)

        def on_save(self, args, state, control, **kwargs):
            events.emit("checkpoint", step=state.global_step, path=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"))

        def on_step_end(self, args, state, control, **kwargs):
            if (out / "STOP").exists():
                events.log("Parada pedida: se guarda el modelo y se termina.", "warn")
                control.should_training_stop = True
                control.should_save = True
            return control

    return EventsCallback()


def gpu_memory_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:
        return None
    return None


def count_parameters(model) -> tuple[int, int]:
    total = trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        if hasattr(parameter, "ds_numel"):
            count = parameter.ds_numel
        if parameter.__class__.__name__ == "Params4bit":  # los pesos de 4 bits van empaquetados de dos en dos
            count *= 2
        total += count
        trainable += count if parameter.requires_grad else 0
    return total, trainable
