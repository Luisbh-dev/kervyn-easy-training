"""Órdenes del motor (``python -m ket <orden>``). Todas responden en JSON por la salida estándar.

- ``detect``: PyTorch, CUDA/ROCm/Apple y las GPU que ve.
- ``inspect --job job.json``: vista previa de los datos para la tarea (formato detectado, columnas, filas).
- ``train --job job.json [--events f] [--out dir]``: entrena; emite eventos línea a línea.
- ``merge --base id --adapter dir --out dir``: une un adaptador LoRA con su modelo base.
- ``generate --model id [--adapter dir] --prompt texto``: una respuesta, para comparar antes y después.
- ``ocr --model id [--adapter dir] --image fichero [--mode page|block]``: lo que lee un modelo de OCR en una imagen o
  un PDF, para comparar antes y después.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .events import Events


def _quiet() -> None:
    """Las bibliotecas escriben avisos y barras de progreso: a la salida de error, no a la de eventos."""

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    try:
        import datasets

        datasets.disable_progress_bars()
    except Exception:
        pass


def cmd_detect(_args) -> None:
    from .common import device_info

    print(json.dumps({"engine": __version__, "python": sys.version.split()[0], **device_info()}))


def cmd_inspect(args) -> None:
    from .data import preview

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    base = Path(args.job).resolve().parent
    print(json.dumps(preview(job["data"], job["task"], base, rows=args.rows), ensure_ascii=False, default=str))


def cmd_train(args) -> int:
    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(args.out).resolve() if args.out else job_path.parent / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    events = Events(args.events, stdout=not args.no_stdout)
    # Las bibliotecas imprimen cosas (métricas, avisos): mientras dura el trabajo, todo lo que no sea un evento va a la
    # salida de error, para que la de eventos lleve solo JSON.
    real_stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        _quiet()
        from .common import device_info
        from .data import prepare

        events.emit("start", engine=__version__, task=job["task"], model=job["model"]["id"], **{k: v for k, v in device_info().items()
                                                                                             if k in ("torch", "cuda", "devices", "mps")})
        events.stage("loading_data")
        seed = int((job.get("train") or {}).get("seed", 42))
        train_ds, eval_ds, info = prepare(job["data"], job["task"], job_path.parent, seed)
        for warning in info.pop("warnings", []):
            events.log(warning, "warn")
        events.emit("data", **info)
        if job["task"] in ("sft", "cpt"):
            from .causal import train

            summary = train(job, train_ds, eval_ds, out, events)
        elif job["task"] == "ocr":
            from .ocr import train as train_ocr

            summary = train_ocr(job, train_ds, eval_ds, out, events)
        elif job["task"] == "embeddings":
            from .encoders import train_embeddings

            summary = train_embeddings(job, train_ds, eval_ds, out, events)
        else:
            from .encoders import train_sequence

            summary = train_sequence(job, train_ds, eval_ds, out, events)
        output = job.get("output") or {}
        folder = Path(summary["path"])
        kind = summary["kind"]
        if kind == "adapter" and output.get("merge"):
            if job["task"] == "ocr":
                from .ocr import merge
            else:
                from .causal import merge

            import gc

            gc.collect()
            folder = merge(job["model"]["id"], folder, out / "merged", job.get("model"), events)
            summary["merged_path"] = str(folder)
            kind = "model"
        if output.get("push_to_hub") and output["push_to_hub"].get("repo"):
            from .export import push

            events.stage("pushing", output["push_to_hub"]["repo"])
            summary["hub_url"] = push(folder, output["push_to_hub"]["repo"], bool(output["push_to_hub"].get("private", True)), job, summary, kind)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        events.emit("done", **summary)
        return 0
    except KeyboardInterrupt:
        events.emit("stopped", message="Parado")
        return 130
    except BaseException as exc:  # noqa: BLE001  (cualquier fallo se cuenta a la aplicación, con su pista)
        events.error(exc)
        return 1
    finally:
        sys.stdout = real_stdout
        events.close()


def cmd_merge(args) -> None:
    from .causal import merge

    _quiet()
    path = merge(args.base, Path(args.adapter), Path(args.out))
    print(json.dumps({"merged_path": str(path)}))


def cmd_generate(args) -> None:
    from .causal import generate

    _quiet()
    text = generate(args.model, args.prompt, args.adapter, args.max_new_tokens, args.temperature)
    print(json.dumps({"text": text}, ensure_ascii=False))


def cmd_ocr(args) -> None:
    from .ocr import read_file

    _quiet()
    real_stdout, sys.stdout = sys.stdout, sys.stderr  # el código de los modelos puede imprimir: aquí solo sale el JSON
    try:
        text = read_file(args.model, args.image, args.adapter, {"revision": args.revision, "trust_remote_code": args.trust_remote_code},
                         args.mode, args.prompt, args.task, args.max_side)
    finally:
        sys.stdout = real_stdout
    print(json.dumps({"text": text}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ket", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("detect")
    inspect_cmd = sub.add_parser("inspect")
    inspect_cmd.add_argument("--job", required=True)
    inspect_cmd.add_argument("--rows", type=int, default=5)
    train_cmd = sub.add_parser("train")
    train_cmd.add_argument("--job", required=True)
    train_cmd.add_argument("--events", default=None, help="también en este fichero (JSONL)")
    train_cmd.add_argument("--out", default=None)
    train_cmd.add_argument("--no-stdout", action="store_true")
    merge_cmd = sub.add_parser("merge")
    merge_cmd.add_argument("--base", required=True)
    merge_cmd.add_argument("--adapter", required=True)
    merge_cmd.add_argument("--out", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--model", required=True)
    gen.add_argument("--adapter", default=None)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.7)
    ocr_cmd = sub.add_parser("ocr")
    ocr_cmd.add_argument("--model", required=True)
    ocr_cmd.add_argument("--adapter", default=None)
    ocr_cmd.add_argument("--image", required=True)
    ocr_cmd.add_argument("--mode", choices=("page", "block"), default="page")
    ocr_cmd.add_argument("--prompt", default=None)
    ocr_cmd.add_argument("--task", choices=("text", "table", "formula"), default="text")
    ocr_cmd.add_argument("--max-side", type=int, default=None)
    ocr_cmd.add_argument("--revision", default=None)
    ocr_cmd.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "detect":
        cmd_detect(args)
    elif args.command == "inspect":
        cmd_inspect(args)
    elif args.command == "train":
        sys.exit(cmd_train(args))
    elif args.command == "merge":
        cmd_merge(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "ocr":
        cmd_ocr(args)


if __name__ == "__main__":
    main()
