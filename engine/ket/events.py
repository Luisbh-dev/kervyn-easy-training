"""Eventos del motor: una línea JSON por evento en la salida estándar (la lee la aplicación) y, si se pide, también en
un fichero (para seguir un trabajo remoto con ``tail``). Nada más se escribe en la salida estándar: los avisos de las
bibliotecas van a la salida de error."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any


class Events:
    def __init__(self, path: str | Path | None = None, stdout: bool = True, stream=None):
        self.path = Path(path) if path else None
        self.stdout = stdout
        self.stream = stream or sys.stdout  # el canal de eventos se fija al crear: luego sys.stdout puede ir a la de error
        self._handle = self.path.open("a", encoding="utf-8") if self.path else None

    def emit(self, kind: str, /, **data: Any) -> None:
        line = json.dumps({"t": round(time.time(), 3), "type": kind, **data}, ensure_ascii=False, default=str)
        if self.stdout:
            self.stream.write(line + "\n")
            self.stream.flush()
        if self._handle:
            self._handle.write(line + "\n")
            self._handle.flush()

    def log(self, message: str, level: str = "info") -> None:
        self.emit("log", level=level, message=message)

    def stage(self, stage: str, detail: str = "") -> None:
        self.emit("stage", stage=stage, detail=detail)

    def error(self, exc: BaseException, hint: str = "") -> None:
        self.emit("error", message=f"{type(exc).__name__}: {exc}", hint=hint or hint_for(exc),
                  trace="".join(traceback.format_exception(exc))[-4000:])

    def close(self) -> None:
        if self._handle:
            self._handle.close()


def hint_for(exc: BaseException) -> str:
    """Una pista en llano para los errores más comunes."""

    text = f"{type(exc).__name__}: {exc}".lower()
    if "out of memory" in text or "outofmemory" in text:
        return ("La GPU se ha quedado sin memoria. Prueba con QLoRA, un lote más pequeño (con más acumulación de "
                "gradiente), una longitud máxima menor o una GPU con más memoria.")
    if "gated" in text or "401" in text or "403" in text or "access to model" in text:
        return ("El modelo es privado o requiere aceptar su licencia en Hugging Face. Acéptala en la página del modelo "
                "y guarda tu token de Hugging Face en Ajustes.")
    if "bitsandbytes" in text:
        return "QLoRA necesita una GPU NVIDIA con bitsandbytes. En esta máquina usa LoRA o entrenamiento completo."
    if "trust_remote_code" in text:
        return "Este modelo trae código propio: activa «Confiar en el código del modelo» solo si te fías de su autor."
    if "no space left" in text:
        return "No queda espacio en disco. Libera espacio o elige otra carpeta de trabajo."
    if "no encuentro la imagen" in text or "cannot identify image file" in text:
        return ("Alguna imagen no está donde dicen los datos o no se puede abrir. Las rutas relativas se buscan desde la carpeta "
                "del fichero de datos; si entrenas en otra máquina, se sube esa carpeta entera.")
    return ""
