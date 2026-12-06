#!/usr/bin/env bash
# Kervyn Easy Training: arranque de un trabajo en un servidor Linux con GPU (por SSH o en una máquina alquilada).
# La aplicación sube la carpeta del trabajo (engine/, job.json y los datos) y lanza, desconectado de la sesión:
#   setsid nohup bash engine/bootstrap.sh <carpeta del trabajo> > run.log 2>&1 < /dev/null &
# Instala uv si falta, prepara un entorno de Python que se reutiliza entre trabajos (con la PyTorch del sistema si ya
# ve la GPU, o la que elige uv para esta máquina) y entrena. Los eventos van a events.jsonl; el PID, a pid.
set -u
JOB=$(cd "${1:-.}" && pwd)
cd "$JOB" || exit 2
echo $$ > pid
ev() { printf '{"t": %s, "type": "%s", %s}\n' "$(date +%s)" "$1" "$2" >> events.jsonl; }
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
ev stage '"stage": "installing", "detail": "Preparando el entorno de Python en el servidor"'
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || wget -qO- https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { ev error '"message": "No se pudo instalar uv en el servidor", "hint": "Comprueba que el servidor tiene salida a internet."'; exit 3; }
KEY=$(sha256sum engine/requirements.txt | cut -c1-12)
ENV=${KET_ENV:-$HOME/.cache/kervyn-easy-training/env-$KEY}
PY=$ENV/bin/python
if [ ! -x "$PY" ] || [ ! -f "$ENV/.ket-ok" ]; then
  rm -rf "$ENV"
  SYSPY=$(command -v python3 || true)
  if [ -n "$SYSPY" ] && "$SYSPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    uv venv -q --system-site-packages --python "$SYSPY" "$ENV" || exit 3      # PyTorch de la imagen (RunPod, Vast…)
  else
    uv venv -q --python 3.12 "$ENV" || exit 3
    uv pip install -q --python "$PY" torch torchvision --torch-backend=auto || { ev error '"message": "No se pudo instalar PyTorch"'; exit 3; }
  fi
  uv pip install -q --python "$PY" -r engine/requirements.txt || { ev error '"message": "No se pudieron instalar las bibliotecas de entrenamiento"'; exit 3; }
  touch "$ENV/.ket-ok"
fi
[ -f secrets.env ] && { set -a; . ./secrets.env; set +a; rm -f secrets.env; }   # token de Hugging Face, si se pidió publicar
PYTHONPATH="$JOB/engine" "$PY" -m ket train --job job.json --events events.jsonl --out output --no-stdout
CODE=$?
echo "$CODE" > exit_code
exit "$CODE"
