<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/kervyn-logo-on-dark.png">
    <img src="assets/brand/kervyn-logo-on-light.png" width="360" alt="Kervyn">
  </picture>
</p>

<h1 align="center">Kervyn Easy Training</h1>

<p align="center">Ajuste fino (fine-tuning) de modelos, fácil y gráfico. En tu GPU, en tu servidor o en una GPU alquilada por horas.<br>
<a href="#english">English below</a></p>

---

<p align="center"><img src="docs/capturas/entrenamiento.png" width="860" alt="Paso de entrenamiento en modo sencillo, con la estimación de memoria de GPU"></p>

## Qué es

Una aplicación de escritorio (Windows, macOS y Linux) para ajustar modelos de Hugging Face a tus datos sin escribir
código. Los modelos de [Kervyn](https://huggingface.co/Kervyn-AI) salen los primeros, pero vale para cualquier modelo
del Hub.

1. **Modelo.** Eliges qué quieres conseguir (chat e instrucciones, conocimiento a partir de textos, embeddings para
   búsqueda, reranker o clasificación) y el modelo: los de Kervyn, los populares o cualquiera buscando en Hugging Face.
   Ves parámetros, licencia, si requiere aceptar licencia y si trae plantilla de chat.
2. **Datos.** Un fichero tuyo (JSONL, JSON, CSV, TSV, Parquet, TXT, Markdown o una carpeta de textos) o un conjunto de
   Hugging Face. El formato se detecta solo (conversaciones, pregunta y respuesta, Alpaca, texto, pares, tripletes,
   etiquetas) y puedes indicar a mano qué columna es cada cosa. Vista previa y parte de evaluación.
3. **Entrenamiento.** LoRA, QLoRA (4 bits) o completo, con el método recomendado para tu GPU y **estimación de memoria de
   GPU** con aviso de si cabe. En **modo sencillo** solo eliges cuánto empeño poner (prueba rápida, equilibrado o
   calidad) y la aplicación pone los valores. En **modo avanzado** tienes todo: optimizador (AdamW, de 8 bits, Adafactor,
   Lion…), programación de la tasa (con tasa mínima, reinicios…), calentamiento, recorte del gradiente, betas de Adam,
   LoRA a fondo (rango, alfa, capas, rsLoRA, DoRA, capas enteras, cuantización de 4 bits), evaluar y guardar cada
   tantos pasos, **parada temprana** y quedarse con el mejor punto, precisión, atención (sdpa, FlashAttention 2),
   agrupar por longitud, semilla, ruido NEFTune para chat, pérdidas de embeddings (MNRL, con caché, CoSENT, AnglE) con
   **Matryoshka**, suavizado de etiquetas… y en los datos, un fichero o split de evaluación aparte y un mensaje de
   sistema. La configuración se puede copiar y cargar en JSON.
4. **Dónde.**
   - **Esta máquina:** detecta tu GPU (NVIDIA, AMD con ROCm o Apple Silicon) e instala por ti Python, la PyTorch que
     corresponde a tu GPU y las bibliotecas, en una carpeta propia de la aplicación.
   - **Tu servidor por SSH:** prueba la conexión, ve sus GPU y entrena allí; si se corta la conexión, el trabajo sigue
     y la aplicación se vuelve a enganchar.
   - **RunPod o Vast.ai:** precios y disponibilidad en directo (filtrados por región), se alquila la máquina, se entrena
     y **se borra sola al terminar**, con **tope de gasto** por trabajo.
   - **Entornos:** una sección para tener a mano dónde puedes entrenar: tu máquina, tus servidores por SSH (se
     guardan, se prueban y muestran sus GPU), RunPod y Vast.ai (saldo y precios). Eliges uno como predeterminado y los
     ajustes nuevos empiezan ahí.
5. **Seguimiento.** Pérdida de entrenamiento y de evaluación, tasa de aprendizaje, velocidad, memoria de GPU, tiempo
   restante y gasto, en directo. Parar guardando lo hecho o cortar. Al acabar: el adaptador o el modelo en tu equipo,
   unirlo con el modelo base, publicarlo en Hugging Face (privado por defecto) y **probarlo** comparando la respuesta
   antes y después.

| Inicio | Ejecución en vivo (modo oscuro) |
|---|---|
| <img src="docs/capturas/inicio.png" alt="Inicio: tu máquina y los modelos de Kervyn"> | <img src="docs/capturas/ejecucion-oscuro.png" alt="Ejecución en vivo"> |
| **Entornos** | **Dónde (modo sencillo: la GPU recomendada)** |
| <img src="docs/capturas/entornos.png" alt="Entornos: esta máquina, servidores SSH, RunPod y Vast.ai"> | <img src="docs/capturas/donde.png" alt="Elegir dónde entrenar"> |
| **Entrenamiento en modo avanzado** | |
| <img src="docs/capturas/entrenamiento-avanzado.png" alt="Todos los ajustes del modo avanzado"> | |

## Seguridad y dinero

- Las claves (Hugging Face, RunPod, Vast.ai) van al **llavero del sistema** (Administrador de credenciales de Windows,
  Llavero de macOS, Secret Service en Linux). Nunca a ficheros ni de vuelta enteras a la interfaz.
- Las máquinas alquiladas **se borran siempre al terminar**, bien o mal, y se comprueba que ya no existen. Si cierras
  la aplicación con una en marcha, al abrirla te avisa y te deja seguirla o borrarla.
- **Tope de gasto** por trabajo: al llegar, se para el entrenamiento, se guarda lo hecho y se borra la máquina.
- Tus datos no salen de tu equipo salvo al servidor que tú elijas.

## Cómo está hecho

| Pieza | Tecnología | Por qué |
|---|---|---|
| Aplicación | [Tauri 2](https://tauri.app) (Rust) | Instalador de ~10 MB, nativo en Windows/macOS/Linux, seguro |
| Interfaz | React + TypeScript + Vite | Con la identidad de kervyn.ai: Archivo y JetBrains Mono, verde Kervyn, zona oscura con acento menta, modo oscuro |
| Motor de entrenamiento | Python: transformers, PEFT, sentence-transformers, bitsandbytes | Lo estándar del ecosistema de Hugging Face |
| Entornos de Python | [uv](https://github.com/astral-sh/uv) (`--torch-backend=auto`) | Elige solo la PyTorch de cada GPU (CUDA, ROCm, CPU, Apple) |
| Remoto y nube | `ssh`/`scp` del sistema, APIs de RunPod y Vast.ai | Una máquina alquilada es un servidor SSH de usar y tirar |

```
src/             interfaz (React)
src-tauri/       núcleo (Rust): hardware, llavero, Hugging Face, trabajos, entornos, SSH, RunPod, Vast.ai
engine/          motor (Python): python -m ket detect | inspect | train | merge | generate
  bootstrap.sh   arranque de un trabajo en un servidor Linux (instala uv y el entorno, entrena)
```

El motor es el mismo en todas partes y habla por **líneas JSON** (`start`, `stage`, `data`, `model`, `progress`, `eval`,
`checkpoint`, `done`, `error`). Para pararlo, un fichero `STOP` en su carpeta de salida: guarda y termina.

## Instalar

Descarga el instalador de la última versión en **Releases** (Windows: `.msi` o `-setup.exe`; macOS: `.dmg`; Linux:
`.AppImage` o `.deb`). Para entrenar en tu equipo, la primera vez pulsa **Inicio → Preparar esta máquina** (unos 5 GB).

## Desarrollar

Requisitos: Node 22, Rust estable, [uv](https://github.com/astral-sh/uv) y, en Linux, las bibliotecas de Tauri
(`libwebkit2gtk-4.1-dev` y compañía).

```bash
npm install
npm run tauri dev          # la aplicación, con recarga en caliente
npm run dev                # solo la interfaz en el navegador, con datos de ejemplo
```

Pruebas:

```bash
# motor (modelos diminutos, en CPU, ~1 min)
cd engine && uv run --with torch --with-requirements requirements.txt --with pytest python -m pytest tests -q
# interfaz
npm run build
# núcleo
cargo test --manifest-path src-tauri/Cargo.toml
```

Instaladores: etiqueta `vX.Y.Z` y GitHub Actions los construye para las tres plataformas (`.github/workflows/release.yml`).

## Licencia

Apache-2.0.

---

## English

**Kervyn Easy Training** is a desktop app (Windows, macOS, Linux) to fine-tune Hugging Face models on your data without
writing code — Kervyn's models first, any Hub model welcome.

- **Tasks:** chat/instruction tuning, continued pre-training on raw text, embeddings, rerankers and text classification.
- **Methods:** LoRA, QLoRA (4-bit) and full fine-tuning, with a recommended method and a GPU-memory estimate that tells you whether it fits.
- **Simple and advanced modes:** simple mode only asks how much effort to spend (quick try, balanced, quality); advanced
  mode exposes everything — optimiser, LR schedule (min-LR, restarts), warm-up, clipping, Adam betas, LoRA in depth
  (rank, alpha, targets, rsLoRA, DoRA, modules to save, 4-bit quantisation), eval/save cadence, **early stopping** and
  best checkpoint, precision, attention (sdpa, FlashAttention 2), length grouping, NEFTune, embedding losses (MNRL,
  cached MNRL, CoSENT, AnglE) with **Matryoshka**, label smoothing, separate eval file/split, system prompt, and JSON
  config copy/load.
- **Data:** local JSONL/JSON/CSV/TSV/Parquet/TXT/Markdown or Hub datasets; format auto-detection and column mapping.
- **Compute:** your local GPU (auto-detected; Python/PyTorch set up for you with `uv`), your own server over SSH, or
  rented GPUs on RunPod and Vast.ai — live prices, **automatic deletion when done** and a **spending cap** per run.
- **Environments:** one place for everywhere you can train — this machine, saved SSH servers (tested, with their GPUs),
  RunPod and Vast.ai (balance and prices) — with a default that new fine-tunes start on.
- **Live dashboard:** training/eval loss, learning rate, throughput, GPU memory, ETA and spend; stop-and-save; merge the
  adapter, push to the Hub (private by default) and compare answers before/after.
- Keys live in the **OS keychain**. Built with Tauri 2 (Rust), React + TypeScript and a Python engine (transformers,
  PEFT, sentence-transformers). Apache-2.0.
