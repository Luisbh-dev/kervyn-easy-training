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
   etiquetas) y puedes indicar a mano qué columna es cada cosa. Vista previa y parte de evaluación. La aplicación
   **revisa el fichero entero**: ejemplos repetidos, vacíos o ilegibles, conversaciones sin respuesta, longitud en tokens
   (con la longitud máxima recomendada, que en modo sencillo se pone sola) y reparto de etiquetas. Puedes arrastrar el
   fichero a la ventana o, si no tienes datos a mano, probar con un conjunto de ejemplo de Hugging Face.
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
   - **Duración y coste estimados** antes de lanzar (orientativos), con aviso si el tope de gasto se queda corto.
   - **Entornos:** una sección para tener a mano dónde puedes entrenar: tu máquina, tus servidores por SSH (se
     guardan, se prueban y muestran sus GPU), RunPod y Vast.ai (saldo y precios). Eliges uno como predeterminado y los
     ajustes nuevos empiezan ahí.
5. **Seguimiento.** Pérdida de entrenamiento y de evaluación, tasa de aprendizaje, velocidad, memoria de GPU, tiempo
   restante y gasto, en directo. Parar guardando lo hecho o cortar. Al acabar: el adaptador o el modelo en tu equipo,
   unirlo con el modelo base, publicarlo en Hugging Face (privado por defecto) y **probarlo** comparando la respuesta
   antes y después. El progreso se ve en el título de la ventana y, al terminar, la aplicación avisa en la barra de
   tareas. **Repetir con cambios** abre la configuración de cualquier ejecución en el asistente.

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
src-tauri/       núcleo (Rust): hardware, llavero, Hugging Face, revisión de datos, trabajos, entornos, SSH, RunPod, Vast.ai
engine/          motor (Python): python -m ket detect | inspect | train | merge | generate
  bootstrap.sh   arranque de un trabajo en un servidor Linux (instala uv y el entorno, entrena)
```

El motor es el mismo en todas partes y habla por **líneas JSON** (`start`, `stage`, `data`, `model`, `progress`, `eval`,
`checkpoint`, `done`, `error`). Para pararlo, un fichero `STOP` en su carpeta de salida: guarda y termina.

## Instalar

Descarga el instalador de la última versión en **Releases** (Windows: `.msi` o `-setup.exe`; macOS: `.dmg`; Linux:
`.AppImage` o `.deb`). Los instaladores aún no van firmados: Windows puede avisar con SmartScreen (**Más información →
Ejecutar de todas formas**) y macOS puede pedir que permitas la aplicación en **Ajustes del Sistema → Privacidad y
seguridad**. Para entrenar en tu equipo, la primera vez pulsa **Inicio → Preparar esta máquina** (unos 5 GB).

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

<p align="center">Fine-tuning for models, easy and graphical. On your GPU, on your server or on a GPU rented by the hour.</p>

### What it is

A desktop app (Windows, macOS and Linux) to fine-tune Hugging Face models on your own data without writing code.
[Kervyn](https://huggingface.co/Kervyn-AI)'s models are listed first, but it works with any model on the Hub. The
interface is available in Spanish and English (**Settings → Language**).

1. **Model.** Choose what you want to achieve (chat and instructions, knowledge from raw text, embeddings for search,
   a reranker or classification) and the model: Kervyn's, the popular ones, or any model you find by searching Hugging
   Face. You see its parameters, licence, whether it is gated (you must accept a licence) and whether it ships a chat
   template.
2. **Data.** A file of your own (JSONL, JSON, CSV, TSV, Parquet, TXT, Markdown or a folder of texts) or a Hugging Face
   dataset. The format is detected automatically (conversations, question and answer, Alpaca, raw text, pairs,
   triplets, labels) and you can map by hand which column is which. Preview and an evaluation split. The app **checks
   the whole file**: duplicated, empty or unreadable examples, conversations without a reply, length in tokens (with the
   recommended max length, which simple mode sets by itself) and the label balance. You can drag the file onto the
   window or, if you have no data at hand, try an example dataset from Hugging Face.
3. **Training.** LoRA, QLoRA (4-bit) or full fine-tuning, with the recommended method for your GPU and a **GPU memory
   estimate** that tells you whether it fits. In **simple mode** you only choose how much effort to put in (quick try,
   balanced or quality) and the app sets the values. In **advanced mode** you get everything: optimiser (AdamW, 8-bit,
   Adafactor, Lion…), learning-rate schedule (with a minimum rate, restarts…), warm-up, gradient clipping, Adam betas,
   LoRA in depth (rank, alpha, target modules, rsLoRA, DoRA, fully trained modules, 4-bit quantisation), evaluating and
   saving every so many steps, **early stopping** and keeping the best checkpoint, precision, attention (sdpa,
   FlashAttention 2), grouping by length, seed, NEFTune noise for chat, embedding losses (MNRL, cached MNRL, CoSENT,
   AnglE) with **Matryoshka**, label smoothing… and for the data, a separate evaluation file or split and a system
   message. The configuration can be copied and loaded as JSON.
4. **Where.**
   - **This machine:** detects your GPU (NVIDIA, AMD with ROCm or Apple Silicon) and installs Python, the PyTorch build
     that matches your GPU and the libraries for you, in a folder of the app's own.
   - **Your server over SSH:** tests the connection, sees its GPUs and trains there; if the connection drops, the job
     keeps running and the app reattaches.
   - **RunPod or Vast.ai:** live prices and availability (filtered by region); the machine is rented, trains and **is
     deleted automatically when it finishes**, with a **spending cap** per job.
   - **Estimated time and cost** before launching (a rough guide), with a warning if the spending cap may fall short.
   - **Environments:** one section that keeps everywhere you can train at hand: your machine, your SSH servers (saved,
     tested, with their GPUs shown), RunPod and Vast.ai (balance and prices). Pick one as the default and new fine-tunes
     start there.
5. **Monitoring.** Training and evaluation loss, learning rate, throughput, GPU memory, time left and spend, live. Stop
   and save what is done, or kill it. When it finishes: the adapter or the model on your computer, merge it into the
   base model, push it to Hugging Face (private by default) and **try it**, comparing the answer before and after.
   Progress shows in the window title and, when it finishes, the app flags itself in the taskbar. **Repeat with
   changes** opens the configuration of any run in the wizard.

| Home | Live run (dark mode) |
|---|---|
| <img src="docs/capturas/inicio.png" alt="Home: your machine and Kervyn's models"> | <img src="docs/capturas/ejecucion-oscuro.png" alt="Live run"> |
| **Environments** | **Where (simple mode: the recommended GPU)** |
| <img src="docs/capturas/entornos.png" alt="Environments: this machine, SSH servers, RunPod and Vast.ai"> | <img src="docs/capturas/donde.png" alt="Choosing where to train"> |
| **Training in advanced mode** | |
| <img src="docs/capturas/entrenamiento-avanzado.png" alt="Every setting of the advanced mode"> | |

### Safety and money

- Keys (Hugging Face, RunPod, Vast.ai) go to the **system keychain** (Windows Credential Manager, macOS Keychain,
  Secret Service on Linux). Never to files, and never back to the interface in full.
- Rented machines **are always deleted when the job ends**, whether it succeeds or fails, and the app checks that they
  are gone. If you close the app while one is running, it warns you when you open it again and lets you follow or
  delete it.
- **Spending cap** per job: when it is reached, training stops, what is done is saved and the machine is deleted.
- Your data never leaves your computer except to the server you choose.

### How it is built

| Part | Technology | Why |
|---|---|---|
| App | [Tauri 2](https://tauri.app) (Rust) | ~10 MB installer, native on Windows/macOS/Linux, secure |
| Interface | React + TypeScript + Vite | With the kervyn.ai identity: Archivo and JetBrains Mono, Kervyn green, dark area with a mint accent, dark mode |
| Training engine | Python: transformers, PEFT, sentence-transformers, bitsandbytes | The standard of the Hugging Face ecosystem |
| Python environments | [uv](https://github.com/astral-sh/uv) (`--torch-backend=auto`) | Picks the right PyTorch build for each GPU by itself (CUDA, ROCm, CPU, Apple) |
| Remote and cloud | The system's `ssh`/`scp`, RunPod and Vast.ai APIs | A rented machine is a throw-away SSH server |

```
src/             interface (React)
src-tauri/       core (Rust): hardware, keychain, Hugging Face, data check, jobs, environments, SSH, RunPod, Vast.ai
engine/          engine (Python): python -m ket detect | inspect | train | merge | generate
  bootstrap.sh   starts a job on a Linux server (installs uv and the environment, trains)
```

The engine is the same everywhere and talks in **JSON lines** (`start`, `stage`, `data`, `model`, `progress`, `eval`,
`checkpoint`, `done`, `error`). To stop it, a `STOP` file in its output folder: it saves and finishes.

### Install

Download the installer of the latest version from **Releases** (Windows: `.msi` or `-setup.exe`; macOS: `.dmg`; Linux:
`.AppImage` or `.deb`). The installers are not code-signed yet: Windows may show a SmartScreen warning (**More info →
Run anyway**) and macOS may ask you to allow the app in **System Settings → Privacy & Security**. To train on your
computer, the first time press **Home → Set up this machine** (about 5 GB).

### Develop

Requirements: Node 22, stable Rust, [uv](https://github.com/astral-sh/uv) and, on Linux, Tauri's libraries
(`libwebkit2gtk-4.1-dev` and friends).

```bash
npm install
npm run tauri dev          # the app, with hot reload
npm run dev                # only the interface in the browser, with sample data
```

Tests:

```bash
# engine (tiny models, on CPU, ~1 min)
cd engine && uv run --with torch --with-requirements requirements.txt --with pytest python -m pytest tests -q
# interface
npm run build
# core
cargo test --manifest-path src-tauri/Cargo.toml
```

Installers: a `vX.Y.Z` tag and GitHub Actions builds them for the three platforms (`.github/workflows/release.yml`).

### Licence

Apache-2.0.
