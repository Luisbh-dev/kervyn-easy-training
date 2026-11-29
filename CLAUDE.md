# Kervyn Easy Training — notas para trabajar en este repositorio

Aplicación de escritorio (Tauri 2) para hacer fine-tuning de modelos de Hugging Face de forma gráfica: GPU local,
servidor por SSH, RunPod o Vast.ai. Los modelos de Kervyn (`Kervyn-AI` en Hugging Face) salen primero. Interfaz y
comentarios en español; la interfaz tiene inglés (`src/lib/i18n.ts`).

## Estructura

- `src/`: interfaz React + TypeScript (Vite). Estado en `lib/store.ts` (zustand), puente con el núcleo en
  `lib/api.ts` (fuera de Tauri responde con datos de ejemplo: `npm run dev` enseña todas las pantallas), textos en
  `lib/i18n.ts`, conjuntos de ejemplo del Hub en `lib/examples.ts` (comprobados: Parquet y columnas que reconoce el motor),
  estimación de duración y coste en `lib/presets.ts` (`estimateTime`, tabla `GPU_TFLOPS`, orientativa) y `lib/estimate.ts`,
  valores de partida, estimación de memoria y lista de ajustes avanzados (`ADVANCED_TRAIN`, `DEFAULT_LORA`,
  `advancedChanges`) en `lib/presets.ts`. Dos modos de interfaz (`mode` en la tienda, guardado en el navegador): el
  sencillo esconde los hiperparámetros y avisa si hay ajustes avanzados cambiados; el avanzado lo enseña todo. Un ajuste
  nuevo del motor va en los dos lados: valor por defecto en `ADVANCED_TRAIN` (o `DEFAULT_LORA`) y lectura con
  `.get(…, defecto)` en el motor, para que los `job.json` viejos sigan valiendo. Estilos con los tokens de marca de
  kervyn.ai (`styles/tokens.css`, los mismos de `assets/css/styles.css` de la web: Archivo ancha en titulares, JetBrains
  Mono en etiquetas, verde `#0B6B4D`/menta `#4CC594`, azul de datos, morado de embed, zona oscura); ningún color fuera de
  ese fichero. Logos oficiales en `assets/brand/` (copiados de `kervyn-website/marketing/brand`, cuya guía manda): chip macizo por debajo
  de ~48 px (`components/ui.tsx`, favicon `public/kervyn-mark.svg` = el de la web), chip en capas en grande (cabecera de
  inicio), avatar para el icono de la aplicación, logo con nombre en el README.
- `src-tauri/src/`: núcleo en Rust. `system.rs` (hardware y GPU), `secrets.rs` (llavero del sistema), `hf.rs` (Hub),
  `files.rs` (vista previa de ficheros), `engine.rs` (entorno de Python con uv), `jobs.rs` (trabajos y eventos),
  `envs.rs` (servidores SSH guardados en «Entornos»: `environments.json`, solo la ruta de la clave, nunca la clave),
  `stats.rs` (revisión del fichero de datos sin Python: repetidos, vacíos, tokens ≈ caracteres / 3,6, etiquetas),
  `remote.rs` (SSH/scp), `cloud.rs` (RunPod y Vast.ai, borrado y tope de gasto), `lib.rs` (órdenes para la interfaz).
- `engine/`: motor en Python (`python -m ket`). `data.py` (carga y formatos), `causal.py` (LoRA/QLoRA/completo para
  modelos de lenguaje), `encoders.py` (embeddings, reranker, clasificación), `common.py` (Trainer → eventos, parada con
  `STOP`), `export.py` (publicar en el Hub), `bootstrap.sh` (arranque en un servidor Linux).

## Contrato entre piezas

- `job.json` (lo escribe el núcleo a partir del borrador de la interfaz, `Draft` en `src/lib/types.ts`) es lo que lee el
  motor. Cambiar un campo exige tocar los tres lados.
- El motor emite una línea JSON por evento (`start`, `stage`, `data`, `model`, `progress`, `eval`, `checkpoint`, `log`,
  `done`, `error`, `stopped`); la aplicación añade los suyos con `"origin": "app"` (`cloud`, `cost`…). En la salida
  estándar del motor solo puede haber eventos: todo lo demás va a la de error.
- Las órdenes de Tauri reciben los argumentos en camelCase desde JavaScript (`minMemoryGb` → `min_memory_gb`).

## Comprobar

- Motor (CPU, modelos diminutos): `cd engine && CUDA_VISIBLE_DEVICES= python -m pytest tests -q` con torch,
  `requirements.txt` y pytest instalados.
- Interfaz: `npm run build` (incluye `tsc --noEmit`).
- Núcleo: `cargo test --manifest-path src-tauri/Cargo.toml` (en Linux necesita `libwebkit2gtk-4.1-dev`, `libdbus-1-dev`…;
  la CI lo hace). Desde un Linux sin esas bibliotecas se puede comprobar contra Windows con
  `cargo check --target x86_64-pc-windows-msvc`, poniendo en el PATH un `llvm-rc` de mentira y un preprocesador
  (`CC_x86_64_pc_windows_msvc`) que acepte las opciones de MSVC: `cargo check` no enlaza.
- Versiones de Tauri: `tauri build` se niega a construir si el paquete de npm `@tauri-apps/api` y el crate `tauri` no
  son de la misma versión menor (2.12 con 2.12). Por eso `package.json` fija `~2.12.x`; para subir de menor hay que
  subir los dos a la vez (y los complementos de diálogo y opener tienen que admitirla). `npx tauri build --ci
  --no-bundle` hace esa comprobación al principio, también en una máquina sin las bibliotecas del sistema.
- Capturas de la interfaz: `npm run build && npx vite preview`, y un navegador sin ventana.

## Reglas

- Las máquinas alquiladas se borran siempre al terminar (bien o mal) y se comprueba el borrado; no romper eso.
- Ninguna clave en ficheros, registros ni eventos; las claves solo en el llavero (`secrets.rs`).
- Las versiones de las bibliotecas de Python van con cota inferior (`requirements.txt`): el código del motor tiene que
  valer con las versiones nuevas de transformers/sentence-transformers (ya hay adaptaciones a cambios de nombre).
