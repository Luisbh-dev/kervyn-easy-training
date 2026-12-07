//! Kervyn Easy Training: núcleo de la aplicación de escritorio. Expone a la interfaz (React) las órdenes de este
//! módulo; el entrenamiento lo hace el motor de Python (`engine/`) en esta máquina, en un servidor SSH o en una GPU
//! alquilada.

mod awake;
mod cloud;
mod engine;
mod envs;
mod files;
mod git;
mod hf;
mod jobs;
mod remote;
mod secrets;
mod stats;
mod system;
mod util;

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::{json, Value};
use tauri::{AppHandle, Manager};

use crate::util::Res;

fn hf_token() -> Option<String> {
    secrets::get("hf_token").ok().flatten()
}

// ---------------------------------------------------------------------------------------------- máquina

#[tauri::command]
async fn system_info() -> Res<system::SystemInfo> {
    Ok(system::detect().await)
}

#[tauri::command]
async fn engine_status(app: AppHandle) -> Res<engine::EngineStatus> {
    engine::status(&app).await
}

#[tauri::command]
async fn engine_setup(app: AppHandle) -> Res<engine::EngineStatus> {
    engine::setup(&app).await
}

// ---------------------------------------------------------------------------------------------- claves

#[tauri::command]
fn secrets_status() -> Res<Value> {
    let mut out = serde_json::Map::new();
    for name in secrets::NAMES {
        out.insert(name.into(), match secrets::get(name) {
            Ok(Some(value)) => json!({"set": true, "masked": secrets::masked(&value)}),
            Ok(None) => json!({"set": false}),
            Err(e) => json!({"set": false, "error": e}),
        });
    }
    Ok(Value::Object(out))
}

#[tauri::command]
fn secret_set(name: String, value: String) -> Res<()> {
    secrets::set(&name, &value)
}

#[tauri::command]
fn secret_delete(name: String) -> Res<()> {
    secrets::delete(&name)
}

// ---------------------------------------------------------------------------------------------- Hugging Face

#[tauri::command]
async fn hf_kervyn() -> Res<Vec<hf::ModelSummary>> {
    hf::kervyn(hf_token().as_deref()).await
}

#[tauri::command]
async fn hf_search(query: String, task: Option<String>, limit: Option<u32>) -> Res<Vec<hf::ModelSummary>> {
    hf::search(&query, task.as_deref(), limit.unwrap_or(30).min(100), hf_token().as_deref()).await
}

#[tauri::command]
async fn hf_model(id: String) -> Res<hf::ModelDetail> {
    hf::detail(&id, hf_token().as_deref()).await
}

#[tauri::command]
async fn hf_dataset_preview(id: String, config: Option<String>, split: Option<String>) -> Res<Value> {
    hf::dataset_preview(&id, config.as_deref(), split.as_deref(), hf_token().as_deref()).await
}

/// Vista previa de un fichero o carpeta de datos. `task` = `ocr`: imágenes con su texto (y miniaturas); `extensions`:
/// qué ficheros de una carpeta son documentos (los de un repositorio).
#[tauri::command]
async fn preview_file(path: String, limit: Option<usize>, task: Option<String>, extensions: Option<Vec<String>>) -> Res<files::FilePreview> {
    tauri::async_runtime::spawn_blocking(move || files::preview(&path, limit.unwrap_or(8), task.as_deref(), extensions.as_deref()))
        .await.map_err(util::err)?
}

/// Una parte de los datos que se revisa: ruta y, si es una carpeta de documentos, sus extensiones.
#[derive(serde::Deserialize)]
struct StatsPart {
    path: String,
    extensions: Option<Vec<String>>,
}

/// Revisión de los datos (filas repetidas, vacías, longitud en tokens, etiquetas, imágenes) de todas las partes juntas,
/// en un hilo aparte.
#[tauri::command]
async fn data_stats(parts: Vec<StatsPart>, task: String, columns: Option<HashMap<String, String>>) -> Res<stats::DataStats> {
    let parts: Vec<(String, Option<Vec<String>>)> = parts.into_iter().map(|p| (p.path, p.extensions)).collect();
    tauri::async_runtime::spawn_blocking(move || stats::scan_parts(&parts, &task, columns.as_ref())).await.map_err(util::err)?
}

// ---------------------------------------------------------------------------------------------- GitHub y GitLab

#[tauri::command]
async fn git_repos(provider: String, host: Option<String>, query: Option<String>) -> Res<Vec<git::Repo>> {
    git::repos(&provider, host.as_deref(), query.as_deref().unwrap_or("")).await
}

#[tauri::command]
async fn git_branches(provider: String, host: Option<String>, repo: String) -> Res<Value> {
    git::branches(&provider, host.as_deref(), &repo).await
}

/// Baja una rama del repositorio a la carpeta de la aplicación (sustituye la anterior) y dice qué hay dentro.
#[tauri::command]
async fn git_fetch(app: AppHandle, provider: String, host: Option<String>, repo: String, branch: Option<String>) -> Res<git::Fetched> {
    git::fetch(&app, &provider, host.as_deref(), &repo, branch.as_deref()).await
}

#[tauri::command]
async fn git_whoami(provider: String, host: Option<String>) -> Res<String> {
    git::whoami(&provider, host.as_deref()).await
}

/// Vista previa con el motor (formato detectado y filas normalizadas, como las verá el entrenamiento).
#[tauri::command]
async fn engine_inspect(app: AppHandle, draft: Value) -> Res<Value> {
    let path = util::sub_dir(&app, "tmp")?.join("inspect.json");
    util::write_json(&path, &draft)?;
    engine::engine_json(&app, &["inspect", "--job", &path.to_string_lossy()]).await
}

// ---------------------------------------------------------------------------------------------- trabajos

#[tauri::command]
fn job_create(app: AppHandle, draft: Value) -> Res<jobs::JobMeta> {
    jobs::create(&app, draft)
}

#[tauri::command]
async fn job_start(app: AppHandle, id: String) -> Res<jobs::JobMeta> {
    jobs::start(app, id).await
}

#[tauri::command]
async fn job_stop(app: AppHandle, id: String, force: Option<bool>) -> Res<()> {
    jobs::stop(app, id, force.unwrap_or(false)).await
}

#[tauri::command]
fn job_list(app: AppHandle) -> Res<Vec<jobs::JobMeta>> {
    jobs::list(&app)
}

#[tauri::command]
fn job_get(app: AppHandle, id: String) -> Res<Value> {
    let meta = jobs::load_meta(&app, &id)?;
    let dir = jobs::job_dir(&app, &id)?;
    let job = util::read_json(&dir.join("job.json")).unwrap_or(Value::Null);
    let events = jobs::read_events(&app, &id, 0)?;
    Ok(json!({"meta": meta, "job": job, "events": events, "dir": dir.to_string_lossy()}))
}

#[tauri::command]
fn job_delete(app: AppHandle, id: String) -> Res<()> {
    jobs::delete(&app, &id)
}

#[tauri::command]
async fn job_reattach(app: AppHandle, id: String) -> Res<()> {
    let meta = jobs::load_meta(&app, &id)?;
    let task_app = app.clone();
    // el equipo no se suspende mientras se sigue el trabajo (y, en la nube, hasta borrar la máquina)
    let awake = awake::hold();
    tauri::async_runtime::spawn(async move {
        let _awake = awake;
        let result = if meta.cloud.is_some() { cloud::reattach(task_app.clone(), id.clone()).await } else { remote::reattach(task_app.clone(), id.clone()).await };
        if let Err(message) = result {
            jobs::note(&task_app, &id, "error", json!({"message": message}));
        }
    });
    Ok(())
}

/// Respuesta del modelo base y del ajustado al mismo mensaje (solo trabajos con el resultado en esta máquina).
#[tauri::command]
async fn job_generate(app: AppHandle, id: String, prompt: String, tuned: bool) -> Res<Value> {
    engine::ensure_current(&app).await?;
    let meta = jobs::load_meta(&app, &id)?;
    let output = jobs::job_dir(&app, &id)?.join("output");
    let mut args: Vec<String> = vec!["generate".into(), "--prompt".into(), prompt];
    if tuned {
        let merged = output.join("merged");
        let model = output.join("model");
        if merged.is_dir() {
            args.extend(["--model".into(), merged.to_string_lossy().to_string()]);
        } else if model.is_dir() {
            args.extend(["--model".into(), model.to_string_lossy().to_string()]);
        } else {
            args.extend(["--model".into(), meta.model.clone(), "--adapter".into(), output.join("adapter").to_string_lossy().to_string()]);
        }
    } else {
        args.extend(["--model".into(), meta.model.clone()]);
    }
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    engine::engine_json(&app, &refs).await
}

/// Lo que lee el modelo de OCR base o el ajustado en una imagen o un PDF (solo con el resultado en esta máquina).
/// `mode`: `page` (la página entera) o `block` (la imagen como un solo recorte de texto); `task`: `text`, `table` o
/// `formula` (solo en modo `block` con Kervyn OCR).
#[tauri::command]
async fn job_ocr(app: AppHandle, id: String, path: String, tuned: bool, mode: Option<String>, task: Option<String>) -> Res<Value> {
    engine::ensure_current(&app).await?;
    let meta = jobs::load_meta(&app, &id)?;
    let dir = jobs::job_dir(&app, &id)?;
    let output = dir.join("output");
    let job = util::read_json(&dir.join("job.json")).unwrap_or(Value::Null);
    let mut args: Vec<String> = vec!["ocr".into(), "--image".into(), path, "--mode".into(), mode.unwrap_or_else(|| "page".into())];
    let (merged, model) = (output.join("merged"), output.join("model"));
    if tuned && merged.is_dir() {
        args.extend(["--model".into(), merged.to_string_lossy().to_string()]);
    } else if tuned && model.is_dir() {
        args.extend(["--model".into(), model.to_string_lossy().to_string()]);
    } else {
        args.extend(["--model".into(), meta.model.clone()]);
        if tuned {
            args.extend(["--adapter".into(), output.join("adapter").to_string_lossy().to_string()]);
        }
        if let Some(revision) = job["model"]["revision"].as_str().filter(|r| !r.is_empty()) {
            args.extend(["--revision".into(), revision.to_string()]);
        }
    }
    if job["model"]["trust_remote_code"].as_bool() == Some(true) {
        args.push("--trust-remote-code".into());
    }
    if let Some(prompt) = job["train"]["ocr_prompt"].as_str().filter(|p| !p.trim().is_empty()) {
        args.extend(["--prompt".into(), prompt.to_string()]);
    }
    if let Some(task) = task.filter(|t| !t.is_empty()) {
        args.extend(["--task".into(), task]);
    }
    if let Some(side) = job["train"]["ocr_max_side"].as_u64().filter(|n| *n > 0) {
        args.extend(["--max-side".into(), side.to_string()]);
    }
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    engine::engine_json(&app, &refs).await
}

// ---------------------------------------------------------------------------------------------- servidores y nube

#[tauri::command]
async fn ssh_probe(host: String, port: u16, user: String, key: Option<String>) -> Res<Value> {
    let ssh = remote::Ssh::new(host, port, user, key.filter(|k| !k.is_empty()).map(PathBuf::from), None);
    Ok(remote::value_of(&remote::probe(&ssh).await))
}

// ---------------------------------------------------------------------------------------------- entornos

#[tauri::command]
fn env_list(app: AppHandle) -> Res<Vec<envs::SshEnv>> {
    envs::list(&app)
}

#[tauri::command]
fn env_save(app: AppHandle, env: envs::SshEnv) -> Res<envs::SshEnv> {
    envs::save(&app, env)
}

#[tauri::command]
fn env_delete(app: AppHandle, id: String) -> Res<()> {
    envs::delete(&app, &id)
}

#[tauri::command]
async fn env_check(app: AppHandle, id: String) -> Res<envs::SshEnv> {
    envs::check(&app, &id).await
}

#[tauri::command]
async fn runpod_gpus(cloud: String, region: String) -> Res<Vec<cloud::CloudGpu>> {
    cloud::runpod_gpus(&cloud, &region).await
}

#[tauri::command]
async fn runpod_balance() -> Res<f64> {
    cloud::runpod_balance().await
}

#[tauri::command]
async fn vast_offers(min_memory_gb: f64, region: String, max_price: f64, disk_gb: u32) -> Res<Vec<cloud::CloudGpu>> {
    cloud::vast_offers(min_memory_gb, &region, max_price, disk_gb).await
}

#[tauri::command]
async fn vast_balance() -> Res<f64> {
    cloud::vast_balance().await
}

#[tauri::command]
async fn cloud_public_key(app: AppHandle) -> Res<String> {
    cloud::public_key(&app).await
}

#[tauri::command]
fn cloud_live(app: AppHandle) -> Res<Vec<Value>> {
    cloud::live_machines(&app)
}

#[tauri::command]
async fn cloud_delete(app: AppHandle, id: String) -> Res<bool> {
    cloud::delete_machine(&app, &id).await
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        // primero de todos: una segunda copia sale aquí, antes de `setup` (que marcaría como huérfano el trabajo
        // que la primera tiene en marcha), y solo trae al frente la ventana de la que ya está abierta
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(jobs::Running::default())
        .setup(|app| {
            // un trabajo local que quedó «en marcha» cuando se cerró la aplicación ya no lo está
            jobs::repair_orphans(app.handle());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            system_info, engine_status, engine_setup, secrets_status, secret_set, secret_delete, hf_kervyn, hf_search, hf_model,
            hf_dataset_preview, preview_file, engine_inspect, job_create, job_start, job_stop, job_list, job_get, job_delete,
            job_reattach, job_generate, job_ocr, ssh_probe, runpod_gpus, runpod_balance, vast_offers, vast_balance, cloud_public_key,
            cloud_live, cloud_delete, env_list, env_save, env_delete, env_check, data_stats, git_repos, git_branches, git_fetch, git_whoami
        ])
        .run(tauri::generate_context!())
        .expect("no se pudo arrancar Kervyn Easy Training");
}
