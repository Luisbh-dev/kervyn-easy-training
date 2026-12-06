//! Trabajos de entrenamiento: cada uno es una carpeta con `job.json` (lo que lee el motor), `meta.json` (estado, dónde
//! corre, máquina alquilada) y `events.jsonl` (lo que el motor ha contado). Aquí se crean, se listan y se lanzan en
//! esta máquina; los remotos y los de la nube siguen en `remote.rs` y `cloud.rs`.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;

use crate::util::{command, engine_dir, err, now, read_json, sub_dir, write_json, Res};

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Target {
    Local,
    Ssh {
        host: String,
        port: u16,
        user: String,
        key: Option<String>,
    },
    Runpod {
        gpu: String,
        cloud: String,
        #[serde(default)]
        data_centers: Vec<String>,
        disk_gb: u32,
        budget_usd: f64,
        #[serde(default)]
        keep: bool,
        image: Option<String>,
        price_hour: Option<f64>,
    },
    Vast {
        offer_id: u64,
        gpu: String,
        price_hour: f64,
        disk_gb: u32,
        budget_usd: f64,
        #[serde(default)]
        keep: bool,
        image: Option<String>,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CloudMachine {
    pub provider: String,
    pub id: String,
    pub price_hour: f64,
    pub created: String,
    pub deleted: bool,
    pub gpu: String,
    pub ssh_host: Option<String>,
    pub ssh_port: Option<u16>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JobMeta {
    pub id: String,
    pub name: String,
    pub created: String,
    pub task: String,
    pub model: String,
    pub method: String,
    pub target: Target,
    pub status: String,
    pub stage: Option<String>,
    pub started: Option<String>,
    pub finished: Option<String>,
    pub summary: Option<Value>,
    pub error: Option<String>,
    pub cloud: Option<CloudMachine>,
    pub remote_dir: Option<String>,
    pub downloaded: bool,
}

#[derive(Default)]
pub struct Running {
    /// Canal para matar un trabajo local que no atiende la parada
    pub kill: Mutex<HashMap<String, mpsc::Sender<()>>>,
}

pub fn jobs_dir(app: &AppHandle) -> Res<PathBuf> {
    sub_dir(app, "jobs")
}

pub fn job_dir(app: &AppHandle, id: &str) -> Res<PathBuf> {
    if id.is_empty() || id.contains(['/', '\\', '.']) {
        return Err("Identificador de trabajo no válido".into());
    }
    Ok(jobs_dir(app)?.join(id))
}

pub fn load_meta(app: &AppHandle, id: &str) -> Res<JobMeta> {
    let value = read_json(&job_dir(app, id)?.join("meta.json"))?;
    serde_json::from_value(value).map_err(err)
}

pub fn save_meta(app: &AppHandle, meta: &JobMeta) -> Res<()> {
    write_json(&job_dir(app, &meta.id)?.join("meta.json"), &serde_json::to_value(meta).map_err(err)?)?;
    let _ = app.emit("job-meta", meta);
    Ok(())
}

pub fn update_meta<F: FnOnce(&mut JobMeta)>(app: &AppHandle, id: &str, change: F) -> Res<JobMeta> {
    let mut meta = load_meta(app, id)?;
    change(&mut meta);
    save_meta(app, &meta)?;
    Ok(meta)
}

/// Crea el trabajo a partir del borrador de la interfaz: `job.json` para el motor y `meta.json`.
pub fn create(app: &AppHandle, draft: Value) -> Res<JobMeta> {
    let name = draft["name"].as_str().filter(|s| !s.trim().is_empty()).unwrap_or("ajuste").trim().to_string();
    let slug: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect::<String>()
        .split('-').filter(|s| !s.is_empty()).collect::<Vec<_>>().join("-");
    let id = format!("{}-{}", chrono::Local::now().format("%Y%m%d-%H%M%S"), if slug.is_empty() { "ajuste".into() } else { slug.chars().take(32).collect::<String>() });
    let dir = job_dir(app, &id)?;
    std::fs::create_dir_all(dir.join("output")).map_err(err)?;
    let target: Target = serde_json::from_value(draft["target"].clone()).map_err(|e| format!("Destino no válido: {e}"))?;
    let mut job = draft.clone();
    if let Some(object) = job.as_object_mut() {
        object.remove("target");
        object.insert("id".into(), json!(id));
    }
    write_json(&dir.join("job.json"), &job)?;
    let meta = JobMeta {
        id,
        name,
        created: now(),
        task: draft["task"].as_str().unwrap_or("sft").into(),
        model: draft["model"]["id"].as_str().unwrap_or_default().into(),
        method: draft["method"].as_str().unwrap_or("lora").into(),
        target,
        status: "ready".into(),
        stage: None,
        started: None,
        finished: None,
        summary: None,
        error: None,
        cloud: None,
        remote_dir: None,
        downloaded: false,
    };
    save_meta(app, &meta)?;
    Ok(meta)
}

pub fn list(app: &AppHandle) -> Res<Vec<JobMeta>> {
    let mut out = vec![];
    for entry in std::fs::read_dir(jobs_dir(app)?).map_err(err)?.flatten() {
        if let Ok(meta) = load_meta(app, &entry.file_name().to_string_lossy()) {
            out.push(meta);
        }
    }
    out.sort_by(|a, b| b.created.cmp(&a.created));
    Ok(out)
}

pub fn read_events(app: &AppHandle, id: &str, from: usize) -> Res<Vec<Value>> {
    let path = job_dir(app, id)?.join("events.jsonl");
    let Ok(text) = std::fs::read_to_string(&path) else { return Ok(vec![]) };
    Ok(text.lines().skip(from).filter_map(|line| serde_json::from_str(line).ok()).collect())
}

/// Apunta un evento: al fichero del trabajo, a la interfaz y, si cambia el estado, a `meta.json`.
pub fn record(app: &AppHandle, id: &str, line: &str) -> Option<Value> {
    let event: Value = serde_json::from_str(line.trim()).ok()?;
    if let Ok(dir) = job_dir(app, id) {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("events.jsonl")) {
            let _ = writeln!(file, "{}", line.trim());
        }
    }
    let _ = app.emit("job-event", json!({"id": id, "event": event}));
    let kind = event["type"].as_str().unwrap_or_default().to_string();
    match kind.as_str() {
        "stage" => {
            let stage = event["stage"].as_str().map(String::from);
            let _ = update_meta(app, id, |m| {
                m.stage = stage;
                if m.status != "provisioning" || m.stage.as_deref() != Some("installing") {
                    m.status = "running".into();
                }
            });
        }
        "done" => {
            let summary = event.clone();
            let _ = update_meta(app, id, |m| {
                m.status = "done".into();
                m.finished = Some(now());
                m.summary = Some(summary);
            });
        }
        "error" => {
            let message = format!("{}{}", event["message"].as_str().unwrap_or("Error"),
                                  event["hint"].as_str().filter(|h| !h.is_empty()).map(|h| format!("\n{h}")).unwrap_or_default());
            let _ = update_meta(app, id, |m| {
                m.status = "error".into();
                m.finished = Some(now());
                m.error = Some(message);
            });
        }
        "stopped" => {
            let _ = update_meta(app, id, |m| {
                m.status = "stopped".into();
                m.finished = Some(now());
            });
        }
        _ => {}
    }
    Some(event)
}

/// Un evento propio de la aplicación (no del motor), con el mismo formato y `"origin": "app"` (así no cuenta al
/// seguir el fichero de eventos de un servidor).
pub fn note(app: &AppHandle, id: &str, kind: &str, data: Value) {
    let mut event = json!({"t": chrono::Utc::now().timestamp_millis() as f64 / 1000.0, "type": kind, "origin": "app"});
    if let (Some(target), Some(source)) = (event.as_object_mut(), data.as_object()) {
        for (key, value) in source {
            target.insert(key.clone(), value.clone());
        }
    }
    record(app, id, &event.to_string());
}

pub fn is_finished(status: &str) -> bool {
    matches!(status, "done" | "error" | "stopped")
}

/// Lanza el trabajo donde diga su destino.
pub async fn start(app: AppHandle, id: String) -> Res<JobMeta> {
    let meta = load_meta(&app, &id)?;
    if meta.status == "running" || meta.status == "provisioning" || meta.status == "preparing" {
        return Err("Este trabajo ya está en marcha".into());
    }
    if !matches!(meta.target, Target::Local) {
        // antes de alquilar nada: si las imágenes no caben en lo que se sube, se avisa ya
        let job = read_json(&job_dir(&app, &id)?.join("job.json"))?;
        check_remote_images(&job)?;
    }
    let meta = update_meta(&app, &id, |m| {
        m.status = "preparing".into();
        m.started = Some(now());
        m.finished = None;
        m.error = None;
        m.summary = None;
    })?;
    let _ = std::fs::remove_file(job_dir(&app, &id)?.join("events.jsonl"));
    let task_app = app.clone();
    let task_id = id.clone();
    let target = meta.target.clone();
    tauri::async_runtime::spawn(async move {
        let result = match target {
            Target::Local => run_local(task_app.clone(), task_id.clone()).await,
            Target::Ssh { host, port, user, key } => {
                let ssh = crate::remote::Ssh::new(host, port, user, key.map(PathBuf::from), None);
                crate::remote::run_remote(task_app.clone(), task_id.clone(), ssh).await
            }
            Target::Runpod { .. } | Target::Vast { .. } => crate::cloud::run_cloud(task_app.clone(), task_id.clone()).await,
        };
        if let Err(message) = result {
            note(&task_app, &task_id, "error", json!({"message": message}));
        }
    });
    Ok(meta)
}

async fn run_local(app: AppHandle, id: String) -> Res<()> {
    let python = crate::engine::python(&app)?;
    if !python.is_file() {
        return Err("Esta máquina todavía no tiene el entorno de entrenamiento. Prepáralo en Inicio.".into());
    }
    if crate::engine::outdated(&app).unwrap_or(false) {
        note(&app, &id, "stage", json!({"stage": "installing", "detail": "Actualizando el entorno de entrenamiento"}));
        crate::engine::ensure_current(&app).await?;
    }
    let dir = job_dir(&app, &id)?;
    let mut cmd = command(&python);
    cmd.arg("-m").arg("ket").arg("train").arg("--job").arg(dir.join("job.json")).arg("--out").arg(dir.join("output"))
        .current_dir(&dir).env("PYTHONPATH", engine_dir(&app)?).env("PYTHONIOENCODING", "utf-8").env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Ok(Some(token)) = crate::secrets::get("hf_token") {
        cmd.env("HF_TOKEN", token);
    }
    let mut child = cmd.spawn().map_err(err)?;
    let (kill_tx, mut kill_rx) = mpsc::channel::<()>(1);
    if let Some(running) = app.try_state::<Running>() {
        running.kill.lock().map_err(err)?.insert(id.clone(), kill_tx);
    }
    let stdout = child.stdout.take().ok_or("sin salida")?;
    let stderr = child.stderr.take().ok_or("sin salida de error")?;
    let err_path = dir.join("engine.log");
    let err_task = tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        let mut file = std::fs::File::create(err_path).ok();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(f) = file.as_mut() {
                let _ = writeln!(f, "{line}");
            }
        }
    });
    let mut lines = BufReader::new(stdout).lines();
    let mut finished = false;
    loop {
        tokio::select! {
            line = lines.next_line() => match line {
                Ok(Some(line)) => {
                    if let Some(event) = record(&app, &id, &line) {
                        if matches!(event["type"].as_str(), Some("done" | "error" | "stopped")) {
                            finished = true;
                        }
                    }
                }
                _ => break,
            },
            _ = kill_rx.recv() => {
                let _ = child.kill().await;
                note(&app, &id, "stopped", json!({"message": "Parado a la fuerza"}));
                finished = true;
                break;
            }
        }
    }
    let status = child.wait().await.map_err(err)?;
    let _ = err_task.await;
    if let Some(running) = app.try_state::<Running>() {
        running.kill.lock().map_err(err)?.remove(&id);
    }
    if !finished {
        let tail = std::fs::read_to_string(dir.join("engine.log")).unwrap_or_default();
        let last: Vec<&str> = tail.lines().rev().take(8).collect();
        return Err(format!("El motor terminó sin avisar (código {:?}).\n{}", status.code(), last.into_iter().rev().collect::<Vec<_>>().join("\n")));
    }
    Ok(())
}

/// Parada ordenada: el motor guarda y termina en el siguiente paso. Con `force`, se corta ya.
pub async fn stop(app: AppHandle, id: String, force: bool) -> Res<()> {
    let meta = load_meta(&app, &id)?;
    let dir = job_dir(&app, &id)?;
    match &meta.target {
        Target::Local => {
            std::fs::write(dir.join("output").join("STOP"), b"").map_err(err)?;
            if force {
                let sender = app.try_state::<Running>().and_then(|r| r.kill.lock().ok().and_then(|m| m.get(&id).cloned()));
                if let Some(sender) = sender {
                    let _ = sender.send(()).await;
                }
            }
            Ok(())
        }
        _ => crate::remote::stop_remote(app, id, force).await,
    }
}

pub fn delete(app: &AppHandle, id: &str) -> Res<()> {
    let meta = load_meta(app, id)?;
    if !is_finished(&meta.status) && meta.status != "ready" {
        return Err("Para borrar un trabajo, primero páralo".into());
    }
    if let Some(cloud) = &meta.cloud {
        if !cloud.deleted {
            return Err("Este trabajo tiene una máquina alquilada sin borrar: bórrala primero".into());
        }
    }
    std::fs::remove_dir_all(job_dir(app, id)?).map_err(err)
}

/// Un fichero o carpeta de datos local que se sube a un servidor (a `data/<dir>/`) y la ruta con la que lo lee allí el motor.
pub struct Upload {
    pub key: String,
    pub local: PathBuf,
    /// Carpeta de destino dentro de `data/` (vacía: directamente en `data/`). La evaluación va a `eval`, para que
    /// carpetas o ficheros con el mismo nombre que los de entrenamiento no se mezclen en el servidor.
    pub dir: String,
    pub remote: String,
}

/// Lo que hay que subir de los datos del trabajo (los del Hub los baja el servidor). En OCR, un fichero que nombra
/// imágenes se sube con su carpeta, porque las rutas de las imágenes son relativas a ella.
pub fn uploads(job: &Value) -> Vec<Upload> {
    let data = &job["data"];
    if data["source"].as_str() == Some("hub") {
        return vec![];
    }
    let ocr = job["task"].as_str() == Some("ocr");
    let mut out: Vec<Upload> = vec![];
    for key in ["train", "eval"] {
        let Some(text) = data[key].as_str().filter(|s| !s.is_empty()) else { continue };
        let path = PathBuf::from(text);
        if !path.is_absolute() {
            continue;
        }
        let name = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| key.to_string());
        let parent = path.parent().filter(|p| ocr && !path.is_dir() && crate::files::ext(&path) != "parquet" && p.file_name().is_some());
        let (local, tail) = match parent {
            Some(parent) => (parent.to_path_buf(), format!("{}/{}", name(parent), name(&path))),
            None => (path.clone(), name(&path)),
        };
        // la misma carpeta que ya se sube para el entrenamiento: se aprovecha (se sube una sola vez)
        let dir = match out.iter().find(|u| u.local == local) {
            Some(first) => first.dir.clone(),
            None if key == "eval" => "eval".to_string(),
            None => String::new(),
        };
        let remote = if dir.is_empty() { format!("data/{tail}") } else { format!("data/{dir}/{tail}") };
        out.push(Upload { key: key.into(), local, dir, remote });
    }
    out
}

/// `job.json` con las rutas de datos cambiadas a las del servidor (`data/<nombre>`).
pub fn remote_job(job: &Value) -> Value {
    let mut out = job.clone();
    for upload in uploads(job) {
        out["data"][upload.key.as_str()] = json!(upload.remote);
    }
    out
}

/// ¿Es una ruta que en el servidor no puede resolverse dentro de lo subido? Absoluta (también de Windows, con
/// unidad o `\\servidor`) o que sube con `..`. Las barras invertidas de rutas relativas no importan: el motor las
/// normaliza.
fn escapes_folder(text: &str) -> bool {
    let normal = text.trim().replace('\\', "/");
    let bytes = normal.as_bytes();
    let drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    normal.starts_with('/') || drive || normal.split('/').any(|part| part == "..")
}

/// Los valores de la columna de imágenes de un fichero de OCR (jsonl, json, csv o tsv). `column`: la elegida en
/// `data.columns.image`; si no, los alias de `files::IMAGE_COLUMNS`.
fn image_values(path: &std::path::Path, column: Option<&str>) -> Vec<String> {
    let pick = |object: &serde_json::Map<String, Value>| -> Option<String> {
        let value = match column.filter(|c| !c.is_empty()) {
            Some(name) => object.get(name),
            None => crate::files::column(object, &crate::files::IMAGE_COLUMNS, None).map(|(_, v)| v),
        }?;
        value.as_str().or_else(|| value.get("path").and_then(|p| p.as_str())).map(String::from)
    };
    let mut out = vec![];
    match crate::files::ext(path).as_str() {
        "jsonl" => {
            let text = std::fs::read_to_string(path).unwrap_or_default();
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                if let Some(object) = serde_json::from_str::<Value>(line).ok().as_ref().and_then(|v| v.as_object()) {
                    out.extend(pick(object));
                }
            }
        }
        "json" => {
            let value: Value = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
            let list = match value {
                Value::Array(items) => items,
                Value::Object(object) => object.values().find_map(|v| v.as_array().cloned()).unwrap_or_default(),
                _ => vec![],
            };
            for item in &list {
                if let Some(object) = item.as_object() {
                    out.extend(pick(object));
                }
            }
        }
        kind @ ("csv" | "tsv") => {
            let delimiter = if kind == "tsv" { b'\t' } else { b',' };
            let Ok(mut reader) = csv::ReaderBuilder::new().delimiter(delimiter).flexible(true).from_path(path) else { return out };
            let headers: Vec<String> = reader.headers().map(|h| h.iter().map(String::from).collect()).unwrap_or_default();
            for record in reader.records().flatten() {
                let object: serde_json::Map<String, Value> = headers.iter().zip(record.iter()).map(|(k, v)| (k.clone(), json!(v))).collect();
                out.extend(pick(&object));
            }
        }
        _ => {}
    }
    out
}

/// Antes de lanzar un entrenamiento de OCR en un servidor: las imágenes que nombra el fichero de datos tienen que
/// estar dentro de su carpeta y con ruta relativa (solo se sube esa carpeta); si no, el servidor no las encontraría y
/// la máquina alquilada se pagaría para nada.
pub fn check_remote_images(job: &Value) -> Res<()> {
    if job["task"].as_str() != Some("ocr") || job["data"]["source"].as_str() == Some("hub") {
        return Ok(());
    }
    let column = job["data"]["columns"]["image"].as_str();
    let mut errors = vec![];
    for key in ["train", "eval"] {
        let Some(text) = job["data"][key].as_str().filter(|s| !s.is_empty()) else { continue };
        let path = PathBuf::from(text);
        let file = if path.is_dir() {
            match crate::files::metadata_file(&path) {
                Some(file) => file,
                None => continue,
            }
        } else {
            path.clone()
        };
        let bad: Vec<String> = image_values(&file, column).into_iter().filter(|v| escapes_folder(v)).collect();
        if !bad.is_empty() {
            let shown: Vec<String> = bad.iter().take(3).map(|v| format!("«{v}»")).collect();
            errors.push(format!("{} ({} de ellas, por ejemplo {})", file.display(), bad.len(), shown.join(", ")));
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    Err(format!("Estas imágenes quedan fuera de la carpeta de los datos o tienen ruta absoluta, y a un servidor solo se sube esa carpeta: {}. \
                 Pon las imágenes dentro de la carpeta del fichero y usa rutas relativas.", errors.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_paths_are_rewritten_for_the_server() {
        let absolute = if cfg!(windows) { r"C:\datos\chat.jsonl" } else { "/home/yo/datos/chat.jsonl" };
        let job = json!({"data": {"source": "local", "train": absolute, "eval": ""}});
        let files = uploads(&job);
        assert_eq!(files.len(), 1);
        assert_eq!(remote_job(&job)["data"]["train"], "data/chat.jsonl");
        let hub = json!({"data": {"source": "hub", "train": "org/datos"}});
        assert!(uploads(&hub).is_empty());
        assert_eq!(remote_job(&hub)["data"]["train"], "org/datos");
        // OCR: el fichero que nombra las imágenes viaja con su carpeta
        let ocr_file = if cfg!(windows) { r"C:\datos\facturas\etiquetas.jsonl" } else { "/home/yo/datos/facturas/etiquetas.jsonl" };
        let ocr = json!({"task": "ocr", "data": {"source": "local", "train": ocr_file, "eval": ""}});
        let plan = uploads(&ocr);
        assert!(plan[0].local.ends_with("facturas"));
        assert_eq!(remote_job(&ocr)["data"]["train"], "data/facturas/etiquetas.jsonl");
        // un repositorio de GitHub o GitLab bajado es una carpeta local más
        let repo = if cfg!(windows) { r"C:\app\repos\github\org__proyecto" } else { "/app/repos/github/org__proyecto" };
        let git = json!({"task": "cpt", "data": {"source": "git", "train": repo, "eval": ""}});
        assert_eq!(remote_job(&git)["data"]["train"], "data/org__proyecto");
    }

    #[test]
    fn targets_read_from_the_interface() {
        let target: Target = serde_json::from_value(json!({"kind": "runpod", "gpu": "NVIDIA RTX 4090", "cloud": "SECURE", "disk_gb": 60, "budget_usd": 5.0, "image": null, "price_hour": 0.69})).unwrap();
        assert!(matches!(target, Target::Runpod { .. }));
        let target: Target = serde_json::from_value(json!({"kind": "ssh", "host": "gpu.example.com", "port": 22, "user": "root", "key": null})).unwrap();
        assert!(matches!(target, Target::Ssh { port: 22, .. }));
    }

    #[test]
    fn train_and_eval_with_the_same_name_do_not_merge() {
        let (a, b) = if cfg!(windows) { (r"C:\proyectoA\data\train.jsonl", r"E:\validacion\data\eval.jsonl") } else { ("/a/data/train.jsonl", "/b/data/eval.jsonl") };
        let job = json!({"task": "ocr", "data": {"source": "local", "train": a, "eval": b}});
        let plan = uploads(&job);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].dir, "");
        assert_eq!(plan[1].dir, "eval");
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["train"], "data/data/train.jsonl");
        assert_eq!(remote["data"]["eval"], "data/eval/data/eval.jsonl");
        // evaluación en la misma carpeta que el entrenamiento: una sola subida, y la ruta apunta a esa copia
        let same = if cfg!(windows) { (r"C:\d\datos\train.jsonl", r"C:\d\datos\eval.jsonl") } else { ("/d/datos/train.jsonl", "/d/datos/eval.jsonl") };
        let job = json!({"task": "ocr", "data": {"source": "local", "train": same.0, "eval": same.1}});
        assert_eq!(remote_job(&job)["data"]["eval"], "data/datos/eval.jsonl");
        // ficheros de otras tareas con el mismo nombre
        let (c, d) = if cfg!(windows) { (r"C:\a\x.jsonl", r"E:\b\x.jsonl") } else { ("/a/x.jsonl", "/b/x.jsonl") };
        let job = json!({"task": "sft", "data": {"source": "local", "train": c, "eval": d}});
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["train"], "data/x.jsonl");
        assert_eq!(remote["data"]["eval"], "data/eval/x.jsonl");
    }

    #[test]
    fn images_outside_the_folder_are_refused_before_renting() {
        let dir = std::env::temp_dir().join(format!("kervyn-ocr-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("etiquetas.jsonl");
        let job = |path: &std::path::Path, columns: Value| json!({"task": "ocr", "data": {"source": "local", "train": path.to_string_lossy(), "eval": "", "columns": columns}});
        // rutas relativas, también con barras invertidas de Windows: valen
        std::fs::write(&file, "{\"image\": \"recortes\\\\001.png\", \"text\": \"a\"}\n{\"image\": \"b/002.png\", \"text\": \"b\"}\n").unwrap();
        assert!(check_remote_images(&job(&file, json!({}))).is_ok());
        std::fs::write(&file, "{\"image\": \"ok.png\", \"text\": \"a\"}\n{\"image\": \"../fuera/002.png\", \"text\": \"b\"}\n{\"image\": \"C:\\\\scans\\\\3.png\", \"text\": \"c\"}\n").unwrap();
        let message = check_remote_images(&job(&file, json!({}))).unwrap_err();
        assert!(message.contains("../fuera/002.png") && message.contains("2 de ellas"), "{message}");
        // CSV con la columna elegida a mano
        let csv = dir.join("etiquetas.csv");
        std::fs::write(&csv, "scan,texto\n/home/yo/a.png,a\n").unwrap();
        assert!(check_remote_images(&job(&csv, json!({}))).is_ok()); // sin columna reconocida no hay nada que mirar
        assert!(check_remote_images(&job(&csv, json!({"image": "scan"}))).is_err());
        // en otras tareas no se mira
        let sft = json!({"task": "sft", "data": {"source": "local", "train": file.to_string_lossy()}});
        assert!(check_remote_images(&sft).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
