//! Trabajos de entrenamiento: cada uno es una carpeta con `job.json` (lo que lee el motor), `meta.json` (estado, dónde
//! corre, máquina alquilada) y `events.jsonl` (lo que el motor ha contado). Aquí se crean, se listan y se lanzan en
//! esta máquina; los remotos y los de la nube siguen en `remote.rs` y `cloud.rs`.

use std::collections::{HashMap, HashSet};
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
    /// Trabajos que este proceso está llevando ahora (de cualquier destino): se apuntan antes de lanzarlos y se quitan
    /// al terminar la tarea, bien o mal. Un trabajo local «en marcha» que no está aquí es de una ejecución anterior.
    pub active: Mutex<HashSet<String>>,
}

/// ¿Es un trabajo local que consta como en marcha pero que este proceso no está ejecutando? Le pasa si se cerró la
/// aplicación o se reinició el equipo durante el entrenamiento. Los de SSH y nube se retoman solos (`job_reattach`).
fn orphaned(app: &AppHandle, meta: &JobMeta) -> bool {
    if !matches!(meta.target, Target::Local) || !matches!(meta.status.as_str(), "preparing" | "running") {
        return false;
    }
    match app.try_state::<Running>() {
        Some(running) => !running.active.lock().map(|a| a.contains(&meta.id)).unwrap_or(true),
        None => false,
    }
}

const ORPHAN_MESSAGE: &str = "La aplicación se cerró (o el equipo se reinició) durante el entrenamiento. Usa «Repetir con cambios» o «Volver a lanzar».";

/// Al arrancar: los trabajos locales que quedaron en marcha pasan a error, con su aviso en el fichero de eventos.
pub fn repair_orphans(app: &AppHandle) {
    for meta in list(app).unwrap_or_default() {
        if orphaned(app, &meta) {
            note(app, &meta.id, "error", json!({"message": ORPHAN_MESSAGE}));
        }
    }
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
    if !matches!(meta.target, Target::Local) {
        // antes de alquilar nada: si las imágenes no caben en lo que se sube, se avisa ya
        let job = read_json(&job_dir(&app, &id)?.join("job.json"))?;
        check_remote_images(&job)?;
    }
    // `active` es el guarda: comprobar y apuntar el trabajo es un solo paso, y hasta que la tarea anterior no
    // termine de verdad (también el borrado de una máquina alquilada) no se deja volver a lanzar
    {
        let running = app.state::<Running>();
        let mut active = running.active.lock().map_err(err)?;
        let busy = matches!(meta.status.as_str(), "running" | "provisioning" | "preparing");
        // local y fuera de `active`: huérfano, se puede relanzar; los remotos y de la nube en marcha, nunca
        if active.contains(&id) || (busy && !matches!(meta.target, Target::Local)) {
            return Err("Este trabajo ya está en marcha".into());
        }
        active.insert(id.clone());
    }
    let forget = |app: &AppHandle, id: &str| {
        if let Some(running) = app.try_state::<Running>() {
            if let Ok(mut active) = running.active.lock() {
                active.remove(id);
            }
        }
    };
    let prepared = (|| -> Res<JobMeta> {
        let meta = update_meta(&app, &id, |m| {
            m.status = "preparing".into();
            m.started = Some(now());
            m.finished = None;
            m.error = None;
            m.summary = None;
        })?;
        let _ = std::fs::remove_file(job_dir(&app, &id)?.join("events.jsonl"));
        Ok(meta)
    })();
    let meta = match prepared {
        Ok(meta) => meta,
        Err(e) => {
            forget(&app, &id);
            return Err(e);
        }
    };
    let task_app = app.clone();
    let task_id = id.clone();
    let target = meta.target.clone();
    // el equipo no se suspende mientras dure el trabajo; el guarda se suelta al terminar la tarea, como sea
    let awake = crate::awake::hold();
    tauri::async_runtime::spawn(async move {
        let _awake = awake;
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
        if let Some(running) = task_app.try_state::<Running>() {
            if let Ok(mut active) = running.active.lock() {
                active.remove(&task_id);
            }
        }
    });
    Ok(meta)
}

async fn run_local(app: AppHandle, id: String) -> Res<()> {
    if let Some(message) = crate::engine::local_unsupported() {
        return Err(message);
    }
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
        .current_dir(&dir).env_remove("PYTHONHOME").env("PYTHONPATH", engine_dir(&app)?).env("PYTHONIOENCODING", "utf-8").env("PYTHONUNBUFFERED", "1")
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
            if orphaned(&app, &meta) {
                // nadie lo está ejecutando: no hay nada que parar, solo dejar constancia
                note(&app, &id, "stopped", json!({"message": "Parado (la aplicación se había cerrado durante el entrenamiento)"}));
                return Ok(());
            }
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
    if !is_finished(&meta.status) && meta.status != "ready" && !orphaned(app, &meta) {
        return Err("Para borrar un trabajo, primero páralo".into());
    }
    if let Some(cloud) = &meta.cloud {
        if !cloud.deleted {
            return Err("Este trabajo tiene una máquina alquilada sin borrar: bórrala primero".into());
        }
    }
    std::fs::remove_dir_all(job_dir(app, id)?).map_err(err)
}

/// Qué ruta de los datos reescribe una subida: la parte `n` (0 = la primera) o la evaluación.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Slot {
    Part(usize),
    Eval,
}

/// Un fichero o carpeta de datos local que se sube a un servidor (a `data/<dir>/`) y la ruta con la que lo lee allí el motor.
pub struct Upload {
    pub slot: Slot,
    pub local: PathBuf,
    /// Carpeta de destino dentro de `data/` (vacía: directamente en `data/`). La evaluación va a `eval`, y con varias
    /// partes cada una va a `parts/<n>`, para que carpetas o ficheros con el mismo nombre no se mezclen en el servidor.
    pub dir: String,
    pub remote: String,
}

/// Origen de una parte de `data.parts`: el suyo (`local`, `hub` o `git`) o, en un trabajo de antes que no lo dice, `git`
/// si trae `repo` y si no el de `data.source` (el Hub no tenía partes).
fn part_source<'a>(part: &'a Value, mirror: &'a str) -> &'a str {
    match part["source"].as_str() {
        Some(source @ ("local" | "hub" | "git")) => source,
        _ if part["repo"].is_object() => "git",
        _ if mirror == "hub" => "local",
        _ => mirror,
    }
}

/// Las rutas de entrenamiento de este equipo, en el orden de las partes: `data.parts[*].train` o, si no hay partes, la
/// única `data.train`. Las partes del Hub (las baja el servidor) y las vacías quedan como `""`, para que la posición
/// siga siendo la de `data.parts`. Con `data.source` del Hub, una lista de partes sin origen es de antes y se ignora,
/// igual que en el motor.
pub fn parts(job: &Value) -> Vec<String> {
    let data = &job["data"];
    let mirror = data_mirror(data);
    if let Some(list) = listed_parts(data) {
        return list.iter().map(|p| if part_source(p, mirror) == "hub" { String::new() } else { p["train"].as_str().unwrap_or("").to_string() }).collect();
    }
    match data["train"].as_str().filter(|s| !s.is_empty() && mirror != "hub") {
        Some(train) => vec![train.to_string()],
        None => vec![],
    }
}

fn data_mirror(data: &Value) -> &str {
    match data["source"].as_str() {
        Some(source @ ("local" | "hub" | "git")) => source,
        _ => "local",
    }
}

/// `data.parts` si el motor lo usa (`data_parts` de `data.py`): hay alguna parte con `train` y no es una lista de antes
/// (con `data.source` del Hub, la primera parte con `train` no dice su origen). Se devuelve la lista entera, con las
/// partes vacías, para que las posiciones sigan siendo las de `data.parts`. Si no, manda el espejo (`data.train`).
fn listed_parts(data: &Value) -> Option<&Vec<Value>> {
    let list = data["parts"].as_array()?;
    let first = list.iter().find(|p| p["train"].as_str().is_some_and(|t| !t.is_empty()))?;
    let legacy = data_mirror(data) == "hub" && !matches!(first["source"].as_str(), Some("local" | "hub" | "git"));
    if legacy { None } else { Some(list) }
}

/// Lo que hay que subir de los datos del trabajo (los del Hub los baja el servidor). En OCR, un fichero que nombra
/// imágenes se sube con su carpeta, porque las rutas de las imágenes son relativas a ella. Con una sola parte, va
/// directamente a `data/`; con varias, la parte `i` va a `data/parts/<i+1>/`. Lo que ya se sube (misma ruta local) se
/// aprovecha: se sube una sola vez. La evaluación es del Hub (un nombre, no una ruta) si `data.source` lo es.
pub fn uploads(job: &Value) -> Vec<Upload> {
    let data = &job["data"];
    let ocr = job["task"].as_str() == Some("ocr");
    let trains = parts(job);
    let several = trains.len() > 1;
    let mut entries: Vec<(Slot, String)> = trains.into_iter().enumerate().map(|(i, t)| (Slot::Part(i), t)).collect();
    if let Some(eval) = data["eval"].as_str().filter(|_| data["source"].as_str() != Some("hub")) {
        entries.push((Slot::Eval, eval.to_string()));
    }
    let mut out: Vec<Upload> = vec![];
    for (slot, text) in entries {
        if text.is_empty() {
            continue;
        }
        let path = PathBuf::from(&text);
        if !path.is_absolute() {
            continue;
        }
        let fallback = if slot == Slot::Eval { "eval" } else { "train" };
        let name = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| fallback.to_string());
        let parent = path.parent().filter(|p| ocr && !path.is_dir() && crate::files::ext(&path) != "parquet" && p.file_name().is_some());
        let (local, tail) = match parent {
            Some(parent) => (parent.to_path_buf(), format!("{}/{}", name(parent), name(&path))),
            None => (path.clone(), name(&path)),
        };
        // la misma carpeta que ya se sube: se aprovecha (se sube una sola vez)
        let dir = match out.iter().find(|u| u.local == local) {
            Some(first) => first.dir.clone(),
            None => match slot {
                Slot::Eval => "eval".to_string(),
                Slot::Part(i) if several => format!("parts/{}", i + 1),
                Slot::Part(_) => String::new(),
            },
        };
        let remote = if dir.is_empty() { format!("data/{tail}") } else { format!("data/{dir}/{tail}") };
        out.push(Upload { slot, local, dir, remote });
    }
    out
}

/// `job.json` con las rutas de datos cambiadas a las del servidor (`data/<nombre>`). Con partes se reescribe cada
/// `data.parts[i].train` y el espejo `data.train` (el de la primera).
pub fn remote_job(job: &Value) -> Value {
    let mut out = job.clone();
    let has_parts = listed_parts(&job["data"]).is_some();
    for upload in uploads(job) {
        match upload.slot {
            Slot::Eval => out["data"]["eval"] = json!(upload.remote),
            Slot::Part(i) => {
                if has_parts {
                    out["data"]["parts"][i]["train"] = json!(upload.remote);
                }
                if i == 0 {
                    out["data"]["train"] = json!(upload.remote);
                }
            }
        }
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
        // la columna elegida solo vale en las filas que la tienen; si no, los alias
        let value = column.filter(|c| !c.is_empty()).and_then(|name| object.get(name))
            .or_else(|| crate::files::column(object, &crate::files::IMAGE_COLUMNS, None).map(|(_, v)| v))?;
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
    if job["task"].as_str() != Some("ocr") {
        return Ok(());
    }
    let column = job["data"]["columns"]["image"].as_str();
    let mut errors = vec![];
    // las partes del Hub no están en este equipo (vienen vacías) ni se suben; la evaluación del Hub tampoco
    let mut paths = parts(job);
    paths.extend(job["data"]["eval"].as_str().filter(|_| job["data"]["source"].as_str() != Some("hub")).map(String::from));
    let mut seen: Vec<&String> = vec![];
    for text in paths.iter().filter(|s| !s.is_empty()) {
        if seen.contains(&text) {
            continue;
        }
        seen.push(text);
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

    fn abs(unix: &str) -> String {
        if cfg!(windows) { format!("C:{}", unix.replace('/', "\\")) } else { unix.to_string() }
    }

    #[test]
    fn several_parts_go_to_their_own_folders() {
        let (a, b, c) = (abs("/app/repos/github/org__uno/main-aaaaaaa"), abs("/app/repos/github/org__dos/main-bbbbbbb"), abs("/app/repos/github/org__uno/main-aaaaaaa/docs"));
        let part = |t: &str| json!({"train": t, "extensions": ["py"], "repo": null});
        let job = json!({"task": "cpt", "data": {"source": "git", "train": a, "eval": "", "parts": [part(&a), part(&b), part(&a), part(&c)]}});
        let plan = uploads(&job);
        assert_eq!(plan.len(), 4);
        assert_eq!(plan[0].dir, "parts/1");
        assert_eq!(plan[1].dir, "parts/2");
        assert_eq!(plan[2].dir, "parts/1"); // misma ruta local que la primera: se sube una vez
        assert_eq!(plan[3].dir, "parts/4");
        assert_eq!(plan[2].slot, Slot::Part(2));
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["parts"][0]["train"], "data/parts/1/main-aaaaaaa");
        assert_eq!(remote["data"]["parts"][1]["train"], "data/parts/2/main-bbbbbbb");
        assert_eq!(remote["data"]["parts"][2]["train"], "data/parts/1/main-aaaaaaa");
        assert_eq!(remote["data"]["parts"][3]["train"], "data/parts/4/docs");
        assert_eq!(remote["data"]["train"], "data/parts/1/main-aaaaaaa"); // espejo de la primera
        assert_eq!(remote["data"]["parts"][1]["extensions"][0], "py"); // lo demás intacto
        // una parte sin más: como un trabajo normal, directamente en data/
        let one = json!({"task": "cpt", "data": {"source": "git", "train": a, "parts": [part(&a)]}});
        assert_eq!(uploads(&one)[0].dir, "");
        let remote = remote_job(&one);
        assert_eq!(remote["data"]["train"], "data/main-aaaaaaa");
        assert_eq!(remote["data"]["parts"][0]["train"], "data/main-aaaaaaa");
        // hub con una lista de antes (partes sin origen): se ignora, como en el motor
        let hub = json!({"task": "sft", "data": {"source": "hub", "train": "org/datos", "parts": [part(&a), part(&b)]}});
        assert!(uploads(&hub).is_empty());
        assert!(parts(&hub).is_empty());
        assert_eq!(remote_job(&hub), hub);
        // la primera parte con `train` es la que cuenta: una parte vacía del Hub delante no hace que valga la lista
        let sourceless = json!({"data": {"source": "hub", "train": "org/a", "parts": [{"source": "hub", "train": ""}, {"train": "/abs/x.jsonl"}]}});
        assert!(parts(&sourceless).is_empty());
        // con origen en la primera parte con `train`, la lista vale y las posiciones son las de `data.parts`
        let sourced = json!({"data": {"source": "hub", "train": "org/a", "parts": [{"source": "hub", "train": ""}, {"source": "local", "train": "/abs/x.jsonl"}]}});
        assert_eq!(parts(&sourced), ["", "/abs/x.jsonl"]);
        // todas vacías: manda el espejo, y `remote_job` no toca la lista
        let empty = json!({"task": "sft", "data": {"source": "local", "train": a, "parts": [{"train": ""}, {"train": ""}]}});
        assert_eq!(parts(&empty), [a.as_str()]);
        assert_eq!(remote_job(&empty)["data"]["parts"], empty["data"]["parts"]);
        let empty_hub = json!({"data": {"source": "hub", "train": "org/a", "parts": [{"train": ""}]}});
        assert!(parts(&empty_hub).is_empty());
    }

    #[test]
    fn hub_parts_stay_where_they_are_and_keep_their_place() {
        let (a, b) = (abs("/d/uno/charlas.jsonl"), abs("/app/repos/github/org__dos/main-bbbbbbb"));
        let hub = json!({"source": "hub", "train": "org/charlas", "config": "es", "split": "train", "extensions": [], "repo": null});
        let local = json!({"source": "local", "train": a, "extensions": [], "repo": null});
        let git = json!({"source": "git", "train": b, "extensions": ["md"], "repo": {"repo": "org/dos"}});
        // el Hub primero (espejo del Hub): la evaluación es un nombre del Hub y no se sube
        let job = json!({"task": "sft", "data": {"source": "hub", "train": "org/charlas", "eval": "org/charlas", "parts": [hub.clone(), local.clone(), git]}});
        assert_eq!(parts(&job), ["", a.as_str(), b.as_str()]);
        let plan = uploads(&job);
        assert_eq!(plan.iter().map(|u| (u.slot, u.dir.clone())).collect::<Vec<_>>(), [(Slot::Part(1), "parts/2".to_string()), (Slot::Part(2), "parts/3".to_string())]);
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["parts"][0]["train"], "org/charlas");
        assert_eq!(remote["data"]["parts"][1]["train"], "data/parts/2/charlas.jsonl");
        assert_eq!(remote["data"]["parts"][2]["train"], "data/parts/3/main-bbbbbbb");
        assert_eq!(remote["data"]["train"], "org/charlas"); // el espejo es la del Hub
        assert_eq!(remote["data"]["eval"], "org/charlas");
        // el Hub después de un fichero: la evaluación sí es un fichero de este equipo
        let e = abs("/d/uno/eval.jsonl");
        let job = json!({"task": "ocr", "data": {"source": "local", "train": a, "eval": e, "parts": [local, hub]}});
        assert_eq!(parts(&job), [a.as_str(), ""]);
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["train"], "data/parts/1/uno/charlas.jsonl");
        assert_eq!(remote["data"]["parts"][1]["train"], "org/charlas");
        assert_eq!(remote["data"]["eval"], "data/parts/1/uno/eval.jsonl"); // OCR: la misma carpeta que la parte 1
        assert!(check_remote_images(&job).is_ok()); // la parte del Hub no se mira (no es de este equipo)
        // una parte de antes sin origen pero con repositorio es de un repositorio
        let old = json!({"data": {"source": "local", "train": a, "parts": [{"train": a, "repo": null}, {"train": b, "repo": {"repo": "org/dos"}}]}});
        assert_eq!(parts(&old).len(), 2);
    }

    #[test]
    fn eval_may_share_a_folder_with_a_part_and_ocr_files_travel_with_their_parent() {
        let (a, b, e) = (abs("/d/uno/datos.jsonl"), abs("/d/dos/etiquetas.jsonl"), abs("/d/dos/eval.jsonl"));
        let part = |t: &str| json!({"train": t, "extensions": [], "repo": null});
        let job = json!({"task": "ocr", "data": {"source": "local", "train": a, "eval": e, "parts": [part(&a), part(&b)]}});
        let plan = uploads(&job);
        assert_eq!(plan.len(), 3);
        assert!(plan[1].local.ends_with("dos"));
        assert_eq!(plan[0].dir, "parts/1");
        assert_eq!(plan[2].dir, "parts/2"); // la evaluación reutiliza la carpeta de la parte 2
        assert_eq!(plan[2].slot, Slot::Eval);
        let remote = remote_job(&job);
        assert_eq!(remote["data"]["parts"][0]["train"], "data/parts/1/uno/datos.jsonl");
        assert_eq!(remote["data"]["parts"][1]["train"], "data/parts/2/dos/etiquetas.jsonl");
        assert_eq!(remote["data"]["eval"], "data/parts/2/dos/eval.jsonl");
        assert_eq!(remote["data"]["train"], "data/parts/1/uno/datos.jsonl");
        // fuera de OCR, la evaluación va a eval/ si no comparte ruta
        let sft = json!({"task": "sft", "data": {"source": "local", "train": a, "eval": e, "parts": [part(&a), part(&b)]}});
        assert_eq!(uploads(&sft).iter().map(|u| u.dir.clone()).collect::<Vec<_>>(), ["parts/1", "parts/2", "eval"]);
    }

    #[test]
    fn remote_images_are_checked_in_every_part() {
        let dir = std::env::temp_dir().join(format!("kervyn-ocr-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (ok, bad, other) = (dir.join("ok.jsonl"), dir.join("bad.jsonl"), dir.join("otra.jsonl"));
        std::fs::write(&ok, "{\"image\": \"a.png\", \"text\": \"a\"}
").unwrap();
        std::fs::write(&bad, "{\"image\": \"../fuera/b.png\", \"text\": \"b\"}
").unwrap();
        // esta parte no tiene la columna elegida: se usan los alias
        std::fs::write(&other, "{\"image\": \"/abs/c.png\", \"text\": \"c\"}
").unwrap();
        let part = |p: &std::path::Path| json!({"train": p.to_string_lossy(), "extensions": [], "repo": null});
        let job = |parts: Vec<Value>, columns: Value| json!({"task": "ocr", "data": {"source": "local", "train": "", "eval": "", "parts": parts, "columns": columns}});
        assert!(check_remote_images(&job(vec![part(&ok), part(&ok)], json!({}))).is_ok());
        let message = check_remote_images(&job(vec![part(&ok), part(&bad)], json!({}))).unwrap_err();
        assert!(message.contains("bad.jsonl") && message.contains("../fuera/b.png") && !message.contains("ok.jsonl"), "{message}");
        let message = check_remote_images(&job(vec![part(&ok), part(&other)], json!({"image": "scan"}))).unwrap_err();
        assert!(message.contains("/abs/c.png"), "{message}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
