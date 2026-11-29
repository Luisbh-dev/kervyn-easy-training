//! GPU alquiladas: RunPod y Vast.ai. Para la aplicación, una máquina alquilada es un servidor SSH de usar y tirar:
//! se crea con la clave SSH propia de la aplicación, se espera a que acepte conexiones, el trabajo corre como en
//! `remote.rs` y, al terminar (bien o mal), **la máquina se borra** y se comprueba que ya no existe.
//!
//! Protecciones de gasto: tope en dólares por trabajo (se para el entrenamiento, se baja lo hecho y se borra la
//! máquina), y la máquina queda apuntada en `meta.json` para que la aplicación avise al abrirse si alguna quedó viva.

use std::path::PathBuf;
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use tauri::AppHandle;

use crate::jobs::{is_finished, job_dir, load_meta, note, update_meta, CloudMachine, Target};
use crate::remote::{follow, run_remote, Ssh};
use crate::util::{err, now, run, sub_dir, which, Res};

const RUNPOD_API: &str = "https://api.runpod.io/v2";
const VAST_API: &str = "https://console.vast.ai/api/v0";
pub const RUNPOD_IMAGE: &str = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404";
pub const VAST_IMAGE: &str = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel";

fn http() -> Res<reqwest::Client> {
    reqwest::Client::builder().user_agent("kervyn-easy-training/0.1").timeout(Duration::from_secs(60)).build().map_err(err)
}

fn key(name: &str, provider: &str) -> Res<String> {
    crate::secrets::get(name)?.ok_or_else(|| format!("Falta la clave de {provider}: guárdala en Ajustes"))
}

async fn call(method: reqwest::Method, url: String, token: &str, body: Option<Value>) -> Res<(u16, Value)> {
    let mut request = http()?.request(method, &url).bearer_auth(token);
    if let Some(body) = body {
        request = request.json(&body);
    }
    let response = request.send().await.map_err(err)?;
    let status = response.status().as_u16();
    let text = response.text().await.map_err(err)?;
    let value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"error": text.chars().take(500).collect::<String>()}));
    Ok((status, value))
}

// ---------------------------------------------------------------------------------------------- clave SSH

pub fn key_path(app: &AppHandle) -> Res<PathBuf> {
    Ok(sub_dir(app, "ssh")?.join("kervyn_cloud_ed25519"))
}

/// La clave SSH de la aplicación para las máquinas alquiladas (se crea la primera vez con `ssh-keygen`).
pub async fn public_key(app: &AppHandle) -> Res<String> {
    let private = key_path(app)?;
    let public = private.with_extension("pub");
    if !public.is_file() {
        let keygen = which("ssh-keygen").ok_or("No encuentro ssh-keygen (OpenSSH). En Windows: Configuración → Aplicaciones → Características opcionales → Cliente OpenSSH.")?;
        let path = private.display().to_string();
        let out = run(&keygen, &["-q", "-t", "ed25519", "-N", "", "-C", "kervyn-easy-training", "-f", &path]).await?;
        if out.code != 0 {
            return Err(format!("ssh-keygen: {}", out.stderr.trim()));
        }
    }
    Ok(std::fs::read_to_string(public).map_err(err)?.trim().to_string())
}

// ---------------------------------------------------------------------------------------------- RunPod

#[derive(Serialize, Clone, Debug)]
pub struct CloudGpu {
    pub id: String,
    pub name: String,
    pub memory_gb: f64,
    pub price_hour: f64,
    pub availability: String,
    pub location: Option<String>,
    pub reliability: Option<f64>,
    pub cpus: Option<f64>,
    pub ram_gb: Option<f64>,
    pub download_mbps: Option<f64>,
    pub offer_id: Option<u64>,
}

pub const EUROPE: &str = "FR,NL,SE,RO,CZ,NO,IS,DE,ES,PL,FI,DK,BE,IT,GB,IE,PT,AT,CH";
pub const NORTH_AMERICA: &str = "US,CA";

pub async fn runpod_gpus(cloud: &str, region: &str) -> Res<Vec<CloudGpu>> {
    let token = key("runpod_api_key", "RunPod")?;
    let mut url = format!("{RUNPOD_API}/catalog/gpus?include=AVAILABILITY&product=POD&cloud={cloud}");
    match region {
        "europe" => url.push_str(&format!("&countryCodes={EUROPE}")),
        "north_america" => url.push_str(&format!("&countryCodes={NORTH_AMERICA}")),
        _ => {}
    }
    let (status, body) = call(reqwest::Method::GET, url, &token, None).await?;
    if status != 200 {
        return Err(format!("RunPod respondió {status}: {}", body));
    }
    let price_key = cloud.to_lowercase();
    let mut out: Vec<CloudGpu> = body["gpus"].as_array().cloned().unwrap_or_default().iter().filter_map(|gpu| {
        let availability = gpu["availability"].as_str().unwrap_or("NONE").to_string();
        let price = gpu["price"][price_key.as_str()].as_f64()?;
        if availability == "NONE" {
            return None;
        }
        let id = gpu["id"].as_str()?.to_string();
        Some(CloudGpu { name: id.replace("NVIDIA ", ""), id, memory_gb: gpu["memory"].as_f64().unwrap_or(0.0), price_hour: price, availability,
                        location: None, reliability: None, cpus: None, ram_gb: None, download_mbps: None, offer_id: None })
    }).collect();
    out.sort_by(|a, b| a.price_hour.partial_cmp(&b.price_hour).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

pub async fn runpod_balance() -> Res<f64> {
    let token = key("runpod_api_key", "RunPod")?;
    let (status, body) = call(reqwest::Method::GET, format!("{RUNPOD_API}/billing/balance"), &token, None).await?;
    if status != 200 {
        return Err(format!("RunPod respondió {status}"));
    }
    Ok(body["balanceAmount"].as_f64().unwrap_or(0.0))
}

async fn runpod_create(app: &AppHandle, id: &str, gpu: &str, cloud: &str, data_centers: &[String], disk: u32, image: Option<&str>) -> Res<String> {
    let token = key("runpod_api_key", "RunPod")?;
    let public = public_key(app).await?;
    let mut body = json!({
        "name": format!("kervyn-et-{}", id.chars().rev().take(24).collect::<String>().chars().rev().collect::<String>()),
        "cloud": cloud,
        "image": image.unwrap_or(RUNPOD_IMAGE),
        "env": {"PUBLIC_KEY": public},
        "ports": ["22/tcp"],
        "startSsh": true,
        "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"},
        "disk": disk,
    });
    if !data_centers.is_empty() {
        body["dataCenterIds"] = json!(data_centers);
    }
    let (status, pod) = call(reqwest::Method::POST, format!("{RUNPOD_API}/pods"), &token, Some(body)).await?;
    if status != 200 && status != 201 {
        return Err(format!("RunPod no pudo crear la máquina ({status}): {pod}"));
    }
    pod["id"].as_str().map(String::from).ok_or_else(|| "RunPod no devolvió el id de la máquina".into())
}

/// Dirección SSH de un pod en marcha: `(host, puerto)`.
async fn runpod_ssh(pod_id: &str) -> Res<Option<(String, u16)>> {
    let token = key("runpod_api_key", "RunPod")?;
    let (status, pod) = call(reqwest::Method::GET, format!("{RUNPOD_API}/pods/{pod_id}"), &token, None).await?;
    if status != 200 {
        return Err(format!("RunPod respondió {status} al consultar la máquina"));
    }
    let direct = &pod["ssh"]["direct"];
    match (direct["host"].as_str(), direct["port"].as_u64()) {
        (Some(host), Some(port)) if !host.is_empty() => Ok(Some((host.to_string(), port as u16))),
        _ => Ok(None),
    }
}

async fn runpod_delete(pod_id: &str) -> Res<bool> {
    let token = key("runpod_api_key", "RunPod")?;
    let _ = call(reqwest::Method::DELETE, format!("{RUNPOD_API}/pods/{pod_id}"), &token, None).await?;
    for _ in 0..24 {
        let (status, pod) = call(reqwest::Method::GET, format!("{RUNPOD_API}/pods/{pod_id}"), &token, None).await?;
        let state = pod["status"].as_str().unwrap_or_default().to_uppercase();
        if status == 404 || state == "TERMINATED" || state == "DELETED" {
            return Ok(true);
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    Ok(false)
}

// ---------------------------------------------------------------------------------------------- Vast.ai

pub async fn vast_offers(min_memory_gb: f64, region: &str, max_price: f64, disk: u32) -> Res<Vec<CloudGpu>> {
    let token = key("vast_api_key", "Vast.ai")?;
    let query = json!({
        "verified": {"eq": true}, "external": {"eq": false}, "rentable": {"eq": true}, "rented": {"eq": false},
        "num_gpus": {"eq": 1}, "gpu_ram": {"gte": min_memory_gb * 1000.0}, "dph_total": {"lte": max_price},
        "reliability2": {"gte": 0.97}, "inet_down": {"gte": 200}, "cuda_max_good": {"gte": 12.4},
        "order": [["dph_total", "asc"]], "type": "on-demand", "limit": 150, "allocated_storage": disk,
    });
    let (status, body) = call(reqwest::Method::POST, format!("{VAST_API}/bundles/"), &token, Some(query)).await?;
    if status != 200 {
        return Err(format!("Vast.ai respondió {status}: {body}"));
    }
    let europe: Vec<&str> = EUROPE.split(',').collect();
    let americas: Vec<&str> = NORTH_AMERICA.split(',').collect();
    let offers = body["offers"].as_array().cloned().unwrap_or_default();
    Ok(offers.iter().filter_map(|offer| {
        let location = offer["geolocation"].as_str().unwrap_or_default().to_string();
        let country = location.rsplit(',').next().unwrap_or_default().trim().to_string();
        let keep = match region {
            "europe" => europe.contains(&country.as_str()),
            "north_america" => americas.contains(&country.as_str()),
            _ => true,
        };
        if !keep {
            return None;
        }
        let name = offer["gpu_name"].as_str().unwrap_or("GPU").to_string();
        Some(CloudGpu {
            id: name.clone(),
            name,
            memory_gb: (offer["gpu_ram"].as_f64().unwrap_or(0.0) / 1024.0 * 10.0).round() / 10.0,
            price_hour: (offer["dph_total"].as_f64().unwrap_or(0.0) * 1000.0).round() / 1000.0,
            availability: "HIGH".into(),
            location: Some(location),
            reliability: offer["reliability2"].as_f64().or(offer["reliability"].as_f64()),
            cpus: offer["cpu_cores_effective"].as_f64(),
            ram_gb: offer["cpu_ram"].as_f64().map(|mb| (mb / 1024.0).round()),
            download_mbps: offer["inet_down"].as_f64(),
            offer_id: offer["id"].as_u64(),
        })
    }).take(40).collect())
}

pub async fn vast_balance() -> Res<f64> {
    let token = key("vast_api_key", "Vast.ai")?;
    let (status, body) = call(reqwest::Method::GET, format!("{VAST_API}/users/current/"), &token, None).await?;
    if status != 200 {
        return Err(format!("Vast.ai respondió {status}"));
    }
    Ok(body["credit"].as_f64().unwrap_or(0.0))
}

async fn vast_create(app: &AppHandle, id: &str, offer: u64, disk: u32, image: Option<&str>) -> Res<String> {
    let token = key("vast_api_key", "Vast.ai")?;
    let public = public_key(app).await?;
    // La clave se añade a la cuenta (vale para las máquinas nuevas); si ya estaba, Vast contesta con un error que no importa
    let _ = call(reqwest::Method::POST, format!("{VAST_API}/ssh/"), &token, Some(json!({"ssh_key": public}))).await;
    let body = json!({
        "client_id": "me", "image": image.unwrap_or(VAST_IMAGE), "disk": disk, "label": format!("kervyn-et-{id}"),
        "runtype": "ssh", "env": {}, "onstart": null,
    });
    let (status, response) = call(reqwest::Method::PUT, format!("{VAST_API}/asks/{offer}/"), &token, Some(body)).await?;
    if status != 200 || response["success"].as_bool() == Some(false) {
        return Err(format!("Vast.ai no pudo alquilar la oferta ({status}): {response}"));
    }
    response["new_contract"].as_u64().map(|v| v.to_string()).ok_or_else(|| format!("Vast.ai no devolvió el contrato: {response}"))
}

async fn vast_ssh(instance: &str) -> Res<Option<(String, u16)>> {
    let token = key("vast_api_key", "Vast.ai")?;
    let (status, body) = call(reqwest::Method::GET, format!("{VAST_API}/instances/{instance}/?owner=me"), &token, None).await?;
    if status != 200 {
        return Err(format!("Vast.ai respondió {status} al consultar la máquina"));
    }
    let row = &body["instances"];
    let running = row["actual_status"].as_str() == Some("running");
    match (running, row["ssh_host"].as_str(), row["ssh_port"].as_u64()) {
        (true, Some(host), Some(port)) => Ok(Some((host.to_string(), port as u16))),
        _ => Ok(None),
    }
}

async fn vast_delete(instance: &str) -> Res<bool> {
    let token = key("vast_api_key", "Vast.ai")?;
    let _ = call(reqwest::Method::DELETE, format!("{VAST_API}/instances/{instance}/"), &token, Some(json!({}))).await?;
    for _ in 0..24 {
        let (status, body) = call(reqwest::Method::GET, format!("{VAST_API}/instances/{instance}/?owner=me"), &token, None).await?;
        if status == 404 || body["instances"].is_null() {
            return Ok(true);
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    Ok(false)
}

// ---------------------------------------------------------------------------------------------- orquestación

/// Borra la máquina alquilada del trabajo y lo apunta. Es lo único que nunca se salta.
pub async fn delete_machine(app: &AppHandle, id: &str) -> Res<bool> {
    let meta = load_meta(app, id)?;
    let Some(cloud) = meta.cloud.clone() else { return Ok(true) };
    if cloud.deleted {
        return Ok(true);
    }
    note(app, id, "cloud", json!({"state": "deleting", "provider": cloud.provider, "machine": cloud.id}));
    let gone = match cloud.provider.as_str() {
        "runpod" => runpod_delete(&cloud.id).await?,
        _ => vast_delete(&cloud.id).await?,
    };
    if gone {
        let hours = chrono::DateTime::parse_from_rfc3339(&cloud.created).map(|t| (chrono::Utc::now() - t.with_timezone(&chrono::Utc)).num_seconds() as f64 / 3600.0).unwrap_or(0.0);
        update_meta(app, id, |m| {
            if let Some(c) = m.cloud.as_mut() {
                c.deleted = true;
            }
        })?;
        note(app, id, "cloud", json!({"state": "deleted", "provider": cloud.provider, "machine": cloud.id,
                                       "cost_usd": (hours * cloud.price_hour * 100.0).round() / 100.0}));
    } else {
        note(app, id, "cloud", json!({"state": "delete_failed", "provider": cloud.provider, "machine": cloud.id,
                                       "message": "No se pudo confirmar el borrado: revísalo en la web del proveedor"}));
    }
    Ok(gone)
}

/// Alquila, espera a SSH, entrena y borra. El borrado va siempre al final, salga bien o mal.
pub async fn run_cloud(app: AppHandle, id: String) -> Res<()> {
    let result = provision_and_train(app.clone(), id.clone()).await;
    let meta = load_meta(&app, &id)?;
    let keep = matches!(meta.target, Target::Runpod { keep: true, .. } | Target::Vast { keep: true, .. });
    if meta.cloud.as_ref().is_some_and(|c| !c.deleted) && !(keep && result.is_ok()) {
        delete_machine(&app, &id).await?;
    }
    result
}

async fn provision_and_train(app: AppHandle, id: String) -> Res<()> {
    let meta = load_meta(&app, &id)?;
    update_meta(&app, &id, |m| m.status = "provisioning".into())?;
    let (provider, machine, price, gpu, budget) = match &meta.target {
        Target::Runpod { gpu, cloud, data_centers, disk_gb, budget_usd, image, price_hour, .. } => {
            note(&app, &id, "cloud", json!({"state": "creating", "provider": "runpod", "gpu": gpu}));
            let pod = runpod_create(&app, &id, gpu, cloud, data_centers, *disk_gb, image.as_deref()).await?;
            ("runpod", pod, price_hour.unwrap_or(0.0), gpu.clone(), *budget_usd)
        }
        Target::Vast { offer_id, gpu, price_hour, disk_gb, budget_usd, image, .. } => {
            note(&app, &id, "cloud", json!({"state": "creating", "provider": "vast", "gpu": gpu}));
            let instance = vast_create(&app, &id, *offer_id, *disk_gb, image.as_deref()).await?;
            ("vast", instance, *price_hour, gpu.clone(), *budget_usd)
        }
        _ => return Err("Este trabajo no es de la nube".into()),
    };
    update_meta(&app, &id, |m| {
        m.cloud = Some(CloudMachine { provider: provider.into(), id: machine.clone(), price_hour: price, created: now(), deleted: false, gpu: gpu.clone(),
                                      ssh_host: None, ssh_port: None });
    })?;
    note(&app, &id, "cloud", json!({"state": "created", "provider": provider, "machine": machine, "price_hour": price}));
    // Esperar a que tenga dirección SSH y acepte la clave (hasta 15 minutos)
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15 * 60);
    let (host, port) = loop {
        if tokio::time::Instant::now() > deadline {
            return Err("La máquina alquilada no ha arrancado en 15 minutos; se borra".into());
        }
        if load_meta(&app, &id)?.status == "stopped" {
            return Err("Parado antes de arrancar".into());
        }
        let address = if provider == "runpod" { runpod_ssh(&machine).await? } else { vast_ssh(&machine).await? };
        if let Some((host, port)) = address {
            let ssh = Ssh::new(host.clone(), port, "root".into(), Some(key_path(&app)?), Some(job_dir(&app, &id)?.join("known_hosts")));
            if let Ok(out) = ssh.exec("echo listo").await {
                if out.stdout.contains("listo") {
                    break (host, port);
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(10)).await;
    };
    update_meta(&app, &id, |m| {
        if let Some(c) = m.cloud.as_mut() {
            c.ssh_host = Some(host.clone());
            c.ssh_port = Some(port);
        }
    })?;
    note(&app, &id, "cloud", json!({"state": "ready", "provider": provider, "machine": machine}));
    let guard = tauri::async_runtime::spawn(budget_guard(app.clone(), id.clone(), budget));
    let ssh = Ssh::new(host, port, "root".into(), Some(key_path(&app)?), Some(job_dir(&app, &id)?.join("known_hosts")));
    let result = run_remote(app.clone(), id.clone(), ssh).await;
    guard.abort();
    result
}

/// Vigila el gasto: al llegar al tope, pide la parada (el motor guarda lo hecho) y, si en 10 minutos no ha acabado,
/// el trabajo se da por terminado y la máquina se borra igualmente.
async fn budget_guard(app: AppHandle, id: String, budget: f64) {
    if budget <= 0.0 {
        return;
    }
    let mut asked = None::<tokio::time::Instant>;
    loop {
        tokio::time::sleep(Duration::from_secs(60)).await;
        let Ok(meta) = load_meta(&app, &id) else { return };
        if is_finished(&meta.status) {
            return;
        }
        let Some(cloud) = meta.cloud.as_ref() else { continue };
        let hours = chrono::DateTime::parse_from_rfc3339(&cloud.created).map(|t| (chrono::Utc::now() - t.with_timezone(&chrono::Utc)).num_seconds() as f64 / 3600.0).unwrap_or(0.0);
        let spent = hours * cloud.price_hour;
        note(&app, &id, "cost", json!({"spent_usd": (spent * 100.0).round() / 100.0, "budget_usd": budget, "price_hour": cloud.price_hour}));
        match asked {
            None if spent >= budget => {
                note(&app, &id, "log", json!({"level": "warn", "message": format!("Tope de gasto alcanzado ({budget:.2} $): se para y se guarda lo hecho")}));
                let _ = crate::remote::stop_remote(app.clone(), id.clone(), false).await;
                asked = Some(tokio::time::Instant::now());
            }
            Some(when) if when.elapsed() > Duration::from_secs(600) => {
                let _ = crate::remote::stop_remote(app.clone(), id.clone(), true).await;
                let _ = delete_machine(&app, &id).await;
                return;
            }
            _ => {}
        }
    }
}

/// Trabajos con una máquina alquilada que sigue viva (para avisar al abrir la aplicación).
pub fn live_machines(app: &AppHandle) -> Res<Vec<Value>> {
    Ok(crate::jobs::list(app)?
        .into_iter()
        .filter(|m| m.cloud.as_ref().is_some_and(|c| !c.deleted))
        .map(|m| json!({"id": m.id, "name": m.name, "status": m.status, "cloud": m.cloud}))
        .collect())
}

/// Vuelve a seguir un trabajo de la nube que quedó en marcha (con su vigilante de gasto y el borrado al final).
pub async fn reattach(app: AppHandle, id: String) -> Res<()> {
    let meta = load_meta(&app, &id)?;
    let budget = match meta.target {
        Target::Runpod { budget_usd, .. } | Target::Vast { budget_usd, .. } => budget_usd,
        _ => 0.0,
    };
    let guard = tauri::async_runtime::spawn(budget_guard(app.clone(), id.clone(), budget));
    let cloud = meta.cloud.clone().ok_or("Sin máquina")?;
    let ssh = Ssh::new(cloud.ssh_host.clone().ok_or("Sin dirección SSH")?, cloud.ssh_port.unwrap_or(22), "root".into(), Some(key_path(&app)?),
                       Some(job_dir(&app, &id)?.join("known_hosts")));
    let result = follow(app.clone(), id.clone(), ssh).await;
    guard.abort();
    let keep = matches!(meta.target, Target::Runpod { keep: true, .. } | Target::Vast { keep: true, .. });
    if !(keep && result.is_ok()) {
        delete_machine(&app, &id).await?;
    }
    result
}
