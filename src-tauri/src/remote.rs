//! Trabajos en un servidor Linux con GPU por SSH (también las máquinas alquiladas). Se usan `ssh` y `scp` del sistema
//! (vienen con Windows 10+, macOS y Linux): valen la configuración, las claves y el agente que ya tengas.
//!
//! El trabajo se sube a `~/kervyn-easy-training/jobs/<id>/` y corre desconectado de la sesión (`setsid nohup`): si se
//! corta la conexión o se cierra la aplicación, sigue, y la aplicación se vuelve a enganchar a sus eventos.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::Serialize;
use serde_json::{json, Value};
use tauri::AppHandle;
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::jobs::{job_dir, load_meta, note, record, remote_job, update_meta, Target};
use crate::system::{parse_cuda_version, parse_nvidia, Gpu};
use crate::util::{command, engine_dir, err, read_json, run, Output, Res};

#[derive(Clone, Debug)]
pub struct Ssh {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub key: Option<PathBuf>,
    /// Fichero de claves de host propio (máquinas alquiladas: cada alquiler trae una clave de host nueva)
    pub known_hosts: Option<PathBuf>,
}

pub fn remote_dir(id: &str) -> String {
    format!("kervyn-easy-training/jobs/{id}")
}

impl Ssh {
    pub fn new(host: String, port: u16, user: String, key: Option<PathBuf>, known_hosts: Option<PathBuf>) -> Self {
        Ssh { host, port, user, key, known_hosts }
    }

    fn options(&self, scp: bool) -> Vec<String> {
        let mut args: Vec<String> = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                                     "-o", "StrictHostKeyChecking=accept-new"].iter().map(|s| s.to_string()).collect();
        if let Some(file) = &self.known_hosts {
            args.push("-o".into());
            args.push(format!("UserKnownHostsFile={}", file.display()));
        }
        if let Some(key) = &self.key {
            args.push("-i".into());
            args.push(key.display().to_string());
            args.push("-o".into());
            args.push("IdentitiesOnly=yes".into());
        }
        args.push(if scp { "-P".into() } else { "-p".into() });
        args.push(self.port.to_string());
        args
    }

    fn dest(&self) -> String {
        format!("{}@{}", self.user, self.host)
    }

    pub async fn exec(&self, remote_command: &str) -> Res<Output> {
        let mut args = self.options(false);
        args.push(self.dest());
        args.push(remote_command.to_string());
        let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        run("ssh", &refs).await
    }

    pub async fn upload(&self, sources: &[&Path], remote: &str) -> Res<()> {
        let mut args = self.options(true);
        args.push("-r".into());
        args.push("-q".into());
        for source in sources {
            args.push(source.display().to_string());
        }
        args.push(format!("{}:{}", self.dest(), remote));
        let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let out = run("scp", &refs).await?;
        if out.code != 0 {
            return Err(format!("No se pudo subir al servidor: {}", out.stderr.trim()));
        }
        Ok(())
    }

    pub async fn download(&self, remote: &str, local: &Path) -> Res<()> {
        let mut args = self.options(true);
        args.push("-r".into());
        args.push("-q".into());
        args.push(format!("{}:{}", self.dest(), remote));
        args.push(local.display().to_string());
        let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let out = run("scp", &refs).await?;
        if out.code != 0 {
            return Err(format!("No se pudo descargar del servidor: {}", out.stderr.trim()));
        }
        Ok(())
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct RemoteInfo {
    pub ok: bool,
    pub message: String,
    pub gpus: Vec<Gpu>,
    pub os: Option<String>,
    pub python: Option<String>,
    pub disk: Option<String>,
}

/// Prueba la conexión y mira qué GPU tiene el servidor.
pub async fn probe(ssh: &Ssh) -> RemoteInfo {
    let script = "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null; echo '@@'; \
                  nvidia-smi 2>/dev/null | head -n 5; echo '@@'; uname -sr; echo '@@'; (python3 --version 2>&1 || echo -); echo '@@'; \
                  df -h ~ 2>/dev/null | tail -n 1";
    match ssh.exec(script).await {
        Ok(out) if out.code == 0 || out.stdout.contains("@@") => {
            let parts: Vec<&str> = out.stdout.split("@@").map(|p| p.trim()).collect();
            let gpus = parse_nvidia(parts.first().copied().unwrap_or(""), parse_cuda_version(parts.get(1).copied().unwrap_or("")));
            let message = if gpus.is_empty() { "Conectado, pero no veo GPU NVIDIA (nvidia-smi)".to_string() } else { "Conectado".to_string() };
            RemoteInfo { ok: true, message, gpus, os: parts.get(2).map(|s| s.to_string()), python: parts.get(3).map(|s| s.to_string()),
                         disk: parts.get(4).map(|s| s.to_string()) }
        }
        Ok(out) => RemoteInfo { ok: false, message: friendly_ssh_error(&out.stderr), gpus: vec![], os: None, python: None, disk: None },
        Err(e) => RemoteInfo { ok: false, message: e, gpus: vec![], os: None, python: None, disk: None },
    }
}

pub fn friendly_ssh_error(stderr: &str) -> String {
    let text = stderr.trim();
    let lower = text.to_lowercase();
    let hint = if lower.contains("permission denied") {
        "El servidor no acepta la clave: revisa el usuario y la clave privada (o añade tu clave pública a ~/.ssh/authorized_keys del servidor)."
    } else if lower.contains("could not resolve") {
        "No encuentro ese nombre de servidor."
    } else if lower.contains("connection refused") {
        "El servidor rechaza la conexión en ese puerto."
    } else if lower.contains("timed out") {
        "El servidor no contesta (¿apagado, cortafuegos o puerto equivocado?)."
    } else if lower.contains("host key verification failed") || lower.contains("remote host identification has changed") {
        "La clave del servidor ha cambiado respecto a la que conocías: revisa ~/.ssh/known_hosts."
    } else {
        ""
    };
    if hint.is_empty() { text.to_string() } else { format!("{hint}\n{text}") }
}

fn ssh_for(app: &AppHandle, id: &str) -> Res<Ssh> {
    let meta = load_meta(app, id)?;
    match (&meta.target, &meta.cloud) {
        (Target::Ssh { host, port, user, key }, _) => Ok(Ssh::new(host.clone(), *port, user.clone(), key.as_ref().map(PathBuf::from), None)),
        (_, Some(cloud)) => {
            let host = cloud.ssh_host.clone().ok_or("La máquina alquilada todavía no tiene dirección SSH")?;
            Ok(Ssh::new(host, cloud.ssh_port.unwrap_or(22), "root".into(), Some(crate::cloud::key_path(app)?),
                        Some(job_dir(app, id)?.join("known_hosts"))))
        }
        _ => Err("Este trabajo no corre en un servidor".into()),
    }
}

/// Sube el trabajo, lo lanza, sigue sus eventos y, al terminar, baja el resultado.
pub async fn run_remote(app: AppHandle, id: String, ssh: Ssh) -> Res<()> {
    let dir = job_dir(&app, &id)?;
    let remote = remote_dir(&id);
    note(&app, &id, "stage", json!({"stage": "uploading", "detail": format!("{}@{}", ssh.user, ssh.host)}));
    let job = read_json(&dir.join("job.json"))?;
    let plan = crate::jobs::uploads(&job);
    // las carpetas de destino (`data/parts/2`…) tienen que existir antes de copiar
    let mut folders = String::new();
    for upload in plan.iter().filter(|u| !u.dir.is_empty()) {
        folders.push_str(&format!(" {remote}/data/{}", upload.dir));
    }
    let made = ssh.exec(&format!("mkdir -p {remote}/engine {remote}/data/eval {remote}/output{folders} && echo ok")).await?;
    if made.code != 0 {
        return Err(friendly_ssh_error(&made.stderr));
    }
    let engine = engine_dir(&app)?;
    let ket = engine.join("ket");
    let requirements = engine.join("requirements.txt");
    let bootstrap = engine.join("bootstrap.sh");
    ssh.upload(&[ket.as_path(), requirements.as_path(), bootstrap.as_path()], &format!("{remote}/engine/")).await?;
    let staged = dir.join("job.remote.json");
    std::fs::write(&staged, serde_json::to_string_pretty(&remote_job(&job)).map_err(err)?).map_err(err)?;
    ssh.upload(&[staged.as_path()], &format!("{remote}/job.json")).await?;
    let mut sent: Vec<PathBuf> = vec![];
    for upload in plan {
        if sent.contains(&upload.local) {
            continue; // entrenamiento y evaluación en la misma carpeta (OCR): se sube una vez
        }
        note(&app, &id, "log", json!({"level": "info", "message": format!("Subiendo {}", upload.local.display())}));
        let target = if upload.dir.is_empty() { format!("{remote}/data/") } else { format!("{remote}/data/{}/", upload.dir) };
        ssh.upload(&[upload.local.as_path()], &target).await?;
        sent.push(upload.local);
    }
    if let Ok(Some(token)) = crate::secrets::get("hf_token") {
        let secret = dir.join("secrets.env");
        std::fs::write(&secret, format!("HF_TOKEN={token}\n")).map_err(err)?;
        let sent = ssh.upload(&[secret.as_path()], &format!("{remote}/secrets.env")).await;
        let _ = std::fs::remove_file(&secret);
        sent?;
        let _ = ssh.exec(&format!("chmod 600 {remote}/secrets.env")).await;
    }
    let launched = ssh.exec(&format!("cd {remote} && rm -f exit_code output/STOP && (setsid nohup bash engine/bootstrap.sh . > run.log 2>&1 < /dev/null &) && echo lanzado")).await?;
    if !launched.stdout.contains("lanzado") {
        return Err(format!("No se pudo lanzar el trabajo: {}", launched.stderr.trim()));
    }
    update_meta(&app, &id, |m| {
        m.remote_dir = Some(remote.clone());
        m.status = "running".into();
    })?;
    follow(app, id, ssh).await
}

/// Sigue `events.jsonl` del servidor (`tail -F`) y se vuelve a enganchar si se corta. Al acabar, baja el resultado.
pub async fn follow(app: AppHandle, id: String, ssh: Ssh) -> Res<()> {
    let remote = remote_dir(&id);
    let mut seen = crate::jobs::read_events(&app, &id, 0)?.iter().filter(|e| e["origin"].as_str() != Some("app")).count();
    let mut failures = 0;
    loop {
        let mut args = ssh.options(false);
        args.push(ssh.dest());
        args.push(format!("cd {remote} && touch events.jsonl && tail -n +{} -F events.jsonl", seen + 1));
        let mut child = command("ssh").args(&args).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(err)?;
        let stdout = child.stdout.take().ok_or("sin salida")?;
        let mut lines = BufReader::new(stdout).lines();
        let mut terminal = None;
        while let Ok(Some(line)) = lines.next_line().await {
            if line.trim().is_empty() {
                continue;
            }
            seen += 1;
            failures = 0;
            if let Some(event) = record(&app, &id, &line) {
                if let Some(kind) = event["type"].as_str().filter(|k| matches!(*k, "done" | "error" | "stopped")) {
                    terminal = Some(kind.to_string());
                    break;
                }
            }
        }
        let _ = child.kill().await;
        if let Some(kind) = terminal {
            if kind == "done" || kind == "stopped" {
                download_output(&app, &id, &ssh).await?;
            }
            return Ok(());
        }
        // Se cortó la conexión o el trabajo acabó sin decirlo: ¿sigue vivo?
        let state = ssh.exec(&format!("cd {remote} && cat exit_code 2>/dev/null; echo '@@'; kill -0 $(cat pid 2>/dev/null) 2>/dev/null && echo vivo; echo '@@'; tail -n 15 run.log 2>/dev/null")).await;
        match state {
            Ok(out) if out.stdout.contains("@@") => {
                let parts: Vec<&str> = out.stdout.split("@@").collect();
                let exit_code = parts[0].trim();
                let alive = parts.get(1).is_some_and(|p| p.contains("vivo"));
                if !alive && !exit_code.is_empty() {
                    // Puede que queden eventos sin leer: una pasada más antes de dar el trabajo por perdido
                    let rest = ssh.exec(&format!("cd {remote} && tail -n +{} events.jsonl", seen + 1)).await?;
                    for line in rest.stdout.lines().filter(|l| !l.trim().is_empty()) {
                        if let Some(event) = record(&app, &id, line) {
                            if matches!(event["type"].as_str(), Some("done" | "stopped")) {
                                download_output(&app, &id, &ssh).await?;
                                return Ok(());
                            }
                            if event["type"].as_str() == Some("error") {
                                return Ok(());
                            }
                        }
                    }
                    let log = parts.get(2).map(|p| p.trim()).unwrap_or_default();
                    return Err(format!("El trabajo terminó (código {exit_code}) sin avisar.\n{log}"));
                }
                if !alive && exit_code.is_empty() && seen == 0 {
                    failures += 1;
                    if failures > 30 {
                        let log = parts.get(2).map(|p| p.trim()).unwrap_or_default();
                        return Err(format!("El trabajo no arranca en el servidor.\n{log}"));
                    }
                }
            }
            _ => {
                failures += 1;
                if failures == 3 {
                    note(&app, &id, "log", json!({"level": "warn", "message": "Se ha perdido la conexión con el servidor; reintentando…", "origin": "app"}));
                }
                if failures > 120 {
                    return Err("No hay conexión con el servidor desde hace más de una hora".into());
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_secs(if failures > 3 { 30 } else { 5 })).await;
    }
}

/// Baja el resultado (adaptador o modelo, y el unido si lo hay) a la carpeta del trabajo.
pub async fn download_output(app: &AppHandle, id: &str, ssh: &Ssh) -> Res<()> {
    let remote = remote_dir(id);
    let local = job_dir(app, id)?.join("output");
    std::fs::create_dir_all(&local).map_err(err)?;
    note(app, id, "stage", json!({"stage": "downloading", "detail": "Bajando el resultado", "origin": "app"}));
    let listing = ssh.exec(&format!("cd {remote}/output && ls -d adapter model merged summary.json 2>/dev/null")).await?;
    for name in listing.stdout.split_whitespace() {
        ssh.download(&format!("{remote}/output/{name}"), &local).await?;
    }
    update_meta(app, id, |m| m.downloaded = true)?;
    note(app, id, "log", json!({"level": "info", "message": format!("Resultado en {}", local.display()), "origin": "app"}));
    Ok(())
}

pub async fn stop_remote(app: AppHandle, id: String, force: bool) -> Res<()> {
    let ssh = ssh_for(&app, &id)?;
    let remote = remote_dir(&id);
    let command = if force {
        format!("cd {remote} && touch output/STOP && kill -- -$(cat pid) 2>/dev/null; echo ok")
    } else {
        format!("cd {remote} && touch output/STOP && echo ok")
    };
    let out = ssh.exec(&command).await?;
    if out.code != 0 {
        return Err(friendly_ssh_error(&out.stderr));
    }
    if force {
        note(&app, &id, "stopped", json!({"message": "Parado a la fuerza", "origin": "app"}));
    }
    Ok(())
}

/// Vuelve a seguir un trabajo remoto (al abrir la aplicación, si quedó uno en marcha).
pub async fn reattach(app: AppHandle, id: String) -> Res<()> {
    let ssh = ssh_for(&app, &id)?;
    follow(app, id, ssh).await
}

pub fn value_of(info: &RemoteInfo) -> Value {
    serde_json::to_value(info).unwrap_or(Value::Null)
}
