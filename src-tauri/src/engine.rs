//! El entorno de Python de esta máquina para el motor: `uv` (se instala solo si falta), un entorno propio de la
//! aplicación con la PyTorch que corresponde a la GPU (`--torch-backend=auto`) y las bibliotecas de entrenamiento.

use std::path::PathBuf;
use std::process::Stdio;

use serde::Serialize;
use serde_json::Value;
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::util::{command, engine_dir, err, sub_dir, which, Res};

#[derive(Serialize, Clone, Debug)]
pub struct EngineStatus {
    pub uv: Option<String>,
    pub env: String,
    pub ready: bool,
    pub detect: Option<Value>,
    pub message: Option<String>,
}

pub fn env_dir(app: &AppHandle) -> Res<PathBuf> {
    Ok(sub_dir(app, "python")?.join("env"))
}

pub fn python(app: &AppHandle) -> Res<PathBuf> {
    let env = env_dir(app)?;
    Ok(if cfg!(windows) { env.join("Scripts").join("python.exe") } else { env.join("bin").join("python") })
}

/// Por qué en esta máquina no se puede entrenar en local, con un código para la interfaz (`intel-mac`, `rosetta`) y el
/// texto en español. En un Mac con Intel PyTorch ya no publica versiones. `None` en todo lo demás.
pub fn local_block() -> Option<(&'static str, &'static str)> {
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        // «1»: la versión de Intel corriendo con Rosetta en un Mac con Apple Silicon
        let translated = std::process::Command::new("sysctl").args(["-in", "sysctl.proc_translated"]).output().ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        return Some(if translated.as_deref() == Some("1") {
            ("rosetta", "Has instalado la versión para Mac con Intel en un Mac con Apple Silicon: descarga la versión _aarch64.dmg.")
        } else {
            ("intel-mac", "En los Mac con procesador Intel ya no hay PyTorch actual: entrena y prueba los modelos en un servidor por SSH o en una GPU alquilada (RunPod, Vast.ai).")
        });
    }
    #[allow(unreachable_code)]
    None
}

/// El texto de `local_block`, para devolverlo como error.
pub fn local_unsupported() -> Option<String> {
    local_block().map(|(_, message)| message.to_string())
}

/// `uv`: solo la copia de la propia aplicación (uno del PATH puede ser muy viejo).
pub fn uv(app: &AppHandle) -> Res<Option<PathBuf>> {
    let own = sub_dir(app, "bin")?.join(if cfg!(windows) { "uv.exe" } else { "uv" });
    Ok(own.is_file().then_some(own))
}

/// Carpeta de los Python que uv descarga para la aplicación (no se comparte con el uv del usuario).
fn python_installs(app: &AppHandle) -> Res<PathBuf> {
    let dir = app.path().app_local_data_dir().map_err(err)?.join("python-installs");
    std::fs::create_dir_all(&dir).map_err(err)?;
    Ok(dir)
}

/// Variables de todos los pasos de uv: solo Python propio (gestionado), descargable y en la carpeta de la aplicación.
fn uv_envs(app: &AppHandle) -> Res<Vec<(&'static str, String)>> {
    Ok(vec![
        ("UV_PYTHON_PREFERENCE", "only-managed".to_string()),
        ("UV_PYTHON_DOWNLOADS", "automatic".to_string()),
        ("UV_PYTHON_INSTALL_DIR", python_installs(app)?.to_string_lossy().to_string()),
    ])
}

/// ¿Sirve el entorno? Su `home` (pyvenv.cfg) tiene que estar en la carpeta de Pythons de la aplicación y su
/// Python tiene que arrancar.
async fn env_healthy(app: &AppHandle) -> bool {
    let (Ok(env), Ok(py), Ok(installs)) = (env_dir(app), python(app), python_installs(app)) else { return false };
    let Ok(cfg) = std::fs::read_to_string(env.join("pyvenv.cfg")) else { return false };
    let home = cfg.lines().find_map(|l| {
        let (key, value) = l.split_once('=')?;
        (key.trim() == "home").then(|| PathBuf::from(value.trim()))
    });
    let Some(home) = home else { return false };
    let norm = |p: PathBuf| std::fs::canonicalize(&p).unwrap_or(p);
    if !norm(home).starts_with(norm(installs)) {
        return false;
    }
    // sin PYTHONHOME, como cuando se lanza el motor: uno del usuario haría fallar un entorno que está bien
    let mut cmd = command(&py);
    cmd.args(["-c", "import sys"]).env_remove("PYTHONHOME");
    matches!(cmd.output().await, Ok(out) if out.status.success())
}

fn emit(app: &AppHandle, stage: &str, line: &str) {
    let _ = app.emit("engine-setup", serde_json::json!({"stage": stage, "line": line}));
}

/// Ejecuta un paso de la instalación y va mandando su salida a la interfaz.
async fn step(app: &AppHandle, stage: &str, program: &std::path::Path, args: &[&str], envs: &[(&str, String)]) -> Res<()> {
    emit(app, stage, &format!("$ {} {}", program.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), args.join(" ")));
    let mut cmd = command(program);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().map_err(|e| format!("{}: {e}", program.display()))?;
    let stdout = child.stdout.take().map(BufReader::new);
    let stderr = child.stderr.take().map(BufReader::new);
    let app_out = app.clone();
    let stage_out = stage.to_string();
    let out_task = tokio::spawn(async move {
        if let Some(reader) = stdout {
            let mut lines = reader.lines();
            while let Ok(Some(line)) = lines.next_line().await {
                emit(&app_out, &stage_out, &line);
            }
        }
    });
    let app_err = app.clone();
    let stage_err = stage.to_string();
    let err_task = tokio::spawn(async move {
        let mut tail = Vec::new();
        if let Some(reader) = stderr {
            let mut lines = reader.lines();
            while let Ok(Some(line)) = lines.next_line().await {
                emit(&app_err, &stage_err, &line);
                tail.push(line);
                if tail.len() > 20 {
                    tail.remove(0);
                }
            }
        }
        tail
    });
    let status = child.wait().await.map_err(err)?;
    let _ = out_task.await;
    let tail = err_task.await.unwrap_or_default();
    if !status.success() {
        return Err(format!("Falló «{stage}»: {}", tail.join("\n")));
    }
    Ok(())
}

async fn install_uv(app: &AppHandle) -> Res<PathBuf> {
    let bin = sub_dir(app, "bin")?;
    // UV_INSTALL_DIR gana a cualquier otra variable que el usuario tenga puesta (así no pisa su propio uv);
    // UV_UNMANAGED_INSTALL deja la instalación tal cual: ni PATH ni perfil del shell del usuario
    let bin_s = bin.to_string_lossy().to_string();
    let envs = [("UV_INSTALL_DIR", bin_s.clone()), ("UV_UNMANAGED_INSTALL", bin_s)];
    if cfg!(windows) {
        let shell = which("powershell").unwrap_or_else(|| PathBuf::from("powershell.exe"));
        step(app, "uv", &shell, &["-NoProfile", "-ExecutionPolicy", "ByPass", "-Command", "irm https://astral.sh/uv/install.ps1 | iex"], &envs).await?;
    } else {
        let shell = which("sh").unwrap_or_else(|| PathBuf::from("/bin/sh"));
        let fetch = if which("curl").is_some() { "curl -LsSf https://astral.sh/uv/install.sh | sh" } else { "wget -qO- https://astral.sh/uv/install.sh | sh" };
        step(app, "uv", &shell, &["-c", fetch], &envs).await?;
    }
    uv(app)?.ok_or_else(|| "No se pudo instalar uv".to_string())
}

/// Marca de lo que el entorno tiene instalado: un hash de `requirements.txt` y de los paquetes del paso de PyTorch.
/// Si cambian en una versión nueva de la aplicación, el entorno local se actualiza solo (como hace `bootstrap.sh`
/// con el remoto).
const TORCH_PACKAGES: [&str; 2] = ["torch", "torchvision"];

fn requirements_key(app: &AppHandle) -> Res<String> {
    let bytes = std::fs::read(engine_dir(app)?.join("requirements.txt")).map_err(err)?;
    // FNV-1a de 64 bits: estable entre versiones (no depende del compilador) y de sobra para detectar un cambio
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes.iter().chain(TORCH_PACKAGES.join(" ").as_bytes()) {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(format!("{hash:016x}"))
}

fn marker_path(app: &AppHandle) -> Res<PathBuf> {
    Ok(env_dir(app)?.join(".ket-reqs"))
}

/// ¿Tiene el entorno instalado un entorno anterior a los requisitos actuales (o ninguna marca)?
pub fn outdated(app: &AppHandle) -> Res<bool> {
    if !python(app)?.is_file() {
        return Ok(false);
    }
    let stored = std::fs::read_to_string(marker_path(app)?).unwrap_or_default();
    Ok(stored.trim() != requirements_key(app)?)
}

/// Instala PyTorch (con torchvision, de la misma compilación) y las bibliotecas del motor, y apunta la marca.
async fn install_libs(app: &AppHandle, uv_path: &std::path::Path, py_s: &str) -> Res<()> {
    let envs = uv_envs(app)?;
    let mut torch_args = vec!["pip", "install", "--python", py_s];
    torch_args.extend(TORCH_PACKAGES);
    torch_args.push("--torch-backend=auto");
    step(app, "torch", uv_path, &torch_args, &envs).await?;
    let requirements = engine_dir(app)?.join("requirements.txt");
    step(app, "libs", uv_path, &["pip", "install", "--python", py_s, "-r", &requirements.to_string_lossy()], &envs).await?;
    std::fs::write(marker_path(app)?, requirements_key(app)?).map_err(err)
}

/// Un solo instalador a la vez (preparar desde Inicio y lanzar un trabajo a la vez).
static INSTALL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Prepara (o repara) el entorno: uv, Python 3.12, PyTorch para esta máquina y las bibliotecas del motor.
pub async fn setup(app: &AppHandle) -> Res<EngineStatus> {
    if let Some(message) = local_unsupported() {
        return Err(message);
    }
    let _guard = INSTALL.lock().await;
    let uv_path = match uv(app)? {
        Some(path) => path,
        None => install_uv(app).await?,
    };
    let env = env_dir(app)?;
    let env_s = env.to_string_lossy().to_string();
    let py = python(app)?;
    let py_s = py.to_string_lossy().to_string();
    if !py.is_file() {
        // --clear: si quedó una carpeta a medias (una descarga cortada), uv no la reutiliza
        step(app, "python", &uv_path, &["venv", "--clear", "--python", "3.12", &env_s], &uv_envs(app)?).await?;
    } else if !env_healthy(app).await {
        // entorno hecho con un Python del sistema (o roto): se rehace con el de la aplicación
        step(app, "python", &uv_path, &["venv", "--clear", "--python", "3.12", &env_s], &uv_envs(app)?).await?;
    }
    install_libs(app, &uv_path, &py_s).await?;
    emit(app, "done", "Entorno listo");
    drop(_guard);
    status(app).await
}

/// Pone al día un entorno ya instalado si es de una versión anterior (marca ausente o distinta): las mismas
/// instalaciones que `setup`. Sin entorno no hace nada (quien lo necesita ya avisa de que hay que prepararlo).
pub async fn ensure_current(app: &AppHandle) -> Res<()> {
    if let Some(message) = local_unsupported() {
        return Err(message);
    }
    if !outdated(app)? {
        return Ok(());
    }
    let _guard = INSTALL.lock().await;
    if !outdated(app)? {
        return Ok(()); // otro lo actualizó mientras esperábamos
    }
    let uv_path = match uv(app)? {
        Some(path) => path,
        None => install_uv(app).await?,
    };
    let py_s = python(app)?.to_string_lossy().to_string();
    if !env_healthy(app).await {
        // entorno hecho con un Python que ya no existe (o de una versión anterior): se rehace con el de la aplicación
        let env_s = env_dir(app)?.to_string_lossy().to_string();
        step(app, "python", &uv_path, &["venv", "--clear", "--python", "3.12", &env_s], &uv_envs(app)?).await?;
    }
    install_libs(app, &uv_path, &py_s).await.map_err(|e| format!("No se pudo actualizar el entorno de entrenamiento: {e}"))?;
    emit(app, "done", "Entorno actualizado");
    Ok(())
}

pub async fn status(app: &AppHandle) -> Res<EngineStatus> {
    if let Some(message) = local_unsupported() {
        let env = env_dir(app)?.to_string_lossy().to_string();
        return Ok(EngineStatus { uv: None, env, ready: false, detect: None, message: Some(message) });
    }
    let uv_path = uv(app)?;
    let env = env_dir(app)?;
    let py = python(app)?;
    let mut result = EngineStatus { uv: uv_path.map(|p| p.to_string_lossy().to_string()), env: env.to_string_lossy().to_string(),
                                    ready: false, detect: None, message: None };
    if !py.is_file() {
        result.message = Some("El entorno de Python todavía no está instalado.".into());
        return Ok(result);
    }
    match engine_json(app, &["detect"]).await {
        Ok(value) => {
            result.ready = true;
            result.detect = Some(value);
            if outdated(app).unwrap_or(false) {
                result.ready = false;
                result.message = Some("El motor necesita actualizar sus bibliotecas: pulsa «Preparar esta máquina».".into());
            }
        }
        Err(e) => {
            result.message = Some(if env_healthy(app).await {
                e
            } else {
                "El entorno de Python está roto o usa un Python que ya no existe: pulsa «Preparar esta máquina».".to_string()
            });
        }
    }
    Ok(result)
}

/// Una orden corta del motor que contesta con un JSON (detect, inspect, generate, merge).
pub async fn engine_json(app: &AppHandle, args: &[&str]) -> Res<Value> {
    if let Some(message) = local_unsupported() {
        return Err(message);
    }
    let py = python(app)?;
    if !py.is_file() {
        return Err("Instala primero el entorno de entrenamiento (Inicio → Preparar esta máquina).".into());
    }
    let mut cmd = command(&py);
    cmd.arg("-m").arg("ket").args(args).env_remove("PYTHONHOME").env("PYTHONPATH", engine_dir(app)?).env("PYTHONIOENCODING", "utf-8");
    if let Ok(Some(token)) = crate::secrets::get("hf_token") {
        cmd.env("HF_TOKEN", token);
    }
    let out = cmd.output().await.map_err(err)?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last = stdout.lines().rev().find(|l| l.trim_start().starts_with('{'));
    match (out.status.success(), last) {
        (true, Some(line)) => serde_json::from_str(line).map_err(err),
        _ => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
            Err(tail.into_iter().rev().collect::<Vec<_>>().join("\n"))
        }
    }
}
