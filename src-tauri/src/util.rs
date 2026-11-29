//! Utilidades: procesos sin ventana de consola, carpetas de la aplicación y errores como texto.

use std::ffi::OsStr;
use std::path::PathBuf;

use tauri::{AppHandle, Manager};
use tokio::process::Command;

pub type Res<T> = Result<T, String>;

pub fn err<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// Un proceso hijo que en Windows no abre una ventana de consola.
pub fn command<S: AsRef<OsStr>>(program: S) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

pub struct Output {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Ejecuta y espera; un programa que no existe es un error con su nombre.
pub async fn run<S: AsRef<OsStr>>(program: S, args: &[&str]) -> Res<Output> {
    let name = program.as_ref().to_string_lossy().to_string();
    let out = command(program)
        .args(args)
        .output()
        .await
        .map_err(|e| format!("{name}: {e}"))?;
    Ok(Output {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).to_string(),
        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
    })
}

pub fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Carpeta de datos de la aplicación (trabajos, entorno de Python, claves SSH de la nube).
pub fn data_dir(app: &AppHandle) -> Res<PathBuf> {
    let dir = app.path().app_data_dir().map_err(err)?;
    std::fs::create_dir_all(&dir).map_err(err)?;
    Ok(dir)
}

pub fn sub_dir(app: &AppHandle, name: &str) -> Res<PathBuf> {
    let dir = data_dir(app)?.join(name);
    std::fs::create_dir_all(&dir).map_err(err)?;
    Ok(dir)
}

/// El motor de Python que va dentro de la aplicación (o el de `KET_ENGINE_DIR`, para desarrollar).
pub fn engine_dir(app: &AppHandle) -> Res<PathBuf> {
    if let Ok(dir) = std::env::var("KET_ENGINE_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let bundled = app.path().resource_dir().map_err(err)?.join("engine");
    if bundled.join("ket").exists() {
        return Ok(bundled);
    }
    // `tauri dev`: el motor está al lado de src-tauri
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("engine");
    if dev.join("ket").exists() {
        return Ok(dev);
    }
    Err("No encuentro el motor de entrenamiento (carpeta engine)".into())
}

/// Busca un programa en el PATH (con `.exe` en Windows).
pub fn which(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) && !name.ends_with(".exe") { format!("{name}.exe") } else { name.to_string() };
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|dir| dir.join(&exe)).find(|candidate| candidate.is_file())
}

pub fn read_json(path: &std::path::Path) -> Res<serde_json::Value> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn write_json(path: &std::path::Path, value: &serde_json::Value) -> Res<()> {
    let text = serde_json::to_string_pretty(value).map_err(err)?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).map_err(err)?;
    std::fs::rename(&tmp, path).map_err(err)
}
