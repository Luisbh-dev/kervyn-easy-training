//! Entornos guardados: servidores con GPU a los que se entra por SSH (nombre, dirección, usuario, ruta de la clave y lo
//! que se vio en la última prueba de conexión). Van en `environments.json`, en la carpeta de datos de la aplicación.
//! Nunca se guarda una clave privada: solo su ruta. Esta máquina, RunPod y Vast.ai no se guardan aquí: se detectan
//! (hardware, claves en el llavero) cada vez.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::AppHandle;

use crate::remote;
use crate::util::{data_dir, err, now, read_json, write_json, Res};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SshEnv {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_user")]
    pub user: String,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    /// Lo que devolvió la última prueba (GPU, sistema, Python, disco).
    #[serde(default)]
    pub probe: Option<Value>,
    #[serde(default)]
    pub checked: Option<String>,
    #[serde(default)]
    pub created: Option<String>,
}

fn default_port() -> u16 {
    22
}

fn default_user() -> String {
    "root".into()
}

fn path(app: &AppHandle) -> Res<PathBuf> {
    Ok(data_dir(app)?.join("environments.json"))
}

pub fn list(app: &AppHandle) -> Res<Vec<SshEnv>> {
    let file = path(app)?;
    if !file.exists() {
        return Ok(vec![]);
    }
    parse(&read_json(&file)?)
}

fn parse(value: &Value) -> Res<Vec<SshEnv>> {
    let items = value.get("ssh").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    // una entrada estropeada no tumba la lista
    Ok(items.into_iter().filter_map(|item| serde_json::from_value(item).ok()).collect())
}

fn store(app: &AppHandle, items: &[SshEnv]) -> Res<()> {
    write_json(&path(app)?, &json!({"version": 1, "ssh": items}))
}

/// Comprueba y limpia un servidor antes de guardarlo: dirección y usuario sin espacios ni caracteres de opciones.
pub fn clean(mut env: SshEnv) -> Res<SshEnv> {
    env.host = env.host.trim().to_string();
    env.user = env.user.trim().to_string();
    env.name = env.name.trim().to_string();
    env.key = env.key.map(|k| k.trim().to_string()).filter(|k| !k.is_empty());
    let bad = |s: &str| s.is_empty() || s.starts_with('-') || s.chars().any(|c| c.is_whitespace() || c == '@' || c == '/' || c == '\\');
    if bad(&env.host) {
        return Err("La dirección del servidor no es válida".into());
    }
    if bad(&env.user) {
        return Err("El usuario no es válido".into());
    }
    if env.port == 0 {
        return Err("El puerto no es válido".into());
    }
    if env.name.is_empty() {
        env.name = env.host.clone();
    }
    Ok(env)
}

pub fn save(app: &AppHandle, env: SshEnv) -> Res<SshEnv> {
    let mut env = clean(env)?;
    let mut all = list(app)?;
    match all.iter_mut().find(|item| !env.id.is_empty() && item.id == env.id) {
        Some(existing) => {
            env.created = existing.created.clone().or_else(|| Some(now()));
            // si cambia la dirección, la última prueba ya no vale
            if (existing.host.as_str(), existing.port, existing.user.as_str()) != (env.host.as_str(), env.port, env.user.as_str()) && env.checked == existing.checked {
                env.probe = None;
                env.checked = None;
            }
            *existing = env.clone();
        }
        None => {
            env.id = format!("ssh-{}", chrono::Utc::now().format("%Y%m%d%H%M%S%3f"));
            env.created = Some(now());
            all.push(env.clone());
        }
    }
    store(app, &all)?;
    Ok(env)
}

pub fn delete(app: &AppHandle, id: &str) -> Res<()> {
    let mut all = list(app)?;
    all.retain(|item| item.id != id);
    store(app, &all)
}

/// Prueba la conexión de un servidor guardado y apunta lo que se ve (GPU, sistema…).
pub async fn check(app: &AppHandle, id: &str) -> Res<SshEnv> {
    let env = list(app)?.into_iter().find(|item| item.id == id).ok_or_else(|| format!("No existe el entorno {id}"))?;
    let ssh = remote::Ssh::new(env.host.clone(), env.port, env.user.clone(), env.key.clone().map(PathBuf::from), None);
    let info = remote::probe(&ssh).await;
    // se vuelve a leer: mientras se probaba pudo cambiar la lista
    let mut all = list(app)?;
    let item = all.iter_mut().find(|item| item.id == id).ok_or_else(|| format!("No existe el entorno {id}"))?;
    item.probe = Some(remote::value_of(&info));
    item.checked = Some(now());
    let out = item.clone();
    store(app, &all).map_err(err)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(host: &str, user: &str) -> SshEnv {
        SshEnv { id: String::new(), name: String::new(), host: host.into(), port: 22, user: user.into(), key: Some("  ".into()), notes: None,
                 probe: None, checked: None, created: None }
    }

    #[test]
    fn servers_are_cleaned_and_bad_ones_refused() {
        let ok = clean(env(" gpu.example.com ", "ubuntu")).unwrap();
        assert_eq!(ok.host, "gpu.example.com");
        assert_eq!(ok.name, "gpu.example.com");
        assert_eq!(ok.key, None);
        assert!(clean(env("-oProxyCommand=x", "root")).is_err());
        assert!(clean(env("gpu host", "root")).is_err());
        assert!(clean(env("gpu", "ro ot")).is_err());
        assert!(clean(env("user@gpu", "root")).is_err());
    }

    #[test]
    fn a_broken_entry_does_not_hide_the_others() {
        let value = json!({"version": 1, "ssh": [{"host": "a.example", "user": "root"}, {"nombre": "roto"}, {"id": "x", "host": "b.example"}]});
        let items = parse(&value).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].user, "root");
        assert_eq!(items[1].port, 22);
    }
}
