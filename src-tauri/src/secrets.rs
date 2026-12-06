//! Claves (Hugging Face, RunPod, Vast.ai, GitHub y GitLab) en el llavero del sistema: Administrador de credenciales en
//! Windows, Llavero en macOS, Secret Service en Linux. Nunca en ficheros de la aplicación ni de vuelta enteras a la
//! interfaz.

use crate::util::{err, Res};

const SERVICE: &str = "ai.kervyn.easytraining";
pub const NAMES: [&str; 5] = ["hf_token", "runpod_api_key", "vast_api_key", "github_token", "gitlab_token"];

fn entry(name: &str) -> Res<keyring::Entry> {
    if !NAMES.contains(&name) {
        return Err(format!("Clave desconocida: {name}"));
    }
    keyring::Entry::new(SERVICE, name).map_err(err)
}

pub fn get(name: &str) -> Res<Option<String>> {
    match entry(name)?.get_password() {
        Ok(value) if !value.is_empty() => Ok(Some(value)),
        Ok(_) | Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(format!("No se pudo leer la clave del llavero: {e}")),
    }
}

pub fn set(name: &str, value: &str) -> Res<()> {
    let value = value.trim();
    if value.is_empty() {
        return delete(name);
    }
    entry(name)?.set_password(value).map_err(|e| format!("No se pudo guardar la clave en el llavero: {e}"))
}

pub fn delete(name: &str) -> Res<()> {
    match entry(name)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(err(e)),
    }
}

/// Lo que la interfaz puede enseñar de una clave: el principio y el final.
pub fn masked(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    if chars.len() <= 10 {
        return "•".repeat(chars.len());
    }
    format!("{}…{}", chars[..4].iter().collect::<String>(), chars[chars.len() - 4..].iter().collect::<String>())
}

#[cfg(test)]
mod tests {
    #[test]
    fn keys_are_shown_masked() {
        assert_eq!(super::masked("hf_abcdefghijklmnop"), "hf_a…mnop");
        assert_eq!(super::masked("corta"), "•••••");
    }
}
