//! Hardware de esta máquina: sistema, CPU, memoria, disco y GPU (NVIDIA con nvidia-smi, AMD con rocm-smi, Apple
//! Silicon con su memoria unificada).

use serde::Serialize;
use sysinfo::{Disks, System};

use crate::util::{run, which};

#[derive(Serialize, Clone, Debug)]
pub struct Gpu {
    pub vendor: String,
    pub name: String,
    pub memory_gb: f64,
    pub driver: Option<String>,
    pub cuda: Option<String>,
    /// Se puede entrenar con ella desde esta aplicación
    pub supported: bool,
    pub note: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct SystemInfo {
    pub os: String,
    pub arch: String,
    pub host: String,
    pub cpu: String,
    pub cpus: usize,
    pub ram_gb: f64,
    pub disk_free_gb: Option<f64>,
    pub gpus: Vec<Gpu>,
    pub ssh: bool,
    /// ¿Se puede entrenar y probar modelos en esta máquina? (no, en un Mac con Intel)
    pub local_training: bool,
    /// Por qué no, en español, cuando `local_training` es falso.
    pub local_note: Option<String>,
    /// El mismo motivo como código para la interfaz: `intel-mac` o `rosetta`.
    pub local_reason: Option<String>,
}

fn gb(bytes: u64) -> f64 {
    (bytes as f64 / 1024f64.powi(3) * 10.0).round() / 10.0
}

pub async fn detect() -> SystemInfo {
    let mut sys = System::new_all();
    sys.refresh_all();
    let cpu = sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default();
    let disks = Disks::new_with_refreshed_list();
    let disk_free_gb = disks.list().iter().map(|d| d.available_space()).max().map(gb);
    let mut gpus = nvidia().await;
    if gpus.is_empty() {
        gpus = amd().await;
    }
    if gpus.is_empty() && cfg!(target_os = "macos") && cpu.contains("Apple") {
        let memory = gb(sys.total_memory());
        gpus.push(Gpu {
            vendor: "Apple".into(),
            name: format!("{cpu} (Metal)"),
            memory_gb: (memory * 0.7 * 10.0).round() / 10.0,
            driver: None,
            cuda: None,
            supported: true,
            note: Some("Memoria unificada: se usa hasta un 70 % para entrenar. Sin QLoRA.".into()),
        });
    }
    let block = crate::engine::local_block();
    SystemInfo {
        os: System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_string()),
        arch: std::env::consts::ARCH.to_string(),
        host: System::host_name().unwrap_or_default(),
        cpu,
        cpus: sys.cpus().len(),
        ram_gb: gb(sys.total_memory()),
        disk_free_gb,
        gpus,
        ssh: which("ssh").is_some(),
        local_training: block.is_none(),
        local_note: block.map(|(_, message)| message.to_string()),
        local_reason: block.map(|(code, _)| code.to_string()),
    }
}

fn nvidia_smi() -> Option<std::path::PathBuf> {
    if let Some(found) = which("nvidia-smi") {
        return Some(found);
    }
    let candidates = [
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        "/usr/bin/nvidia-smi",
        "/usr/local/bin/nvidia-smi",
    ];
    candidates.iter().map(std::path::PathBuf::from).find(|p| p.is_file())
}

/// Las GPU NVIDIA de una salida de `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`
/// (también sirve para la de un servidor remoto).
pub fn parse_nvidia(csv: &str, cuda: Option<String>) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
            if parts.len() < 2 || parts[0].is_empty() {
                return None;
            }
            let memory_gb = parts[1].parse::<f64>().map(|mib| (mib / 1024.0 * 10.0).round() / 10.0).unwrap_or(0.0);
            Some(Gpu {
                vendor: "NVIDIA".into(),
                name: parts[0].to_string(),
                memory_gb,
                driver: parts.get(2).map(|d| d.to_string()),
                cuda: cuda.clone(),
                supported: true,
                note: None,
            })
        })
        .collect()
}

pub fn parse_cuda_version(text: &str) -> Option<String> {
    let index = text.find("CUDA Version:")?;
    text[index + 13..].split_whitespace().next().map(|v| v.trim_matches('|').to_string())
}

async fn nvidia() -> Vec<Gpu> {
    let Some(smi) = nvidia_smi() else { return vec![] };
    let Ok(out) = run(&smi, &["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]).await else {
        return vec![];
    };
    if out.code != 0 {
        return vec![];
    }
    let cuda = run(&smi, &[]).await.ok().and_then(|o| parse_cuda_version(&o.stdout));
    parse_nvidia(&out.stdout, cuda)
}

async fn amd() -> Vec<Gpu> {
    let Some(smi) = which("rocm-smi") else { return vec![] };
    let Ok(out) = run(&smi, &["--showproductname", "--showmeminfo", "vram", "--json"]).await else { return vec![] };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&out.stdout) else { return vec![] };
    let mut gpus = vec![];
    if let Some(map) = value.as_object() {
        for card in map.values() {
            let name = card.get("Card series").or_else(|| card.get("Card SKU")).and_then(|v| v.as_str()).unwrap_or("AMD GPU");
            let bytes = card.get("VRAM Total Memory (B)").and_then(|v| v.as_str()).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            gpus.push(Gpu {
                vendor: "AMD".into(),
                name: name.to_string(),
                memory_gb: gb(bytes),
                driver: None,
                cuda: None,
                supported: cfg!(target_os = "linux"),
                note: Some("ROCm: LoRA y entrenamiento completo; QLoRA puede no estar disponible.".into()),
            });
        }
    }
    gpus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_lines_become_gpus() {
        let gpus = parse_nvidia("NVIDIA GeForce RTX 4090, 24564, 560.94\nNVIDIA A100-SXM4-80GB, 81920, 550.54\n", Some("12.6".into()));
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert!((gpus[0].memory_gb - 24.0).abs() < 0.1);
        assert_eq!(gpus[1].driver.as_deref(), Some("550.54"));
        assert_eq!(parse_cuda_version("| NVIDIA-SMI 560.94   Driver Version: 560.94   CUDA Version: 12.6     |"), Some("12.6".into()));
    }
}
