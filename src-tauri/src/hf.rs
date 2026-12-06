//! Hugging Face: buscar modelos (los de Kervyn primero), la ficha de uno (parámetros, licencia, acceso) y una vista
//! previa de un conjunto de datos del Hub.

use serde::Serialize;
use serde_json::Value;

use crate::util::{err, Res};

const API: &str = "https://huggingface.co/api";
pub const KERVYN_ORG: &str = "Kervyn-AI";

#[derive(Serialize, Clone, Debug)]
pub struct ModelSummary {
    pub id: String,
    pub author: String,
    pub pipeline: Option<String>,
    pub library: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub params: Option<u64>,
    pub license: Option<String>,
    pub gated: bool,
    pub private: bool,
    pub updated: Option<String>,
    pub kervyn: bool,
    /// Tareas de ajuste que tienen sentido para este modelo (sft, cpt, embeddings, reranker, classification)
    pub tasks: Vec<String>,
}

fn client(token: Option<&str>) -> Res<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(token) = token {
        let value = format!("Bearer {token}").parse().map_err(err)?;
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    reqwest::Client::builder()
        .user_agent("kervyn-easy-training/0.1")
        .default_headers(headers)
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(err)
}

pub fn tasks_for(pipeline: Option<&str>, library: Option<&str>, tags: &[String]) -> Vec<String> {
    let has = |t: &str| tags.iter().any(|tag| tag == t);
    let list: &[&str] = match pipeline {
        Some("text-generation") | Some("text2text-generation") | Some("conversational") => &["sft", "cpt"],
        // los OCR de ahora son modelos de imagen y texto (olmOCR, PaddleOCR-VL…): con la etiqueta «ocr», OCR primero
        Some("image-to-text") => &["ocr"],
        Some("image-text-to-text") if has("ocr") => &["ocr", "sft"],
        Some("image-text-to-text") => &["sft", "ocr"],
        Some("sentence-similarity") | Some("feature-extraction") => &["embeddings"],
        Some("text-ranking") => &["reranker"],
        Some("text-classification") | Some("zero-shot-classification") => &["classification", "reranker"],
        Some("fill-mask") => &["classification", "embeddings", "reranker"],
        _ if library == Some("sentence-transformers") || has("sentence-transformers") => &["embeddings"],
        _ if library == Some("transformers") || library == Some("peft") => &["sft", "cpt", "classification"],
        _ => &[],
    };
    list.iter().map(|s| s.to_string()).collect()
}

fn summary(value: &Value) -> ModelSummary {
    let id = value["id"].as_str().or_else(|| value["modelId"].as_str()).unwrap_or_default().to_string();
    let tags: Vec<String> = value["tags"].as_array().map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect()).unwrap_or_default();
    let license = tags.iter().find_map(|t| t.strip_prefix("license:").map(String::from))
        .or_else(|| value["cardData"]["license"].as_str().map(String::from));
    let pipeline = value["pipeline_tag"].as_str().map(String::from);
    let library = value["library_name"].as_str().map(String::from);
    let author = id.split('/').next().unwrap_or_default().to_string();
    ModelSummary {
        tasks: tasks_for(pipeline.as_deref(), library.as_deref(), &tags),
        kervyn: author == KERVYN_ORG,
        author,
        downloads: value["downloads"].as_u64().unwrap_or(0),
        likes: value["likes"].as_u64().unwrap_or(0),
        params: value["safetensors"]["total"].as_u64(),
        gated: matches!(&value["gated"], Value::String(_)) || value["gated"].as_bool().unwrap_or(false),
        private: value["private"].as_bool().unwrap_or(false),
        updated: value["lastModified"].as_str().map(String::from),
        license,
        pipeline,
        library,
        id,
    }
}

const EXPAND: &str = "expand[]=downloads&expand[]=likes&expand[]=pipeline_tag&expand[]=library_name&expand[]=safetensors\
&expand[]=gated&expand[]=private&expand[]=lastModified&expand[]=tags";

/// Búsqueda en el Hub. `task` filtra por la tarea de ajuste; sin texto, los más descargados.
pub async fn search(query: &str, task: Option<&str>, limit: u32, token: Option<&str>) -> Res<Vec<ModelSummary>> {
    let mut url = format!("{API}/models?sort=downloads&direction=-1&limit={limit}&{EXPAND}");
    if !query.trim().is_empty() {
        url.push_str(&format!("&search={}", urlencode(query.trim())));
    }
    match task {
        Some("sft") | Some("cpt") => url.push_str("&pipeline_tag=text-generation"),
        Some("embeddings") => url.push_str("&pipeline_tag=sentence-similarity"),
        Some("reranker") => url.push_str("&pipeline_tag=text-ranking"),
        Some("classification") => url.push_str("&pipeline_tag=text-classification"),
        // sin texto, los OCR más usados (etiqueta «ocr»); buscando, cualquiera: TrOCR y otros no llevan la etiqueta
        Some("ocr") if query.trim().is_empty() => url.push_str("&filter=ocr"),
        _ => {}
    }
    let list: Value = client(token)?.get(&url).send().await.map_err(err)?.error_for_status().map_err(err)?.json().await.map_err(err)?;
    Ok(list.as_array().map(|a| a.iter().map(summary).collect()).unwrap_or_default())
}

/// Los modelos publicados por Kervyn, primero en la lista de modelos de la aplicación.
pub async fn kervyn(token: Option<&str>) -> Res<Vec<ModelSummary>> {
    let url = format!("{API}/models?author={KERVYN_ORG}&sort=downloads&direction=-1&limit=50&{EXPAND}");
    let list: Value = client(token)?.get(&url).send().await.map_err(err)?.error_for_status().map_err(err)?.json().await.map_err(err)?;
    let mut models: Vec<ModelSummary> = list.as_array().map(|a| a.iter().map(summary).collect()).unwrap_or_default();
    models.retain(|m| !m.tasks.is_empty() || m.pipeline.is_some());
    Ok(models)
}

#[derive(Serialize, Clone, Debug)]
pub struct ModelDetail {
    #[serde(flatten)]
    pub summary: ModelSummary,
    pub architectures: Vec<String>,
    pub model_type: Option<String>,
    pub has_chat_template: bool,
    pub size_gb: Option<f64>,
    pub card_excerpt: Option<String>,
}

pub async fn detail(id: &str, token: Option<&str>) -> Res<ModelDetail> {
    let response = client(token)?.get(format!("{API}/models/{id}")).send().await.map_err(err)?;
    if response.status().as_u16() == 401 || response.status().as_u16() == 404 {
        return Err(format!("No encuentro «{id}» en Hugging Face (o es privado: guarda tu token en Ajustes)."));
    }
    let value: Value = response.error_for_status().map_err(err)?.json().await.map_err(err)?;
    let config = &value["config"];
    let architectures = config["architectures"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
    let has_chat_template = config["tokenizer_config"]["chat_template"].is_string() || config["tokenizer_config"]["chat_template"].is_array()
        || config["chat_template_jinja"].is_string();
    let params = value["safetensors"]["total"].as_u64();
    let size_gb = value["usedStorage"].as_u64().map(|b| (b as f64 / 1e9 * 10.0).round() / 10.0);
    Ok(ModelDetail {
        summary: summary(&value),
        architectures,
        model_type: config["model_type"].as_str().map(String::from),
        has_chat_template,
        size_gb: size_gb.or(params.map(|p| (p as f64 * 2.0 / 1e9 * 10.0).round() / 10.0)),
        card_excerpt: value["cardData"]["model_name"].as_str().map(String::from),
    })
}

/// Primeras filas de un conjunto del Hub (servidor de vistas previas de Hugging Face).
pub async fn dataset_preview(id: &str, config: Option<&str>, split: Option<&str>, token: Option<&str>) -> Res<Value> {
    let http = client(token)?;
    let base = "https://datasets-server.huggingface.co";
    let splits: Value = http.get(format!("{base}/splits?dataset={}", urlencode(id))).send().await.map_err(err)?.json().await.map_err(err)?;
    if let Some(message) = splits["error"].as_str() {
        return Err(format!("Vista previa no disponible para «{id}»: {message}"));
    }
    let all = splits["splits"].as_array().cloned().unwrap_or_default();
    let (config, split) = pick_split(&all, config, split).map_err(|m| format!("«{id}»: {m}"))?;
    let rows: Value = http
        .get(format!("{base}/first-rows?dataset={}&config={}&split={}", urlencode(id), urlencode(&config), urlencode(&split)))
        .send().await.map_err(err)?.json().await.map_err(err)?;
    let columns: Vec<Value> = rows["features"].as_array().map(|f| f.iter().map(|c| c["name"].clone()).collect()).unwrap_or_default();
    let sample: Vec<Value> = rows["rows"].as_array().map(|r| r.iter().take(20).map(|row| row["row"].clone()).collect()).unwrap_or_default();
    let configs: Vec<Value> = all.iter().map(|s| serde_json::json!({"config": s["config"], "split": s["split"]})).collect();
    // cuántas filas tiene (para sumar las partes y estimar la duración); si el servidor no lo sabe, sin número. En
    // conjuntos muy grandes `/size` puede ser parcial: la cifra es orientativa
    let total = match http.get(format!("{base}/size?dataset={}&config={}", urlencode(id), urlencode(&config))).send().await {
        Ok(response) => response.json::<Value>().await.ok().and_then(|size| split_rows(&size, &split)),
        Err(_) => None,
    };
    Ok(serde_json::json!({"columns": columns, "rows": sample, "config": config, "split": split, "splits": configs, "total": total}))
}

/// Elige configuración y partición entre las que da el servidor. Si se pidió una configuración o una partición que no
/// existe, es un error (no se cae en otra); sin partición pedida, `train` si está y si no la primera.
fn pick_split(all: &[Value], config: Option<&str>, split: Option<&str>) -> Result<(String, String), String> {
    let config = config.filter(|c| !c.is_empty());
    let split = split.filter(|s| !s.is_empty());
    let name = |s: &Value, key: &str| s[key].as_str().unwrap_or("").to_string();
    let candidates: Vec<&Value> = all.iter().filter(|s| config.map_or(true, |c| s["config"] == c)).collect();
    if candidates.is_empty() {
        return Err(match config {
            Some(c) if !all.is_empty() => {
                let mut configs: Vec<String> = vec![];
                for s in all {
                    let n = name(s, "config");
                    if !configs.contains(&n) {
                        configs.push(n);
                    }
                }
                format!("no tiene la configuración «{c}» (las que hay: {})", configs.join(", "))
            }
            _ => "no tiene particiones".to_string(),
        });
    }
    let pick = match split {
        Some(p) => candidates.iter().find(|s| s["split"] == p).ok_or_else(|| {
            let splits: Vec<String> = candidates.iter().map(|s| name(s, "split")).collect();
            format!("no tiene la partición «{p}» (las que hay: {})", splits.join(", "))
        })?,
        None => candidates.iter().find(|s| s["split"] == "train").unwrap_or(&candidates[0]),
    };
    let config = pick["config"].as_str().unwrap_or("default").to_string();
    Ok((config, pick["split"].as_str().unwrap_or("train").to_string()))
}

/// Filas de una partición en la respuesta de `/size` del servidor de vistas previas.
fn split_rows(size: &Value, split: &str) -> Option<u64> {
    size["size"]["splits"].as_array()?.iter().find(|s| s["split"] == split)?["num_rows"].as_u64()
}

pub fn urlencode(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_follow_the_pipeline() {
        assert_eq!(tasks_for(Some("text-generation"), None, &[]), vec!["sft", "cpt"]);
        assert_eq!(tasks_for(Some("sentence-similarity"), None, &[]), vec!["embeddings"]);
        assert_eq!(tasks_for(None, Some("sentence-transformers"), &[]), vec!["embeddings"]);
        assert_eq!(tasks_for(Some("image-to-text"), None, &[]), vec!["ocr"]);
        assert_eq!(tasks_for(Some("image-text-to-text"), Some("transformers"), &["ocr".to_string()]), vec!["ocr", "sft"]);
        assert_eq!(tasks_for(Some("image-text-to-text"), None, &[]), vec!["sft", "ocr"]);
        assert_eq!(urlencode("Qwen 2/x"), "Qwen%202/x");
    }

    #[test]
    fn rows_of_a_split_come_from_the_size_answer() {
        let size = serde_json::json!({"size": {"splits": [{"config": "es", "split": "train", "num_rows": 11514}, {"config": "es", "split": "test", "num_rows": 2974}]}});
        assert_eq!(split_rows(&size, "test"), Some(2974));
        assert_eq!(split_rows(&size, "validation"), None);
        assert_eq!(split_rows(&serde_json::json!({"error": "no"}), "train"), None);
    }

    #[test]
    fn a_requested_config_or_split_is_never_replaced_by_another() {
        let all: Vec<Value> = [("es", "train"), ("es", "test"), ("en", "validation"), ("en", "test")]
            .iter().map(|(c, s)| serde_json::json!({"config": c, "split": s})).collect();
        let pick = |c, s| pick_split(&all, c, s);
        assert_eq!(pick(None, None), Ok(("es".to_string(), "train".to_string())));
        assert_eq!(pick(Some("es"), Some("test")), Ok(("es".to_string(), "test".to_string())));
        assert_eq!(pick(Some("en"), None), Ok(("en".to_string(), "validation".to_string()))); // sin train: la primera de esa configuración
        assert_eq!(pick(None, Some("validation")), Ok(("en".to_string(), "validation".to_string())));
        let no_config = pick(Some("fr"), None).unwrap_err();
        assert!(no_config.contains("«fr»") && no_config.contains("es, en"));
        let no_split = pick(Some("es"), Some("validation")).unwrap_err();
        assert!(no_split.contains("«validation»") && no_split.contains("train, test"));
        assert!(pick_split(&[], None, None).is_err());
    }

    #[test]
    fn a_hub_entry_is_summarised() {
        let value = serde_json::json!({"id": "Kervyn-AI/Kervyn-Rerank-100M-Preview", "pipeline_tag": "text-ranking", "downloads": 12,
            "tags": ["license:apache-2.0", "sentence-transformers"], "safetensors": {"total": 104000000u64}, "gated": false});
        let s = summary(&value);
        assert!(s.kervyn && !s.gated);
        assert_eq!(s.license.as_deref(), Some("apache-2.0"));
        assert_eq!(s.tasks, vec!["reranker"]);
        assert_eq!(s.params, Some(104_000_000));
    }
}
