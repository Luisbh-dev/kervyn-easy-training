//! Vista previa de un fichero de datos local sin Python: JSONL, JSON, CSV/TSV y texto (Parquet lo lee el motor).

use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::util::{err, Res};

#[derive(Serialize, Clone, Debug)]
pub struct FilePreview {
    pub path: String,
    pub kind: String,
    pub size_mb: f64,
    pub columns: Vec<String>,
    pub rows: Vec<Value>,
    pub total_rows: Option<u64>,
    pub note: Option<String>,
}

const MAX_SCAN: u64 = 512 * 1024 * 1024; // contar filas hasta 512 MB; más allá, se estima

fn columns_of(rows: &[Value]) -> Vec<String> {
    let mut columns: Vec<String> = vec![];
    for row in rows {
        if let Some(object) = row.as_object() {
            for key in object.keys() {
                if !columns.contains(key) {
                    columns.push(key.clone());
                }
            }
        }
    }
    columns
}

fn count_lines(path: &Path) -> Option<u64> {
    let file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut reader = BufReader::with_capacity(1 << 20, file.take(MAX_SCAN));
    let mut count = 0u64;
    let mut read = 0u64;
    let mut buffer = Vec::with_capacity(1 << 16);
    loop {
        buffer.clear();
        match reader.read_until(b'\n', &mut buffer) {
            Ok(0) => break,
            Ok(n) => {
                read += n as u64;
                if buffer.iter().any(|b| !b.is_ascii_whitespace()) {
                    count += 1;
                }
            }
            Err(_) => return None,
        }
    }
    if read >= MAX_SCAN && read > 0 {
        return Some((count as f64 * size as f64 / read as f64) as u64);
    }
    Some(count)
}

pub fn preview(path_text: &str, limit: usize) -> Res<FilePreview> {
    let path = Path::new(path_text);
    if path.is_dir() {
        let mut files: Vec<_> = walk(path).into_iter().filter(|p| matches!(ext(p).as_str(), "txt" | "md")).collect();
        files.sort();
        let rows = files.iter().take(limit).map(|p| {
            let text = std::fs::read_to_string(p).unwrap_or_default();
            json!({"text": text.chars().take(1200).collect::<String>(), "_file": p.file_name().map(|n| n.to_string_lossy().to_string())})
        }).collect::<Vec<_>>();
        return Ok(FilePreview { path: path_text.into(), kind: "folder".into(), size_mb: 0.0, columns: vec!["text".into()], rows,
                                total_rows: Some(files.len() as u64), note: Some("Cada fichero .txt o .md es un documento".into()) });
    }
    let size_mb = std::fs::metadata(path).map(|m| (m.len() as f64 / 1e6 * 10.0).round() / 10.0).map_err(|e| format!("{path_text}: {e}"))?;
    let kind = ext(path);
    let mut preview = FilePreview { path: path_text.into(), kind: kind.clone(), size_mb, columns: vec![], rows: vec![], total_rows: None, note: None };
    match kind.as_str() {
        "jsonl" => {
            let reader = BufReader::new(std::fs::File::open(path).map_err(err)?);
            for line in reader.lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()).take(limit) {
                preview.rows.push(serde_json::from_str(&line).map_err(|e| format!("Línea no válida en JSONL: {e}"))?);
            }
            preview.total_rows = count_lines(path);
        }
        "json" => {
            if size_mb > 300.0 {
                preview.note = Some("Fichero JSON muy grande: el motor lo leerá al entrenar".into());
            } else {
                let value: Value = serde_json::from_reader(BufReader::new(std::fs::File::open(path).map_err(err)?)).map_err(err)?;
                let list = match value {
                    Value::Array(items) => items,
                    Value::Object(ref object) => object.values().find_map(|v| v.as_array().cloned()).unwrap_or_else(|| vec![value.clone()]),
                    other => vec![other],
                };
                preview.total_rows = Some(list.len() as u64);
                preview.rows = list.into_iter().take(limit).collect();
            }
        }
        "csv" | "tsv" => {
            let mut reader = csv::ReaderBuilder::new().delimiter(if kind == "tsv" { b'\t' } else { b',' }).flexible(true)
                .from_path(path).map_err(err)?;
            let headers: Vec<String> = reader.headers().map_err(err)?.iter().map(String::from).collect();
            for record in reader.records().take(limit) {
                let record = record.map_err(err)?;
                let mut row = Map::new();
                for (name, value) in headers.iter().zip(record.iter()) {
                    row.insert(name.clone(), json!(value));
                }
                preview.rows.push(Value::Object(row));
            }
            preview.total_rows = count_lines(path).map(|n| n.saturating_sub(1));
        }
        "txt" | "md" => {
            let mut text = String::new();
            std::fs::File::open(path).map_err(err)?.take(4 << 20).read_to_string(&mut text).map_err(err)?;
            let parts: Vec<&str> = text.split("\n\n").map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
            preview.rows = parts.iter().take(limit).map(|p| json!({"text": p.chars().take(1200).collect::<String>()})).collect();
            preview.total_rows = Some(parts.len() as u64);
            preview.note = Some("Cada párrafo (separado por una línea en blanco) es un ejemplo".into());
        }
        "parquet" => preview.note = Some("Parquet: la vista previa la hace el motor (o se lee al entrenar)".into()),
        other => return Err(format!("Formato no reconocido: .{other} (usa .jsonl, .json, .csv, .tsv, .parquet, .txt o .md)")),
    }
    preview.columns = columns_of(&preview.rows);
    Ok(preview)
}

fn ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = vec![];
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(walk(&path));
            } else {
                out.push(path);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_and_csv_are_previewed() {
        let dir = std::env::temp_dir().join(format!("ket-prev-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let jsonl = dir.join("a.jsonl");
        std::fs::write(&jsonl, "{\"prompt\": \"hola\", \"completion\": \"adiós\"}\n\n{\"prompt\": \"x\", \"completion\": \"y\", \"system\": \"s\"}\n").unwrap();
        let p = preview(jsonl.to_str().unwrap(), 5).unwrap();
        assert_eq!(p.total_rows, Some(2));
        assert_eq!(p.columns, vec!["prompt", "completion", "system"]);
        let csv_path = dir.join("b.csv");
        std::fs::write(&csv_path, "text,label\n\"hola, qué tal\",bueno\nfatal,malo\n").unwrap();
        let p = preview(csv_path.to_str().unwrap(), 5).unwrap();
        assert_eq!(p.rows[0]["text"], "hola, qué tal");
        assert_eq!(p.total_rows, Some(2));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
