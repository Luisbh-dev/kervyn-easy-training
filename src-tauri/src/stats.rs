//! Revisión de un fichero de datos local antes de entrenar, sin Python: filas, vacías, no legibles, repetidas, longitud
//! aproximada en tokens (caracteres / 3,6, lo habitual en español e inglés con los tokenizadores actuales), cuántas
//! filas pasan de cada longitud máxima, conversaciones sin respuesta y reparto de etiquetas. Lee como mucho 512 MB o
//! dos millones de filas; con más, la revisión es de una muestra.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::util::{err, Res};

pub const CHARS_PER_TOKEN: f64 = 3.6;
/// Longitudes máximas que ofrece la interfaz: para cada una se cuenta cuántas filas la pasan.
pub const LENGTHS: [u32; 10] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
const MAX_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ROWS: u64 = 2_000_000;
/// Lo que añade la plantilla de chat por turno (marcas de rol y de fin), en caracteres.
const TURN_OVERHEAD: usize = 16;

const MESSAGES: [&str; 6] = ["messages", "conversations", "conversation", "chat", "dialog", "turns"];
const LABELS: [&str; 6] = ["label", "labels", "class", "category", "etiqueta", "target"];
const ASSISTANT: [&str; 5] = ["assistant", "gpt", "bot", "model", "chatbot"];

#[derive(Serialize, Default, Debug, Clone)]
pub struct DataStats {
    pub rows: u64,
    /// `false` si el fichero es más grande de lo que se revisa (los números son de una muestra).
    pub complete: bool,
    pub empty: u64,
    pub invalid: u64,
    pub duplicates: u64,
    pub tokens_mean: f64,
    pub tokens_p50: u64,
    pub tokens_p95: u64,
    pub tokens_max: u64,
    pub tokens_total: u64,
    /// `(longitud, filas que la pasan)` para cada longitud de `LENGTHS`.
    pub over: Vec<(u32, u64)>,
    /// Conversaciones sin ninguna respuesta del asistente (se descartan al entrenar un chat).
    pub no_reply: u64,
    pub conversations: u64,
    pub turns_mean: f64,
    /// Las etiquetas más frecuentes (clasificación) y cuántas distintas hay.
    pub labels: Vec<(String, u64)>,
    pub label_kinds: u64,
    pub note: Option<String>,
}

#[derive(Default)]
struct Acc {
    classification: bool,
    tokens: Vec<u32>,
    seen: HashSet<u64>,
    labels: HashMap<String, u64>,
    turns: u64,
    out: DataStats,
}

fn digest<T: Hash>(value: T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn chars(value: &Value) -> usize {
    match value {
        Value::String(s) => s.chars().count(),
        Value::Array(items) => items.iter().map(chars).sum(),
        Value::Object(map) => map.values().map(chars).sum(),
        _ => 0,
    }
}

impl Acc {
    fn full(&self) -> bool {
        self.out.rows + self.out.invalid >= MAX_ROWS
    }

    fn push(&mut self, length: usize, key: u64) {
        self.out.rows += 1;
        if length == 0 {
            self.out.empty += 1;
        }
        if !self.seen.insert(key) {
            self.out.duplicates += 1;
        }
        self.tokens.push(((length as f64) / CHARS_PER_TOKEN).ceil().min(u32::MAX as f64) as u32);
    }

    fn text(&mut self, text: &str) {
        let trimmed = text.trim();
        self.push(trimmed.chars().count(), digest(trimmed));
    }

    fn row(&mut self, row: &Value) {
        let Some(object) = row.as_object() else {
            return self.push(chars(row), digest(row.to_string()));
        };
        if let Some(turns) = MESSAGES.iter().find_map(|key| object.get(*key).and_then(|v| v.as_array())) {
            self.conversation(turns, row);
            return;
        }
        if self.classification {
            if let Some(label) = LABELS.iter().find_map(|key| object.get(*key)) {
                let name = match label {
                    Value::String(s) => s.clone(),
                    Value::Null => String::new(),
                    other => other.to_string(),
                };
                *self.labels.entry(name).or_insert(0) += 1;
            }
        }
        let length: usize = object.iter().filter(|(key, _)| !LABELS.contains(&key.as_str())).map(|(_, v)| chars(v)).sum();
        self.push(length, digest(row.to_string()));
    }

    fn conversation(&mut self, turns: &[Value], row: &Value) {
        let mut length = 0;
        let mut reply = false;
        for turn in turns {
            let content = turn.get("content").or_else(|| turn.get("value")).map(chars).unwrap_or(0);
            let role = turn.get("role").or_else(|| turn.get("from")).and_then(|v| v.as_str()).unwrap_or("").to_lowercase();
            if content > 0 && ASSISTANT.contains(&role.as_str()) {
                reply = true;
            }
            length += content + TURN_OVERHEAD;
        }
        self.out.conversations += 1;
        self.turns += turns.len() as u64;
        if !reply {
            self.out.no_reply += 1;
        }
        let content: usize = length.saturating_sub(TURN_OVERHEAD * turns.len());
        self.push(if content == 0 { 0 } else { length }, digest(row.to_string()));
    }

    fn finish(mut self, complete: bool) -> DataStats {
        let mut out = self.out;
        out.complete = complete && out.rows + out.invalid < MAX_ROWS;
        self.tokens.sort_unstable();
        let n = self.tokens.len();
        if n > 0 {
            let total: u64 = self.tokens.iter().map(|&t| t as u64).sum();
            out.tokens_total = total;
            out.tokens_mean = (total as f64 / n as f64 * 10.0).round() / 10.0;
            out.tokens_p50 = self.tokens[(n - 1) / 2] as u64;
            out.tokens_p95 = self.tokens[((n as f64 * 0.95).ceil() as usize).clamp(1, n) - 1] as u64;
            out.tokens_max = self.tokens[n - 1] as u64;
        }
        out.over = LENGTHS.iter().map(|&length| (length, (n - self.tokens.partition_point(|&t| t <= length)) as u64)).collect();
        if out.conversations > 0 {
            out.turns_mean = (self.turns as f64 / out.conversations as f64 * 10.0).round() / 10.0;
        }
        out.label_kinds = self.labels.len() as u64;
        let mut labels: Vec<(String, u64)> = self.labels.into_iter().collect();
        labels.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        labels.truncate(12);
        out.labels = labels;
        out
    }
}

pub fn scan(path_text: &str, task: &str) -> Res<DataStats> {
    let path = Path::new(path_text);
    let mut acc = Acc { classification: task == "classification", ..Default::default() };
    if path.is_dir() {
        let mut files: Vec<_> = walk(path).into_iter().filter(|p| matches!(ext(p).as_str(), "txt" | "md")).collect();
        files.sort();
        let mut read = 0u64;
        let mut complete = true;
        for file in files {
            if read > MAX_BYTES || acc.full() {
                complete = false;
                break;
            }
            let text = std::fs::read_to_string(&file).unwrap_or_default();
            read += text.len() as u64;
            acc.text(&text);
        }
        return Ok(acc.finish(complete));
    }
    let size = std::fs::metadata(path).map_err(|e| format!("{path_text}: {e}"))?.len();
    let kind = ext(path);
    let complete = match kind.as_str() {
        "jsonl" => {
            let mut reader = BufReader::with_capacity(1 << 20, std::fs::File::open(path).map_err(err)?.take(MAX_BYTES));
            let mut line = String::new();
            let mut read = 0u64;
            loop {
                line.clear();
                let n = reader.read_line(&mut line).map_err(err)?;
                if n == 0 || acc.full() {
                    break;
                }
                read += n as u64;
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<Value>(&line) {
                    Ok(row) => acc.row(&row),
                    Err(_) => acc.out.invalid += 1,
                }
            }
            read >= size
        }
        "json" => {
            if size > 300_000_000 {
                return Ok(DataStats { note: Some("Fichero JSON muy grande: la revisión la hará el motor al entrenar".into()), ..Default::default() });
            }
            let value: Value = serde_json::from_reader(BufReader::new(std::fs::File::open(path).map_err(err)?))
                .map_err(|e| format!("El JSON no se puede leer: {e}"))?;
            let rows = match value {
                Value::Array(items) => items,
                Value::Object(ref object) => object.values().find_map(|v| v.as_array().cloned()).unwrap_or_else(|| vec![value.clone()]),
                other => vec![other],
            };
            for row in rows.iter() {
                if acc.full() {
                    break;
                }
                acc.row(row);
            }
            (rows.len() as u64) < MAX_ROWS
        }
        "csv" | "tsv" => {
            let mut reader = csv::ReaderBuilder::new().delimiter(if kind == "tsv" { b'\t' } else { b',' }).flexible(true)
                .from_reader(std::fs::File::open(path).map_err(err)?.take(MAX_BYTES));
            let headers: Vec<String> = reader.headers().map_err(err)?.iter().map(String::from).collect();
            for record in reader.records() {
                if acc.full() {
                    break;
                }
                match record {
                    Ok(record) => {
                        let mut row = Map::new();
                        for (name, value) in headers.iter().zip(record.iter()) {
                            row.insert(name.clone(), Value::String(value.to_string()));
                        }
                        acc.row(&Value::Object(row));
                    }
                    Err(_) => acc.out.invalid += 1,
                }
            }
            size <= MAX_BYTES
        }
        "txt" | "md" => {
            let mut text = String::new();
            std::fs::File::open(path).map_err(err)?.take(MAX_BYTES).read_to_string(&mut text).map_err(err)?;
            for part in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
                if acc.full() {
                    break;
                }
                acc.text(part);
            }
            size <= MAX_BYTES
        }
        "parquet" => return Ok(DataStats { note: Some("Parquet: la revisión la hará el motor al entrenar".into()), ..Default::default() }),
        other => return Err(format!("Formato no reconocido: .{other}")),
    };
    Ok(acc.finish(complete))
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

    fn temp(name: &str, body: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ket-stats-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn conversations_are_checked() {
        let reply = r#"{"messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "¿Qué tal? Dime en qué te ayudo."}]}"#;
        let silent = r#"{"messages": [{"role": "user", "content": "¿hay alguien?"}]}"#;
        let body = format!("{reply}\n{reply}\n{silent}\nesto no es json\n\n");
        let stats = scan(temp("chat.jsonl", &body).to_str().unwrap(), "sft").unwrap();
        assert_eq!((stats.rows, stats.duplicates, stats.invalid, stats.no_reply, stats.conversations), (3, 1, 1, 1, 3));
        assert!(stats.complete);
        assert!(stats.tokens_max > 0 && stats.tokens_p95 <= stats.tokens_max);
        assert_eq!(stats.over.len(), LENGTHS.len());
        assert_eq!(stats.over[0], (64, 0));
    }

    #[test]
    fn labels_lengths_and_empty_rows() {
        let long = "palabra ".repeat(100);
        let body = format!("text,label\nbien,bueno\nmal,malo\nregular,bueno\n,malo\n\"{long}\",bueno\n");
        let stats = scan(temp("clases.csv", &body).to_str().unwrap(), "classification").unwrap();
        assert_eq!(stats.rows, 5);
        assert_eq!(stats.empty, 1);
        assert_eq!(stats.label_kinds, 2);
        assert_eq!(stats.labels[0], ("bueno".to_string(), 3));
        // 800 caracteres ≈ 223 tokens: pasa de 128 pero no de 256
        let over = |length: u32| stats.over.iter().find(|(l, _)| *l == length).unwrap().1;
        assert_eq!((over(128), over(256)), (1, 0));
        let text = scan(temp("corpus.txt", "uno\n\ndos dos\n\n\n\ntres").to_str().unwrap(), "cpt").unwrap();
        assert_eq!(text.rows, 3);
        assert_eq!(text.labels.len(), 0);
    }
}
