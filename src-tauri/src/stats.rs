//! Revisión de un fichero de datos local antes de entrenar, sin Python: filas, vacías, no legibles, repetidas, longitud
//! aproximada en tokens (caracteres / 3,6, lo habitual en español e inglés con los tokenizadores actuales), cuántas
//! filas pasan de cada longitud máxima, conversaciones sin respuesta y reparto de etiquetas. Lee como mucho 512 MB o
//! dos millones de filas; con más, la revisión es de una muestra.
//!
//! En OCR, cada ejemplo es una imagen con su texto: se cuentan las imágenes, las que no tienen texto y las que no
//! están donde dice el fichero; los tokens son los del texto.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::files::{column, ext, image_files, image_path, metadata_file, sidecar_text, text_files, IMAGE_COLUMNS, TEXT_COLUMNS};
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
    /// OCR: imágenes encontradas y filas cuya imagen no existe (en `empty` van las que no tienen texto).
    pub images: u64,
    pub missing_images: u64,
}

#[derive(Default)]
struct Acc {
    classification: bool,
    /// OCR: carpeta desde la que se leen las rutas relativas de las imágenes.
    ocr_root: Option<PathBuf>,
    /// OCR: las columnas de imagen y de texto que eligió el usuario (si no, se buscan por nombre).
    ocr_image_col: Option<String>,
    ocr_text_col: Option<String>,
    notes: Vec<String>,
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

    /// Un ejemplo de OCR: la imagen (¿existe?) y su texto.
    fn image_row(&mut self, image: Option<&Value>, text: &str) {
        self.out.images += 1;
        let resolved = match (image, self.ocr_root.as_deref()) {
            (Some(value), Some(root)) => image_path(value, root),
            _ => None,
        };
        if image.is_none() || resolved.as_ref().is_some_and(|path| !path.is_file()) {
            self.out.missing_images += 1;
        }
        let trimmed = text.trim();
        // Repetidas: la imagen por su ruta ya resuelta (la misma ruta relativa en dos partes son imágenes distintas).
        let key = resolved.map(|p| p.to_string_lossy().to_string()).or_else(|| image.map(|v| v.to_string()));
        self.push(trimmed.chars().count(), digest((trimmed, key)));
    }

    fn row(&mut self, row: &Value) {
        let Some(object) = row.as_object() else {
            return self.push(chars(row), digest(row.to_string()));
        };
        if self.ocr_root.is_some() {
            let image = self.ocr_image_col.as_ref().and_then(|key| object.get_key_value(key)).or_else(|| column(object, &IMAGE_COLUMNS, None));
            let skip = image.map(|(key, _)| key.as_str());
            let text = self.ocr_text_col.as_ref().and_then(|key| object.get_key_value(key)).filter(|(k, _)| Some(k.as_str()) != skip)
                .or_else(|| column(object, &TEXT_COLUMNS, skip));
            let text = text.map(|(_, value)| match value {
                Value::String(s) => s.clone(),
                Value::Null => String::new(),
                other => other.to_string(),
            });
            return self.image_row(image.map(|(_, value)| value), &text.unwrap_or_default());
        }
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
        if !self.notes.is_empty() {
            out.note = Some(self.notes.join(" · "));
        }
        out
    }
}

/// Revisa `path_text` para la tarea `task`. `extensions`: qué ficheros de una carpeta son documentos (las de un
/// repositorio; vacío = `.txt` y `.md`). `columns`: las columnas que eligió el usuario (`image`, `text`); en OCR se usan
/// en lugar de buscarlas por nombre.
#[cfg_attr(not(test), allow(dead_code))]
pub fn scan(path_text: &str, task: &str, extensions: Option<&[String]>, columns: Option<&HashMap<String, String>>) -> Res<DataStats> {
    let mut acc = Acc { classification: task == "classification", ..Default::default() };
    let complete = scan_into(&mut acc, path_text, task, extensions, columns)?;
    Ok(acc.finish(complete))
}

/// Revisa varias partes (ficheros o carpetas) como un solo conjunto: un único acumulador, así que los repetidos entre
/// partes cuentan, y los percentiles, las longitudes y las etiquetas son de todo junto. Cada elemento es la ruta y
/// sus extensiones de documento. `complete` es falso si alguna parte se quedó a medias; el tope de filas es común.
pub fn scan_parts(parts: &[(String, Option<Vec<String>>)], task: &str, columns: Option<&HashMap<String, String>>) -> Res<DataStats> {
    let mut acc = Acc { classification: task == "classification", ..Default::default() };
    let mut complete = true;
    for (path, extensions) in parts {
        let before = acc.notes.len();
        complete &= scan_into(&mut acc, path, task, extensions.as_deref(), columns)?;
        if parts.len() > 1 {
            let name = Path::new(path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.clone());
            for note in &mut acc.notes[before..] {
                *note = format!("{name}: {note}");
            }
        }
    }
    Ok(acc.finish(complete))
}

/// Añade una ruta al acumulador y dice si la leyó entera.
fn scan_into(acc: &mut Acc, path_text: &str, task: &str, extensions: Option<&[String]>, columns: Option<&HashMap<String, String>>) -> Res<bool> {
    let path = Path::new(path_text);
    let ocr = task == "ocr";
    if ocr {
        acc.ocr_root = Some(if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() });
        let mapped = |role: &str| columns.and_then(|c| c.get(role)).map(|k| k.trim().to_string()).filter(|k| !k.is_empty());
        acc.ocr_image_col = mapped("image");
        acc.ocr_text_col = mapped("text");
    }
    if ocr && path.is_dir() {
        if let Some(meta) = metadata_file(path) {
            return scan_into(acc, &meta.to_string_lossy(), task, None, columns);
        }
        // Cada imagen con su texto al lado; las que no lo tienen cuentan como vacías (no se usan).
        let mut complete = true;
        for image in image_files(path) {
            if acc.full() {
                complete = false;
                break;
            }
            let text = sidecar_text(&image).unwrap_or_default();
            let name = Value::String(image.to_string_lossy().to_string());
            acc.image_row(Some(&name), &text);
        }
        return Ok(complete);
    }
    if path.is_dir() {
        let files = text_files(path, extensions);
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
        return Ok(complete);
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
                acc.notes.push("Fichero JSON muy grande: la revisión la hará el motor al entrenar".into());
                return Ok(false);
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
        "parquet" => {
            acc.notes.push("Parquet: la revisión la hará el motor al entrenar".into());
            return Ok(false);
        }
        other => return Err(format!("Formato no reconocido: .{other}")),
    };
    Ok(complete)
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
        let stats = scan(temp("chat.jsonl", &body).to_str().unwrap(), "sft", None, None).unwrap();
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
        let stats = scan(temp("clases.csv", &body).to_str().unwrap(), "classification", None, None).unwrap();
        assert_eq!(stats.rows, 5);
        assert_eq!(stats.empty, 1);
        assert_eq!(stats.label_kinds, 2);
        assert_eq!(stats.labels[0], ("bueno".to_string(), 3));
        // 800 caracteres ≈ 223 tokens: pasa de 128 pero no de 256
        let over = |length: u32| stats.over.iter().find(|(l, _)| *l == length).unwrap().1;
        assert_eq!((over(128), over(256)), (1, 0));
        let text = scan(temp("corpus.txt", "uno\n\ndos dos\n\n\n\ntres").to_str().unwrap(), "cpt", None, None).unwrap();
        assert_eq!(text.rows, 3);
        assert_eq!(text.labels.len(), 0);
    }

    #[test]
    fn ocr_images_without_text_or_missing_are_counted() {
        let dir = std::env::temp_dir().join(format!("ket-stats-ocr-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.png"), b"png").unwrap();
        std::fs::write(dir.join("a.txt"), "Linea uno del documento").unwrap();
        std::fs::write(dir.join("b.png"), b"png").unwrap();
        let folder = scan(dir.to_str().unwrap(), "ocr", None, None).unwrap();
        assert_eq!((folder.rows, folder.images, folder.empty, folder.missing_images), (2, 2, 1, 0));
        std::fs::write(dir.join("datos.jsonl"), "{\"image\": \"a.png\", \"text\": \"uno\"}\n{\"image\": \"falta.png\", \"text\": \"dos\"}\n").unwrap();
        let file = scan(dir.join("datos.jsonl").to_str().unwrap(), "ocr", None, None).unwrap();
        assert_eq!((file.rows, file.missing_images, file.empty), (2, 1, 0));
        assert_eq!(file.tokens_max, 1); // solo cuenta el texto, no la ruta de la imagen
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ocr_uses_the_column_mapping_of_the_user() {
        let dir = std::env::temp_dir().join(format!("ket-stats-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.png"), b"png").unwrap();
        let file = dir.join("mapa.jsonl");
        std::fs::write(&file, "{\"img_path\": \"a.png\", \"transcript\": \"hola mundo\"}
{\"img_path\": \"falta.png\", \"transcript\": \"\"}
").unwrap();
        // sin el mapa, ninguna columna se reconoce: todo cuenta como imagen que falta
        let blind = scan(file.to_str().unwrap(), "ocr", None, None).unwrap();
        assert_eq!((blind.missing_images, blind.empty), (2, 2));
        let columns: HashMap<String, String> = [("image", "img_path"), ("text", "transcript")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let mapped = scan(file.to_str().unwrap(), "ocr", None, Some(&columns)).unwrap();
        assert_eq!((mapped.rows, mapped.missing_images, mapped.empty), (2, 1, 1));
        assert!(mapped.tokens_max > 0);
        // también a través de un metadata.jsonl dentro de una carpeta
        std::fs::rename(&file, dir.join("metadata.jsonl")).unwrap();
        let folder = scan(dir.to_str().unwrap(), "ocr", None, Some(&columns)).unwrap();
        assert_eq!((folder.rows, folder.missing_images), (2, 1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn several_parts_share_one_accumulator() {
        let dir = std::env::temp_dir().join(format!("ket-stats-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.jsonl"), dir.join("b.jsonl"));
        std::fs::write(&a, "{\"text\": \"uno\"}
{\"text\": \"dos\"}
").unwrap();
        std::fs::write(&b, "{\"text\": \"dos\"}
{\"text\": \"tres\"}
{\"text\": \"cuatro\"}
").unwrap();
        let parts = vec![(a.to_string_lossy().to_string(), None), (b.to_string_lossy().to_string(), None)];
        let stats = scan_parts(&parts, "cpt", None).unwrap();
        assert_eq!((stats.rows, stats.duplicates), (5, 1));
        assert!(stats.complete);
        // una parte que no existe: error que la nombra
        let missing = dir.join("no-esta.jsonl").to_string_lossy().to_string();
        let error = scan_parts(&[parts[0].clone(), (missing, None)], "cpt", None).unwrap_err();
        assert!(error.contains("no-esta.jsonl"), "{error}");
        // una parte que no se revisa aporta una nota y no anula las demás; el resultado queda incompleto
        let parquet = dir.join("x.parquet");
        std::fs::write(&parquet, b"PAR1").unwrap();
        let mixed = scan_parts(&[parts[0].clone(), (parquet.to_string_lossy().to_string(), None)], "cpt", None).unwrap();
        assert_eq!(mixed.rows, 2);
        assert!(!mixed.complete);
        assert!(mixed.note.unwrap().contains("x.parquet: Parquet"));
        // OCR: la columna elegida solo vale donde existe; en la otra parte se buscan los alias
        std::fs::write(dir.join("a.png"), b"png").unwrap();
        let (c, d) = (dir.join("c.jsonl"), dir.join("d.jsonl"));
        std::fs::write(&c, "{\"img_path\": \"a.png\", \"transcript\": \"hola\"}
").unwrap();
        std::fs::write(&d, "{\"image\": \"a.png\", \"text\": \"adios\"}
{\"image\": \"falta.png\", \"text\": \"x\"}
").unwrap();
        let columns: HashMap<String, String> = [("image", "img_path"), ("text", "transcript")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let ocr = scan_parts(&[(c.to_string_lossy().to_string(), None), (d.to_string_lossy().to_string(), None)], "ocr", Some(&columns)).unwrap();
        assert_eq!((ocr.rows, ocr.images, ocr.missing_images, ocr.empty), (3, 3, 1, 0));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ocr_same_relative_name_in_two_parts_is_not_a_repeat() {
        let base = std::env::temp_dir().join(format!("ket-stats-ocrdup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let row = "{\"file_name\":\"0001.png\",\"text\":\"TOTAL\"}\n";
        let mut parts = Vec::new();
        for name in ["a", "b"] {
            let dir = base.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("0001.png"), b"x").unwrap();
            std::fs::write(dir.join("metadata.jsonl"), row).unwrap();
            parts.push((dir.join("metadata.jsonl").to_string_lossy().to_string(), None));
        }
        let stats = scan_parts(&parts, "ocr", None).unwrap();
        assert_eq!((stats.rows, stats.duplicates), (2, 0));
        // dos filas iguales en la misma parte siguen contando como repetida
        let twice = base.join("a").join("dup.jsonl");
        std::fs::write(&twice, format!("{row}{row}")).unwrap();
        let single = scan_parts(&[(twice.to_string_lossy().to_string(), None)], "ocr", None).unwrap();
        assert_eq!((single.rows, single.duplicates), (2, 1));
        std::fs::remove_dir_all(base).unwrap();
    }
}
