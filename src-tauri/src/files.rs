//! Vista previa de un fichero de datos local sin Python: JSONL, JSON, CSV/TSV y texto (Parquet lo lee el motor), una
//! carpeta de textos (o de código, la de un repositorio) y, para OCR, una carpeta de imágenes con su texto al lado
//! (`foto.png` + `foto.txt`) o un fichero que nombra cada imagen, con miniaturas de las primeras.
//!
//! Las reglas son las del motor (`engine/ket/data.py`): mismas extensiones, mismos nombres de columna, mismas carpetas
//! que no cuentan.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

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
    /// OCR: las primeras imágenes (`name`, `text` y, si no pesa mucho, `src` con la imagen en una URL `data:`).
    pub images: Vec<Value>,
}

const MAX_SCAN: u64 = 512 * 1024 * 1024; // contar filas hasta 512 MB; más allá, se estima
/// Miniaturas: como mucho tantas y de este tamaño de fichero (la imagen va entera, sin redimensionar).
const THUMBS: usize = 6;
const THUMB_BYTES: u64 = 1_500_000;

pub const IMAGE_EXTENSIONS: [&str; 8] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "gif"];
pub const IMAGE_COLUMNS: [&str; 11] = ["image", "img", "imagen", "image_path", "image_file", "file_name", "filename", "file", "path", "src", "picture"];
pub const TEXT_COLUMNS: [&str; 16] = ["text", "transcription", "transcripcion", "transcripción", "ground_truth", "gt", "texto", "markdown", "latex",
                                      "formula", "ocr", "label", "target", "content", "answer", "caption"];
/// Carpetas de un repositorio que no son contenido (dependencias, compilados, entornos) y tamaño máximo de un documento.
pub const SKIP_DIRS: [&str; 13] = [".git", "node_modules", "dist", "build", "target", "vendor", "__pycache__", ".venv", "venv", ".next", ".cache", ".idea", ".vscode"];
pub const MAX_DOCUMENT_BYTES: u64 = 2 * 1024 * 1024;

/// La columna de `object` que hace de `role` (primera de la lista de alias, sin mirar mayúsculas), si la hay.
pub fn column<'a>(object: &'a Map<String, Value>, aliases: &[&str], skip: Option<&str>) -> Option<(&'a String, &'a Value)> {
    aliases.iter().find_map(|alias| object.iter().find(|(key, _)| key.to_lowercase() == *alias && Some(key.as_str()) != skip))
}

/// Los ficheros que pueden llevar el texto de una imagen, por orden: `foto.gt.txt` (como en tesstrain), `foto.txt` o `foto.md`.
pub fn sidecar_candidates(image: &Path) -> Vec<PathBuf> {
    let (Some(stem), Some(dir)) = (image.file_stem().map(|s| s.to_string_lossy().to_string()), image.parent()) else {
        return vec![];
    };
    [format!("{stem}.gt.txt"), format!("{stem}.txt"), format!("{stem}.md")].into_iter().map(|name| dir.join(name)).collect()
}

/// ¿Tiene la imagen su texto al lado? Solo mira si el fichero existe, sin leerlo.
pub fn has_sidecar(image: &Path) -> bool {
    sidecar_candidates(image).iter().any(|c| c.is_file())
}

/// El texto de una imagen de una carpeta de OCR: el del primer fichero que exista (como `data.py`), leído con
/// `from_utf8_lossy` (como el `errors="replace"` del motor: un texto en otra codificación no cuenta como «sin texto»).
pub fn sidecar_text(image: &Path) -> Option<String> {
    let candidate = sidecar_candidates(image).into_iter().find(|c| c.is_file())?;
    let bytes = std::fs::read(candidate).ok()?;
    Some(String::from_utf8_lossy(&bytes).trim_end_matches(['\r', '\n']).to_string())
}

pub fn is_image(path: &Path) -> bool {
    IMAGE_EXTENSIONS.contains(&ext(path).as_str())
}

/// Las extensiones pedidas (`["py", ".MD"]` → `["py", "md"]`); vacío → las de texto de siempre.
pub fn extension_list(extensions: Option<&[String]>) -> Vec<String> {
    let list: Vec<String> = extensions.unwrap_or_default().iter().map(|e| e.trim().trim_start_matches('.').to_lowercase()).filter(|e| !e.is_empty()).collect();
    if list.is_empty() { vec!["txt".into(), "md".into()] } else { list }
}

/// Ficheros de texto de una carpeta. Con extensiones elegidas (un repositorio), sin las carpetas de dependencias,
/// compilados u ocultas ni los ficheros de más de 2 MB.
pub fn text_files(dir: &Path, extensions: Option<&[String]>) -> Vec<PathBuf> {
    let wanted = extension_list(extensions);
    let repository = extensions.is_some_and(|e| !e.is_empty());
    let mut files: Vec<PathBuf> = walk(dir).into_iter().filter(|p| wanted.contains(&ext(p))).filter(|p| {
        if !repository {
            return true;
        }
        let inside = p.strip_prefix(dir).ok().and_then(|r| r.parent()).map(|r| r.components().any(|c| {
            let name = c.as_os_str().to_string_lossy().to_string();
            name.starts_with('.') || SKIP_DIRS.contains(&name.as_str())
        })).unwrap_or(false);
        !inside && std::fs::metadata(p).map(|m| m.len() <= MAX_DOCUMENT_BYTES).unwrap_or(false)
    }).collect();
    files.sort();
    files
}

/// Imágenes de una carpeta de OCR, ordenadas.
pub fn image_files(dir: &Path) -> Vec<PathBuf> {
    let mut images: Vec<PathBuf> = walk(dir).into_iter().filter(|p| is_image(p)).collect();
    images.sort();
    images
}

/// El fichero que nombra cada imagen y su texto en una carpeta de OCR (`metadata.jsonl`, como el `imagefolder` de
/// Hugging Face), si lo hay.
pub fn metadata_file(dir: &Path) -> Option<PathBuf> {
    ["metadata.jsonl", "metadata.csv", "metadata.json"].iter().map(|name| dir.join(name)).find(|p| p.is_file())
}

/// Ruta de la imagen de una fila (relativa a `root` si no es absoluta), si es una ruta.
pub fn image_path(value: &Value, root: &Path) -> Option<PathBuf> {
    let text = value.as_str().or_else(|| value.get("path").and_then(|p| p.as_str()))?;
    let path = PathBuf::from(text);
    Some(if path.is_absolute() { path } else { root.join(path) })
}

/// La imagen en una URL `data:` (si existe y no pesa mucho), para enseñarla en la vista previa.
pub fn data_url(path: &Path) -> Option<String> {
    let size = std::fs::metadata(path).ok()?.len();
    if size > THUMB_BYTES {
        return None;
    }
    let mime = match ext(path).as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        _ => return None, // TIFF: el navegador no lo pinta
    };
    Some(format!("data:{mime};base64,{}", base64(&std::fs::read(path).ok()?)))
}

pub fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let n = (byte(0) << 16) | (byte(1) << 8) | byte(2);
        for (i, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            out.push(if i <= chunk.len() { TABLE[((n >> shift) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

fn thumb(name: String, text: String, path: Option<&Path>) -> Value {
    json!({"name": name, "text": text.chars().take(600).collect::<String>(), "src": path.and_then(data_url)})
}

/// Vista previa de una carpeta de OCR: cada imagen con su texto (o el `metadata.jsonl` que los nombra).
fn preview_image_folder(path: &Path, path_text: &str, limit: usize) -> Res<FilePreview> {
    if let Some(meta) = metadata_file(path) {
        let mut preview = preview(&meta.to_string_lossy(), limit, Some("ocr"), None)?;
        preview.path = path_text.into();
        preview.note = Some(format!("Las imágenes y su texto salen de {}", meta.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()));
        return Ok(preview);
    }
    let images = image_files(path);
    // Los pares se buscan sin leer nada; solo se leen los textos de las filas y miniaturas que se enseñan.
    let pairs: Vec<&PathBuf> = images.iter().filter(|image| has_sidecar(image)).collect();
    let shown: Vec<(&PathBuf, String)> = pairs.iter().take(limit.max(THUMBS)).map(|image| (*image, sidecar_text(image).unwrap_or_default())).collect();
    let name = |p: &Path| p.strip_prefix(path).unwrap_or(p).to_string_lossy().replace('\\', "/");
    let rows = shown.iter().take(limit).map(|(image, text)| json!({"image": name(image), "text": text.chars().take(1200).collect::<String>()})).collect();
    let thumbs = shown.iter().take(THUMBS).map(|(image, text)| thumb(name(image), text.clone(), Some(image))).collect();
    let without = images.len() - pairs.len();
    let note = if pairs.is_empty() {
        "No hay imágenes con su texto al lado (foto.png + foto.txt) ni un metadata.jsonl".to_string()
    } else if without > 0 {
        format!("Cada imagen con su texto al lado es un ejemplo; {without} imágenes no tienen texto y no se usan")
    } else {
        "Cada imagen con su texto al lado es un ejemplo".to_string()
    };
    Ok(FilePreview { path: path_text.into(), kind: "images".into(), size_mb: 0.0, columns: vec!["image".into(), "text".into()], rows,
                     total_rows: Some(pairs.len() as u64), note: Some(note), images: thumbs })
}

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

/// Vista previa de `path_text`. `task` = `ocr` lee las carpetas como imágenes con su texto y saca miniaturas;
/// `extensions` dice qué ficheros de una carpeta son documentos (las de un repositorio; vacío = `.txt` y `.md`).
pub fn preview(path_text: &str, limit: usize, task: Option<&str>, extensions: Option<&[String]>) -> Res<FilePreview> {
    let path = Path::new(path_text);
    let ocr = task == Some("ocr");
    if path.is_dir() {
        if ocr {
            return preview_image_folder(path, path_text, limit);
        }
        let files = text_files(path, extensions);
        let rows = files.iter().take(limit).map(|p| {
            let text = std::fs::read_to_string(p).unwrap_or_default();
            json!({"text": text.chars().take(1200).collect::<String>(), "_file": p.strip_prefix(path).unwrap_or(p).to_string_lossy().replace('\\', "/")})
        }).collect::<Vec<_>>();
        let wanted = extension_list(extensions).iter().map(|e| format!(".{e}")).collect::<Vec<_>>().join(", ");
        return Ok(FilePreview { path: path_text.into(), kind: "folder".into(), size_mb: 0.0, columns: vec!["text".into()], rows,
                                total_rows: Some(files.len() as u64), note: Some(format!("Cada fichero {wanted} es un documento")), images: vec![] });
    }
    let size_mb = std::fs::metadata(path).map(|m| (m.len() as f64 / 1e6 * 10.0).round() / 10.0).map_err(|e| format!("{path_text}: {e}"))?;
    let kind = ext(path);
    let mut preview = FilePreview { path: path_text.into(), kind: kind.clone(), size_mb, columns: vec![], rows: vec![], total_rows: None, note: None, images: vec![] };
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
    if ocr {
        // Miniaturas de las primeras filas: la imagen (relativa a la carpeta del fichero) y su texto.
        let root = path.parent().unwrap_or(Path::new("."));
        preview.images = preview.rows.iter().take(THUMBS).filter_map(|row| {
            let object = row.as_object()?;
            let (image_key, image) = column(object, &IMAGE_COLUMNS, None)?;
            let text = column(object, &TEXT_COLUMNS, Some(image_key.as_str())).map(|(_, v)| v.as_str().map(String::from).unwrap_or_else(|| v.to_string())).unwrap_or_default();
            let file = image_path(image, root);
            let name = image.as_str().map(String::from).unwrap_or_else(|| "imagen".into());
            Some(thumb(name, text, file.as_deref()))
        }).collect();
    }
    Ok(preview)
}

pub fn ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

pub fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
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
        let p = preview(jsonl.to_str().unwrap(), 5, None, None).unwrap();
        assert_eq!(p.total_rows, Some(2));
        assert_eq!(p.columns, vec!["prompt", "completion", "system"]);
        let csv_path = dir.join("b.csv");
        std::fs::write(&csv_path, "text,label\n\"hola, qué tal\",bueno\nfatal,malo\n").unwrap();
        let p = preview(csv_path.to_str().unwrap(), 5, None, None).unwrap();
        assert_eq!(p.rows[0]["text"], "hola, qué tal");
        assert_eq!(p.total_rows, Some(2));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ocr_folders_pair_each_image_with_its_text() {
        let dir = std::env::temp_dir().join(format!("ket-ocr-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.png"), b"\x89PNG\r\n").unwrap();
        std::fs::write(dir.join("a.gt.txt"), "línea uno\n").unwrap();
        std::fs::write(dir.join("sub").join("b.jpg"), b"jpg").unwrap();
        std::fs::write(dir.join("sub").join("b.txt"), "línea dos").unwrap();
        std::fs::write(dir.join("suelta.png"), b"png").unwrap();
        // texto en Windows-1252 (no es UTF-8): el motor lo lee con reemplazos, así que cuenta como texto
        std::fs::write(dir.join("c.png"), b"png").unwrap();
        std::fs::write(dir.join("c.txt"), b"A\xf1o\r\n").unwrap();
        assert_eq!(sidecar_text(&dir.join("c.png")).as_deref(), Some("A\u{fffd}o"));
        assert!(has_sidecar(&dir.join("c.png")) && !has_sidecar(&dir.join("suelta.png")));
        std::fs::remove_file(dir.join("c.png")).unwrap();
        std::fs::remove_file(dir.join("c.txt")).unwrap();
        let p = preview(dir.to_str().unwrap(), 5, Some("ocr"), None).unwrap();
        assert_eq!(p.total_rows, Some(2));
        assert_eq!(p.rows[0]["image"], "a.png");
        assert_eq!(p.rows[1]["text"], "línea dos");
        assert!(p.images[0]["src"].as_str().unwrap().starts_with("data:image/png;base64,"));
        assert!(p.note.unwrap().contains("1 imágenes no tienen texto"));
        // un fichero que nombra cada imagen, relativa a su carpeta
        std::fs::write(dir.join("datos.jsonl"), "{\"file_name\": \"a.png\", \"transcription\": \"línea uno\"}\n").unwrap();
        let p = preview(dir.join("datos.jsonl").to_str().unwrap(), 5, Some("ocr"), None).unwrap();
        assert_eq!(p.images[0]["text"], "línea uno");
        assert!(p.images[0]["src"].is_string());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn repository_folders_skip_dependencies() {
        let dir = std::env::temp_dir().join(format!("ket-repo-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("node_modules").join("x")).unwrap();
        std::fs::write(dir.join("src").join("main.py"), "print('hola')").unwrap();
        std::fs::write(dir.join("README.md"), "# Proyecto").unwrap();
        std::fs::write(dir.join("node_modules").join("x").join("index.js"), "x").unwrap();
        let wanted = vec!["py".to_string(), ".md".to_string(), "js".to_string()];
        let names: Vec<String> = text_files(&dir, Some(&wanted)).iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect();
        assert_eq!(names, vec!["README.md", "main.py"]);
        assert_eq!(text_files(&dir, None).len(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }
}
