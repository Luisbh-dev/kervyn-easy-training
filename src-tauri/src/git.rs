//! Repositorios de GitHub y GitLab (también un GitLab propio) como fuente de datos. Con tu token, guardado en el
//! llavero, se listan tus repositorios y sus ramas; sin él, valen los públicos escribiendo su dirección. La rama
//! elegida se baja entera (el `.tar.gz` de la API, sin hacer falta git) a una carpeta de la aplicación, que después es
//! una carpeta de datos local más: su código y documentación como textos, un fichero de datos que tenga dentro o,
//! para OCR, una carpeta de imágenes con su texto.
//!
//! El token solo se manda a su servicio: el de GitHub a api.github.com y el de GitLab al servidor de GitLab guardado
//! en Ajustes (un repositorio de otro servidor se baja sin token).

use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::AppHandle;

use crate::files::{ext, is_image, metadata_file, sidecar_candidates, walk, SKIP_DIRS};
use crate::util::{err, sub_dir, Res};

pub const GITHUB_API: &str = "https://api.github.com";
pub const GITLAB: &str = "https://gitlab.com";
/// Tamaño máximo del archivo de una rama.
const MAX_ARCHIVE: u64 = 2 * 1024 * 1024 * 1024;
/// Tamaño máximo de lo extraído (un `.tar.gz` pequeño puede esconder muchísimo más).
const MAX_EXTRACTED: u64 = 4 * 1024 * 1024 * 1024;
/// Un fichero de Git LFS que no se ha bajado es un texto corto que empieza así.
const LFS_MAGIC: &[u8] = b"version https://git-lfs.github.com/spec/v1";
const LFS_MAX_BYTES: u64 = 1024;
const DATA_EXTENSIONS: [&str; 5] = ["jsonl", "csv", "tsv", "parquet", "json"];

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Repo {
    /// `propietario/nombre` (en GitLab, con sus subgrupos)
    pub id: String,
    pub description: Option<String>,
    pub private: bool,
    pub default_branch: Option<String>,
    pub updated: Option<String>,
    pub url: String,
}

/// Lo que se ha bajado: la carpeta, la rama y el commit, y lo que hay dentro para elegir qué usar.
#[derive(Serialize, Clone, Debug)]
pub struct Fetched {
    pub path: String,
    pub provider: String,
    pub repo: String,
    pub branch: String,
    pub commit: Option<String>,
    pub files: u64,
    pub size_mb: f64,
    /// Ficheros de datos (JSONL, CSV, TSV, Parquet, JSON), relativos a la carpeta.
    pub data_files: Vec<String>,
    /// Carpetas con imágenes y su texto (OCR): `(carpeta relativa, ejemplos)`.
    pub image_folders: Vec<(String, u64)>,
    /// Extensiones más frecuentes (fuera de dependencias y compilados): `(extensión, ficheros)`.
    pub extensions: Vec<(String, u64)>,
    /// Ficheros que son punteros de Git LFS (el archivo de la API no trae su contenido real).
    pub lfs_pointers: u64,
}

/// Dónde vive un repositorio: el servicio, su servidor, su ruta (`org/nombre`) y, si venía en la dirección, la rama.
#[derive(Debug, Clone, PartialEq)]
pub struct Location {
    pub provider: String,
    pub host: String,
    pub path: String,
    pub branch: Option<String>,
}

fn clean_host(host: Option<&str>, provider: &str) -> String {
    let fallback = if provider == "gitlab" { GITLAB } else { "https://github.com" };
    let host = host.map(str::trim).filter(|h| !h.is_empty()).unwrap_or(fallback).trim_end_matches('/');
    if host.starts_with("http://") || host.starts_with("https://") { host.to_string() } else { format!("https://{host}") }
}

/// Entiende `org/nombre`, `https://github.com/org/nombre(.git)(/tree/rama)`, `git@github.com:org/nombre.git` y, en
/// GitLab, `https://gitlab.empresa.com/grupo/subgrupo/proyecto(/-/tree/rama)`.
pub fn parse_location(provider: &str, input: &str, host: Option<&str>) -> Res<Location> {
    let provider = if provider == "gitlab" { "gitlab" } else { "github" };
    let mut host = clean_host(host, provider);
    // Sin `?ref_type=heads`, `?tab=readme` ni `#readme`, que se copian del navegador junto a la dirección.
    let mut rest = input.trim().to_string();
    if let Some(i) = rest.find(['?', '#']) {
        rest.truncate(i);
    }
    let mut rest = rest.trim_end_matches('/').to_string();
    if let Some(ssh) = rest.strip_prefix("git@") {
        let (server, path) = ssh.split_once(':').ok_or("Dirección SSH no válida")?;
        host = format!("https://{server}");
        rest = path.to_string();
    } else if let Some(position) = rest.find("://") {
        let after = &rest[position + 3..];
        let (server, path) = after.split_once('/').ok_or("A la dirección le falta el repositorio")?;
        host = format!("{}://{server}", &rest[..position]);
        rest = path.to_string();
    } else if let Some(path) = rest.strip_prefix("github.com/").or_else(|| rest.strip_prefix("gitlab.com/")) {
        host = format!("https://{}", if rest.starts_with("github") { "github.com" } else { "gitlab.com" });
        rest = path.to_string();
    }
    let mut branch = None;
    for marker in ["/-/tree/", "/tree/"] {
        if let Some((path, tail)) = rest.clone().split_once(marker) {
            branch = Some(tail.to_string()).filter(|b| !b.is_empty());
            rest = path.to_string();
            break;
        }
    }
    let path = rest.trim_end_matches(".git").trim_matches('/').to_string();
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    let valid = parts.len() >= 2 && (provider == "gitlab" || parts.len() == 2)
        && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) && *p != "." && *p != "..");
    if !valid {
        return Err(format!("No entiendo «{input}»: escribe propietario/repositorio o la dirección del repositorio"));
    }
    Ok(Location { provider: provider.into(), host, path: parts.join("/"), branch })
}

fn client() -> Res<reqwest::Client> {
    reqwest::Client::builder().user_agent("kervyn-easy-training/0.1").timeout(std::time::Duration::from_secs(60 * 30)).build().map_err(err)
}

/// Dirección de la API y token (solo si el servidor es el de ese token).
fn api(location: &Location, gitlab_host: Option<&str>) -> (String, Option<String>) {
    if location.provider == "github" {
        let token = (location.host == "https://github.com").then(|| crate::secrets::get("github_token").ok().flatten()).flatten();
        let base = if location.host == "https://github.com" { GITHUB_API.to_string() } else { format!("{}/api/v3", location.host) };
        return (base, token);
    }
    let token = (location.host == clean_host(gitlab_host, "gitlab")).then(|| crate::secrets::get("gitlab_token").ok().flatten()).flatten();
    (format!("{}/api/v4", location.host), token)
}

fn request(http: &reqwest::Client, provider: &str, url: &str, token: Option<&str>) -> reqwest::RequestBuilder {
    let mut builder = http.get(url);
    if provider == "github" {
        builder = builder.header("Accept", "application/vnd.github+json").header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(token) = token {
            builder = builder.bearer_auth(token);
        }
    } else if let Some(token) = token {
        // Authorization (no PRIVATE-TOKEN): reqwest lo quita si una redirección cambia de servidor.
        builder = builder.bearer_auth(token);
    }
    builder
}

async fn get_json(http: &reqwest::Client, provider: &str, url: &str, token: Option<&str>) -> Res<Value> {
    let response = request(http, provider, url, token).send().await.map_err(err)?;
    let status = response.status().as_u16();
    if status == 401 || status == 403 {
        return Err(if token.is_some() {
            "El servicio rechaza el token: revisa que no haya caducado y que dé acceso de lectura a los repositorios.".into()
        } else {
            "Hace falta un token para esto: guárdalo en Ajustes → Repositorios.".into()
        });
    }
    if status == 404 {
        return Err("No encuentro el repositorio o la rama (si es privado, guarda tu token en Ajustes → Repositorios).".into());
    }
    response.error_for_status().map_err(err)?.json().await.map_err(err)
}

/// Ruta de un proyecto de GitLab para su API (`grupo%2Fproyecto`).
fn project_id(path: &str) -> String {
    crate::hf::urlencode(path).replace('/', "%2F")
}

fn repo_of(provider: &str, value: &Value) -> Repo {
    if provider == "github" {
        return Repo {
            id: value["full_name"].as_str().unwrap_or_default().into(),
            description: value["description"].as_str().map(String::from),
            private: value["private"].as_bool().unwrap_or(false),
            default_branch: value["default_branch"].as_str().map(String::from),
            updated: value["pushed_at"].as_str().or_else(|| value["updated_at"].as_str()).map(String::from),
            url: value["html_url"].as_str().unwrap_or_default().into(),
        };
    }
    Repo {
        id: value["path_with_namespace"].as_str().unwrap_or_default().into(),
        description: value["description"].as_str().filter(|d| !d.is_empty()).map(String::from),
        private: value["visibility"].as_str().is_some_and(|v| v != "public"),
        default_branch: value["default_branch"].as_str().map(String::from),
        updated: value["last_activity_at"].as_str().map(String::from),
        url: value["web_url"].as_str().unwrap_or_default().into(),
    }
}

/// Tus repositorios (los más recientes primero), filtrados por `query`. Necesita el token del servicio.
pub async fn repos(provider: &str, gitlab_host: Option<&str>, query: &str) -> Res<Vec<Repo>> {
    let provider = if provider == "gitlab" { "gitlab" } else { "github" };
    let host = if provider == "gitlab" { clean_host(gitlab_host, "gitlab") } else { "https://github.com".into() };
    let location = Location { provider: provider.into(), host, path: String::new(), branch: None };
    let (base, token) = api(&location, gitlab_host);
    let Some(token) = token else {
        return Err(format!("Guarda tu token de {} en Ajustes → Repositorios para ver tus repositorios (o escribe la dirección de uno público).",
                           if provider == "gitlab" { "GitLab" } else { "GitHub" }));
    };
    let http = client()?;
    let url = if provider == "github" {
        format!("{base}/user/repos?per_page=100&sort=pushed&affiliation=owner,collaborator,organization_member")
    } else {
        format!("{base}/projects?membership=true&simple=true&order_by=last_activity_at&per_page=100{}",
                if query.trim().is_empty() { String::new() } else { format!("&search={}", crate::hf::urlencode(query.trim())) })
    };
    let list = get_json(&http, provider, &url, Some(&token)).await?;
    let needle = query.trim().to_lowercase();
    Ok(list.as_array().map(|items| items.iter().map(|v| repo_of(provider, v)).filter(|r| needle.is_empty() || r.id.to_lowercase().contains(&needle)).collect())
        .unwrap_or_default())
}

/// El repositorio (normalizado), su rama principal y sus ramas.
pub async fn branches(provider: &str, gitlab_host: Option<&str>, input: &str) -> Res<Value> {
    let location = parse_location(provider, input, if provider == "gitlab" { gitlab_host } else { None })?;
    let (base, token) = api(&location, gitlab_host);
    let http = client()?;
    let (info_url, branches_url) = if location.provider == "github" {
        (format!("{base}/repos/{}", location.path), format!("{base}/repos/{}/branches?per_page=100", location.path))
    } else {
        let id = project_id(&location.path);
        (format!("{base}/projects/{id}"), format!("{base}/projects/{id}/repository/branches?per_page=100"))
    };
    let info = get_json(&http, &location.provider, &info_url, token.as_deref()).await?;
    let repo = repo_of(&location.provider, &info);
    let list = get_json(&http, &location.provider, &branches_url, token.as_deref()).await.unwrap_or(Value::Array(vec![]));
    let names: Vec<String> = list.as_array().map(|items| items.iter().filter_map(|b| b["name"].as_str().map(String::from)).collect()).unwrap_or_default();
    let branch = location.branch.as_deref().and_then(|tail| resolve_branch(tail, &names)).or_else(|| repo.default_branch.clone());
    Ok(json!({"repo": repo, "host": location.host, "branch": branch, "branches": names}))
}

/// La rama que nombra el final de una dirección `/tree/...`: el propio texto si es una rama; si lleva carpetas detrás
/// (`main/data/ocr`), la rama más larga que sea su comienzo; si no hay ninguna, `None` (se usa la principal). Sin lista
/// de ramas (o con la lista cortada en 100) no se puede comprobar y se deja tal cual.
pub fn resolve_branch(tail: &str, names: &[String]) -> Option<String> {
    if names.iter().any(|n| n == tail) {
        return Some(tail.to_string());
    }
    let longest = names.iter().filter(|n| tail.starts_with(&format!("{n}/"))).max_by_key(|n| n.len());
    if let Some(name) = longest {
        return Some(name.clone());
    }
    (names.is_empty() || names.len() >= 100).then(|| tail.to_string())
}

/// Quién eres en el servicio (para comprobar el token en Ajustes).
pub async fn whoami(provider: &str, gitlab_host: Option<&str>) -> Res<String> {
    let provider = if provider == "gitlab" { "gitlab" } else { "github" };
    let host = if provider == "gitlab" { clean_host(gitlab_host, "gitlab") } else { "https://github.com".into() };
    let location = Location { provider: provider.into(), host, path: String::new(), branch: None };
    let (base, token) = api(&location, gitlab_host);
    let token = token.ok_or("No hay token guardado")?;
    let me = get_json(&client()?, provider, &format!("{base}/user"), Some(&token)).await?;
    Ok(me["login"].as_str().or_else(|| me["username"].as_str()).unwrap_or_default().to_string())
}

/// Un nombre de carpeta seguro a partir de un texto (`org/nombre` → `org__nombre`).
pub fn folder_name(text: &str) -> String {
    let name: String = text.replace('/', "__").chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
    let name = name.trim_matches('.').to_string();
    if name.is_empty() { "repo".into() } else { name.chars().take(80).collect() }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// Un sufijo distinto en cada llamada (proceso, instante y contador) para ficheros temporales y carpetas sin commit.
fn unique_tag() -> String {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}-{nanos}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed))
}

/// La carpeta de una descarga: `<rama>-<commit(7)>`, así cada commit tiene la suya y bajar otra vez no pisa la que usa un
/// trabajo. Sin commit conocido, `<rama>-<tag>` con un sufijo único.
pub fn target_folder(branch: &str, commit: Option<&str>, tag: &str) -> String {
    let short: String = commit.unwrap_or_default().chars().filter(char::is_ascii_alphanumeric).take(7).collect();
    format!("{}-{}", folder_name(branch), if short.is_empty() { tag } else { &short })
}

/// Borra al salir (con éxito o con error) lo temporal que se le haya dado: ficheros o carpetas.
struct Cleanup(Vec<PathBuf>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for path in &self.0 {
            if path.is_dir() {
                let _ = std::fs::remove_dir_all(path);
            } else {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

/// Baja la rama a `repos/<servicio>/<org__nombre>/<rama>-<commit>/` y dice qué hay dentro. Si esa carpeta ya existe (el
/// mismo commit) se usa tal cual, sin bajar nada; nunca se borra una carpeta existente, porque un trabajo puede estar
/// leyendo sus imágenes.
pub async fn fetch(app: &AppHandle, provider: &str, gitlab_host: Option<&str>, input: &str, branch: Option<&str>) -> Res<Fetched> {
    let location = parse_location(provider, input, if provider == "gitlab" { gitlab_host } else { None })?;
    let branch = branch.map(str::trim).filter(|b| !b.is_empty()).map(String::from).or(location.branch.clone()).unwrap_or_else(|| "HEAD".into());
    let (base, token) = api(&location, gitlab_host);
    let http = client()?;
    let encoded = crate::hf::urlencode(&branch);
    let commit_url = if location.provider == "github" {
        format!("{base}/repos/{}/commits/{encoded}", location.path)
    } else {
        format!("{base}/projects/{}/repository/commits/{encoded}", project_id(&location.path))
    };
    let commit = get_json(&http, &location.provider, &commit_url, token.as_deref()).await.ok()
        .and_then(|c| c["sha"].as_str().or_else(|| c["id"].as_str()).map(String::from));
    // Con el commit conocido se baja ese commit, no la rama (que pudo avanzar), para que los ficheros sean los de `commit`.
    let reference = commit.as_deref().map(crate::hf::urlencode).unwrap_or(encoded);
    let archive_url = if location.provider == "github" {
        format!("{base}/repos/{}/tarball/{reference}", location.path)
    } else {
        format!("{base}/projects/{}/repository/archive.tar.gz?sha={reference}", project_id(&location.path))
    };
    let root = sub_dir(app, "repos")?.join(&location.provider).join(folder_name(&location.path.replace('/', "__")));
    std::fs::create_dir_all(&root).map_err(err)?;
    let tag = unique_tag();
    let target = root.join(target_folder(&branch, commit.as_deref(), &tag));
    if !target.is_dir() {
        let archive = root.join(format!(".bajando-{tag}.tar.gz"));
        let staging = root.join(format!(".extrayendo-{tag}"));
        let _cleanup = Cleanup(vec![archive.clone(), staging.clone()]);
        let mut response = request(&http, &location.provider, &archive_url, token.as_deref()).send().await.map_err(err)?;
        if !response.status().is_success() {
            let status = response.status().as_u16();
            return Err(match status {
                401 | 403 | 404 => "No se puede bajar el repositorio: no existe, la rama no está o es privado y falta el token (Ajustes → Repositorios).".into(),
                _ => format!("No se puede bajar el repositorio (HTTP {status})"),
            });
        }
        {
            let mut file = std::fs::File::create(&archive).map_err(err)?;
            let mut size = 0u64;
            while let Some(chunk) = response.chunk().await.map_err(err)? {
                size += chunk.len() as u64;
                if size > MAX_ARCHIVE {
                    return Err("El repositorio pasa de 2 GB: elige otro o una rama más pequeña.".into());
                }
                file.write_all(&chunk).map_err(err)?;
            }
        }
        let (archive_path, staging_path, target_path) = (archive.clone(), staging.clone(), target.clone());
        tauri::async_runtime::spawn_blocking(move || -> Res<()> {
            extract(&archive_path, &staging_path)?;
            if let Err(e) = std::fs::rename(&staging_path, &target_path) {
                // Otra descarga del mismo commit pudo llegar antes: vale su carpeta.
                if !target_path.is_dir() {
                    return Err(err(e));
                }
            }
            Ok(())
        }).await.map_err(err)??;
    }
    let summary_path = target.clone();
    let mut fetched = tauri::async_runtime::spawn_blocking(move || summarise(&summary_path)).await.map_err(err)?;
    fetched.provider = location.provider.clone();
    fetched.repo = location.path.clone();
    fetched.branch = branch;
    fetched.commit = commit;
    Ok(fetched)
}

/// ¿Un nombre que Windows no puede representar (`<>:"|?*`, control, punto o espacio al final, `CON`, `NUL`, `COM1`…)?
/// Se comprueba en todos los sistemas para que lo bajado sea igual en todos.
pub fn invalid_component(name: &str) -> bool {
    if name.chars().any(|c| c < ' ' || "<>:\"|?*".contains(c)) || name.ends_with('.') || name.ends_with(' ') {
        return true;
    }
    let stem = name.split('.').next().unwrap_or_default().trim_end().to_uppercase();
    let numbered = |prefix: &str| stem.strip_prefix(prefix).is_some_and(|n| n.len() == 1 && matches!(n.as_bytes()[0], b'1'..=b'9'));
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || numbered("COM") || numbered("LPT")
}

/// Extrae un `.tar.gz` de GitHub o GitLab en `target`, sin la carpeta de arriba que ponen los dos
/// (`org-nombre-<commit>/`). Solo ficheros y carpetas: ni enlaces ni rutas que salgan de `target`. Los nombres que
/// Windows no admite se saltan (no abortan la descarga) y se devuelven contados; lo extraído no puede pasar de 4 GB.
pub fn extract(archive: &Path, target: &Path) -> Res<u64> {
    let file = std::fs::File::open(archive).map_err(err)?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    std::fs::create_dir_all(target).map_err(err)?;
    let (mut skipped, mut total) = (0u64, 0u64);
    for entry in tar.entries().map_err(|e| format!("El archivo del repositorio no se puede leer: {e}"))? {
        let mut entry = entry.map_err(err)?;
        let kind = entry.header().entry_type();
        if !kind.is_file() && !kind.is_dir() {
            continue; // enlaces, cabeceras extendidas…
        }
        let path = entry.path().map_err(err)?.into_owned();
        let mut parts = path.components();
        parts.next(); // la carpeta de arriba
        let inner: PathBuf = parts.collect();
        if inner.as_os_str().is_empty() {
            continue;
        }
        if !inner.components().all(|c| matches!(c, Component::Normal(_))) {
            continue;
        }
        if inner.components().any(|c| c.as_os_str().to_str().map_or(true, invalid_component)) {
            skipped += 1;
            continue;
        }
        let destination = target.join(&inner);
        if kind.is_dir() {
            std::fs::create_dir_all(&destination).map_err(err)?;
            continue;
        }
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent).map_err(err)?;
        }
        let remaining = MAX_EXTRACTED - total;
        let mut out = std::fs::File::create(&destination).map_err(err)?;
        total += std::io::copy(&mut (&mut entry).take(remaining + 1), &mut out).map_err(err)?;
        if total > MAX_EXTRACTED {
            return Err("El repositorio pasa de 4 GB una vez descomprimido: elige otro o una rama más pequeña.".into());
        }
    }
    Ok(skipped)
}

/// ¿El fichero es un puntero de Git LFS (texto corto que empieza por `version https://git-lfs.github.com/spec/v1`)?
fn is_lfs_pointer(path: &Path, bytes: u64) -> bool {
    if bytes < LFS_MAGIC.len() as u64 || bytes > LFS_MAX_BYTES {
        return false;
    }
    let mut head = [0u8; LFS_MAGIC.len()];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && head == *LFS_MAGIC
}

/// Qué hay en la carpeta bajada: ficheros, tamaño, ficheros de datos, carpetas de imágenes con su texto y extensiones.
/// Una sola pasada por la lista de ficheros (sin leer ningún texto ni volver a recorrer carpetas).
pub fn summarise(dir: &Path) -> Fetched {
    let files = walk(dir);
    let present: std::collections::HashSet<&Path> = files.iter().map(PathBuf::as_path).collect();
    let mut size = 0u64;
    let mut lfs_pointers = 0u64;
    let mut counts: std::collections::HashMap<String, u64> = Default::default();
    let mut data_files = vec![];
    // Imágenes (reales, no punteros de LFS) fuera de carpetas ocultas o de dependencias, y si tienen texto al lado.
    let mut images: Vec<(&Path, bool)> = vec![];
    let skipped = |p: &Path| p.strip_prefix(dir).ok().and_then(|r| r.parent()).is_some_and(|r| r.components().any(|c| {
        let name = c.as_os_str().to_string_lossy().to_string();
        name.starts_with('.') || SKIP_DIRS.contains(&name.as_str())
    }));
    for file in &files {
        let bytes = std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);
        size += bytes;
        if skipped(file) {
            continue;
        }
        let pointer = is_lfs_pointer(file, bytes);
        if pointer {
            lfs_pointers += 1;
        }
        let extension = ext(file);
        if !extension.is_empty() {
            *counts.entry(extension.clone()).or_insert(0) += 1;
        }
        let name = file.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        let lock = name.contains("lock") || name == "package.json" || name.starts_with("tsconfig");
        if DATA_EXTENSIONS.contains(&extension.as_str()) && !lock && (extension != "json" || bytes >= 20_000) && data_files.len() < 200 {
            data_files.push(relative(dir, file));
        }
        if is_image(file) && !pointer {
            let paired = sidecar_candidates(file).iter().any(|c| present.contains(c.as_path()));
            images.push((file, paired));
        }
    }
    // Carpetas que tienen imágenes directamente; cada una cuenta las de todo su subárbol (como `image_files`).
    let mut folders: std::collections::BTreeMap<PathBuf, (u64, u64)> = images.iter().filter_map(|(image, _)| image.parent()).map(|p| (p.to_path_buf(), (0, 0))).collect();
    for (image, paired) in &images {
        let mut ancestor = image.parent();
        while let Some(folder) = ancestor {
            if let Some(count) = folders.get_mut(folder) {
                count.0 += 1;
                count.1 += u64::from(*paired);
            }
            if folder == dir {
                break;
            }
            ancestor = folder.parent();
        }
    }
    let mut image_folders: Vec<(String, u64)> = folders.iter().filter_map(|(folder, (all, paired))| {
        let pairs = if metadata_file(folder).is_some() { *all } else { *paired };
        (pairs > 0).then(|| (relative(dir, folder), pairs))
    }).collect();
    image_folders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    image_folders.truncate(50);
    let mut extensions: Vec<(String, u64)> = counts.into_iter().collect();
    extensions.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    extensions.truncate(20);
    data_files.sort();
    Fetched { path: dir.to_string_lossy().to_string(), provider: String::new(), repo: String::new(), branch: String::new(), commit: None,
              files: files.len() as u64, size_mb: (size as f64 / 1e6 * 10.0).round() / 10.0, data_files, image_folders, extensions, lfs_pointers }
}

fn relative(dir: &Path, path: &Path) -> String {
    let inner = path.strip_prefix(dir).unwrap_or(path).to_string_lossy().replace('\\', "/");
    if inner.is_empty() { ".".into() } else { inner }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repository_addresses_are_understood() {
        let gh = |input: &str| parse_location("github", input, None).unwrap();
        assert_eq!(gh("Luisbh-dev/kervyn-easy-training").path, "Luisbh-dev/kervyn-easy-training");
        assert_eq!(gh("https://github.com/org/repo.git").path, "org/repo");
        let tree = gh("https://github.com/org/repo/tree/dev");
        assert_eq!((tree.path.as_str(), tree.branch.as_deref(), tree.host.as_str()), ("org/repo", Some("dev"), "https://github.com"));
        assert_eq!(gh("git@github.com:org/repo.git").path, "org/repo");
        assert_eq!(gh("github.com/org/repo").host, "https://github.com");
        let lab = parse_location("gitlab", "https://git.empresa.com/grupo/sub/proyecto/-/tree/main", Some("git.empresa.com")).unwrap();
        assert_eq!((lab.host.as_str(), lab.path.as_str(), lab.branch.as_deref()), ("https://git.empresa.com", "grupo/sub/proyecto", Some("main")));
        assert_eq!(parse_location("gitlab", "grupo/proyecto", None).unwrap().host, GITLAB);
        assert!(parse_location("github", "solo-un-nombre", None).is_err());
        assert!(parse_location("github", "org/repo/otra", None).is_err());
        assert!(parse_location("github", "org/..", None).is_err());
        assert_eq!(folder_name("org/repo"), "org__repo");
        assert_eq!(folder_name("feature/ocr y más"), "feature__ocr_y_m_s");
        assert_eq!(project_id("grupo/sub proyecto"), "grupo%2Fsub%20proyecto");
    }

    #[test]
    fn query_strings_and_fragments_are_dropped() {
        let lab = parse_location("gitlab", "https://gitlab.com/grupo/proyecto/-/tree/main?ref_type=heads", None).unwrap();
        assert_eq!((lab.path.as_str(), lab.branch.as_deref()), ("grupo/proyecto", Some("main")));
        let readme = parse_location("github", "https://github.com/org/repo?tab=readme-ov-file", None).unwrap();
        assert_eq!((readme.path.as_str(), readme.branch), ("org/repo", None));
        let frag = parse_location("github", "https://github.com/org/repo/tree/dev#readme", None).unwrap();
        assert_eq!(frag.branch.as_deref(), Some("dev"));
    }

    #[test]
    fn branch_is_resolved_against_the_real_ones() {
        let names: Vec<String> = ["main", "feature", "feature/x"].iter().map(|n| n.to_string()).collect();
        assert_eq!(resolve_branch("main", &names).as_deref(), Some("main"));
        assert_eq!(resolve_branch("feature/x", &names).as_deref(), Some("feature/x"));
        assert_eq!(resolve_branch("main/data/ocr", &names).as_deref(), Some("main"));
        assert_eq!(resolve_branch("feature/x/data", &names).as_deref(), Some("feature/x"));
        assert_eq!(resolve_branch("noexiste", &names), None);
        assert_eq!(resolve_branch("lo-que-sea", &[]).as_deref(), Some("lo-que-sea"));
    }

    #[test]
    fn download_folders_are_per_commit() {
        assert_eq!(target_folder("feature/x", Some("abcdef1234567"), "T"), "feature__x-abcdef1");
        assert_eq!(target_folder("main", None, "123-456-7"), "main-123-456-7");
        assert_eq!(target_folder("main", Some(""), "t"), "main-t");
        assert_ne!(unique_tag(), unique_tag());
    }

    #[test]
    fn windows_invalid_names_are_detected() {
        for bad in ["what?.md", "run<1>.txt", "12:30.csv", "a|b", "con", "NUL.txt", "com1.log", "Lpt9", "fin.", "espacio ", "a\u{1}b"] {
            assert!(invalid_component(bad), "{bad}");
        }
        for good in ["train.jsonl", ".gitignore", "console.txt", "com10.txt", "com0", "ñandú.txt", "a b.md"] {
            assert!(!invalid_component(good), "{good}");
        }
    }

    #[test]
    fn archives_are_extracted_without_their_top_folder_or_escapes() {
        let dir = std::env::temp_dir().join(format!("ket-git-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("repo.tar.gz");
        {
            let encoder = flate2::write::GzEncoder::new(std::fs::File::create(&archive).unwrap(), flate2::Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            let mut add = |path: &str, body: &[u8]| {
                let mut header = tar::Header::new_gnu();
                header.set_size(body.len() as u64);
                header.set_mode(0o644);
                header.set_entry_type(tar::EntryType::Regular);
                header.set_cksum();
                builder.append_data(&mut header, path, body).unwrap();
            };
            add("org-repo-abc123/README.md", b"# Proyecto");
            add("org-repo-abc123/datos/train.jsonl", b"{\"text\": \"hola\"}\n");
            add("org-repo-abc123/ocr/a.png", b"png");
            add("org-repo-abc123/ocr/a.txt", b"texto");
            add("org-repo-abc123/node_modules/x/data.csv", b"a,b\n");
            add("org-repo-abc123/notas/que?.md", b"mala");
            add("org-repo-abc123/notas/12:30.csv", b"mala");
            add("org-repo-abc123/notas/ok.md", b"buena");
            builder.into_inner().unwrap().finish().unwrap();
        }
        let target = dir.join("main");
        assert_eq!(extract(&archive, &target).unwrap(), 2); // los dos nombres que Windows no admite se saltan
        assert!(target.join("notas").join("ok.md").is_file() && !target.join("notas").join("que?.md").exists());
        assert!(target.join("README.md").is_file() && target.join("datos").join("train.jsonl").is_file());
        let summary = summarise(&target);
        assert_eq!(summary.files, 6);
        assert_eq!(summary.data_files, vec!["datos/train.jsonl"]); // lo de node_modules no cuenta
        assert_eq!(summary.image_folders, vec![("ocr".to_string(), 1)]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lfs_pointers_are_counted_and_not_offered_as_images() {
        let dir = std::env::temp_dir().join(format!("ket-git-lfs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("raiz")).unwrap();
        std::fs::create_dir_all(dir.join("raiz").join("sub")).unwrap();
        let pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12345\n";
        std::fs::write(dir.join("raiz").join("a.png"), pointer).unwrap();
        std::fs::write(dir.join("raiz").join("a.txt"), "uno").unwrap();
        std::fs::write(dir.join("raiz").join("b.png"), b"png de verdad").unwrap();
        std::fs::write(dir.join("raiz").join("b.gt.txt"), "dos").unwrap();
        std::fs::write(dir.join("raiz").join("sub").join("c.jpg"), b"jpg").unwrap();
        std::fs::write(dir.join("raiz").join("sub").join("c.md"), "tres").unwrap();
        std::fs::write(dir.join("suelta.png"), b"png").unwrap();
        let summary = summarise(&dir);
        assert_eq!(summary.lfs_pointers, 1);
        // la raíz cuenta b y c (el subárbol, la imagen suelta no tiene texto); `raiz`, b y c; `raiz/sub`, c
        assert_eq!(summary.image_folders, vec![(".".to_string(), 2), ("raiz".to_string(), 2), ("raiz/sub".to_string(), 1)]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
