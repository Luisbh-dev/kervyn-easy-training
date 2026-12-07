// Sin consola aparte en Windows (versión de publicación).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

/// ¿Es una GPU NVIDIA la que dibuja la pantalla? Primero la tarjeta de arranque (`boot_vga`); sin ese dato, si el
/// módulo `nvidia_drm` está cargado.
#[cfg(target_os = "linux")]
fn nvidia_drives_display() -> bool {
    let read = |path: &std::path::Path| std::fs::read_to_string(path).map(|t| t.trim().to_string()).ok();
    let mut found_boot_vga = false;
    if let Ok(cards) = std::fs::read_dir("/sys/class/drm") {
        for card in cards.flatten() {
            let name = card.file_name().to_string_lossy().to_string();
            // solo `cardN`, no `cardN-HDMI-A-1`
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let device = card.path().join("device");
            let Some(boot_vga) = read(&device.join("boot_vga")) else { continue };
            found_boot_vga = true;
            if boot_vga == "1" && read(&device.join("vendor")).as_deref() == Some("0x10de") {
                return true;
            }
        }
    }
    !found_boot_vga && std::path::Path::new("/sys/module/nvidia_drm").exists()
}

fn main() {
    // WebKitGTK con el controlador de NVIDIA deja la ventana en blanco con el renderizador DMABUF (como evita el
    // parche de Debian/Ubuntu); si el usuario ya eligió, se respeta
    #[cfg(target_os = "linux")]
    {
        use std::env::var_os;
        let chosen = var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_some() || var_os("WEBKIT_FORCE_DMABUF_RENDERER").is_some();
        if !chosen && nvidia_drives_display() {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1"); // aún no hay otros hilos
        }
    }
    ket_app_lib::run()
}
