// Sin consola aparte en Windows (versión de publicación).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    ket_app_lib::run()
}
