import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import pkg from "./package.json";

// Tauri espera el servidor de desarrollo en un puerto fijo y sin limpiar la consola.
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  // la versión que se ve en la barra lateral sale de package.json
  define: { __APP_VERSION__: JSON.stringify(pkg.version) },
  server: { port: 1420, strictPort: true, watch: { ignored: ["**/src-tauri/**", "**/engine/**"] } },
  envPrefix: ["VITE_", "TAURI_ENV_"],
  build: { target: "es2021", sourcemap: false, chunkSizeWarningLimit: 900 },
});
