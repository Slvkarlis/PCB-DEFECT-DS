import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The build goes straight into app/static, which FastAPI serves (index.html at "/", files under /assets).
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../app/static", emptyOutDir: true, assetsDir: "assets" },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
