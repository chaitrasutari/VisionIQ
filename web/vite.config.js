import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Relative asset paths, so the build works wherever it is served from.
  base: "./",
  server: { port: 5173 },
  build: { chunkSizeWarningLimit: 1200 },
});
