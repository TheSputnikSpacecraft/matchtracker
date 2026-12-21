import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Relative asset paths, so the replay site also works from a sub-folder (e.g. GitHub Pages).
  base: "./",
  server: {
    host: "127.0.0.1",
    // Send API calls to the Python server, so the browser sees a single site.
    proxy: { "/api": { target: "http://127.0.0.1:8000", ws: true } },
  },
});
