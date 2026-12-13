import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const target = loadEnv(mode, ".", "COACH_DJANGO_URL").COACH_DJANGO_URL ?? "http://127.0.0.1:8000";
  const backend = { target, changeOrigin: false };
  const proxy = { "/api": backend, "/accounts": backend, "/admin": backend, "/static": backend };
  return {
    server: { host: "127.0.0.1", strictPort: true, proxy },
    preview: { host: "127.0.0.1", strictPort: true, proxy },
  };
});
