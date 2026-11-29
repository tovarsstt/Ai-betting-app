import path from "path"
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    // Wi-Fi access (phone testing) only when APP_TOKEN is set: this proxy forwards to the API, so an open UI port is an open API
    host: Boolean(process.env.APP_TOKEN || loadEnv(mode, __dirname, '').APP_TOKEN),
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:3001',
        changeOrigin: true
      }
    }
  }
}))
