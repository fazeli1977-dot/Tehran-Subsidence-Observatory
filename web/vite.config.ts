import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  publicDir: mode === 'pages' ? 'demo-public' : false,
  build: {
    outDir: mode === 'pages' ? 'dist-pages' : 'dist',
  },
  define: {
    __TSO_STATIC_DEMO__: JSON.stringify(mode === 'pages'),
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
}))
