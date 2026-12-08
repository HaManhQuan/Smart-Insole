import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180,          // tránh 5173 (cổng mặc định của Vite, project khác trên máy cũng dùng)
    strictPort: true,    // cổng bận → báo lỗi, không tự nhảy sang cổng khác (CORS sẽ chặn cổng lạ)
    proxy: {
      // ws: true để proxy cả WebSocket /api/v1/ws/session/{id}
      '/api': { target: 'http://localhost:8100', ws: true },
    }
  }
})
