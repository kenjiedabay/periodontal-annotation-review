import { defineConfig } from 'vite';
export default defineConfig({
    // ... your other plugins/settings
    server: {
        port: 5173,
        host: '0.0.0.0', // ◄ 1. Expose Vite to local and external network interfaces
        strictPort: true,
        cors: true, // ◄ 2. Allow cross-origin requests
        allowedHosts: true, // ◄ 3. Allow all tunnel host domains
        proxy: {
            '/api': {
                target: 'http://127.0.0.1:8000',
                changeOrigin: true,
            },
        },
    },
    preview: {
        host: '0.0.0.0',
        allowedHosts: true,
        proxy: {
            '/api': {
                target: 'http://127.0.0.1:8000',
                changeOrigin: true,
            },
        },
    }
});
