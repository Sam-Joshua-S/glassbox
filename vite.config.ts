import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  worker: {
    format: "es",
  },
  build: {
    rollupOptions: {
      output: {
        // Vendor code lives in stable, separately cached chunks so app deploys
        // don't invalidate React / icon downloads for returning visitors.
        manualChunks(id: string) {
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(react|react-dom|scheduler)\//.test(id)) return "react-vendor";
          if (id.includes("node_modules/lucide-react/")) return "lucide-icons";
          return undefined;
        },
      },
    },
  },
});
