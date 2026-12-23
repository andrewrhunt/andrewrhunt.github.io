import { defineConfig } from "astro/config";
import sitemap from "@astrojs/sitemap";

export default defineConfig({
  site: "https://andrewrhunt.me",
  integrations: [sitemap()],
  markdown: { shikiConfig: { theme: "monokai" } },
  // old Jekyll URLs keep working
  redirects: {
    "/2021/01/21/Underdogs": "/writing/underdogs",
    "/2020/09/04/intro": "/writing/intro",
  },
});
