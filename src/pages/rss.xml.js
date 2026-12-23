import rss from "@astrojs/rss";
import { writing, books, SITE } from "../lib";

export async function GET(context) {
  const items = [
    ...(await writing()).map((p) => ({ title: p.data.title, pubDate: p.data.date, description: p.data.description, link: `/writing/${p.id}/` })),
    ...(await books()).filter((b) => b.data.finished).map((b) => ({ title: `Review: ${b.data.title} by ${b.data.author}`, pubDate: b.data.finished, description: b.data.summary, link: `/books/${b.id}/` })),
  ].sort((a, b) => b.pubDate - a.pubDate);
  return rss({ title: SITE.name, description: SITE.description, site: context.site, items });
}
