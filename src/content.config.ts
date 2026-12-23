import { defineCollection, z } from "astro:content";
import { glob } from "astro/loaders";

// Essays and short notes ("writing in public") share one collection; `kind` tells them apart.
const writing = defineCollection({
  loader: glob({ pattern: "**/*.{md,mdx}", base: "./src/content/writing" }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    kind: z.enum(["essay", "note"]).default("essay"),
    description: z.string().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
  }),
});

const books = defineCollection({
  loader: glob({ pattern: "**/*.{md,mdx}", base: "./src/content/books" }),
  schema: ({ image }) => z.object({
    title: z.string(),
    author: z.string(),
    finished: z.coerce.date().optional(),        // empty = currently reading
    rating: z.number().min(0).max(5).optional(), // 0–5, halves allowed
    cover: image().optional(),
    isbn: z.string().optional(),
    tags: z.array(z.string()).default([]),
    summary: z.string().optional(),               // one line for the shelf
    draft: z.boolean().default(false),
  }),
});

export const collections = { writing, books };
