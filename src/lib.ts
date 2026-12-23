import { getCollection } from "astro:content";

export const SITE = {
  name: "Andrew Hunt",
  description: "Andrew Hunt: compensation engineer at Pave, in Queens. Writing, book reviews and notes.",
  email: "hunt.andrew.r@gmail.com",
  github: "https://github.com/andrewrhunt",
  linkedin: "https://www.linkedin.com/in/andrewrhunt/",
};

const live = (d: { data: { draft: boolean } }) => import.meta.env.DEV || !d.data.draft;

export async function writing(kind?: "essay" | "note") {
  const all = (await getCollection("writing", live)).filter((p) => !kind || p.data.kind === kind);
  return all.sort((a, b) => +b.data.date - +a.data.date);
}

export async function books() {
  const all = await getCollection("books", live);
  return all.sort((a, b) => +(b.data.finished ?? new Date(8.64e15)) - +(a.data.finished ?? new Date(8.64e15)));
}

export const ymd = (d: Date) => d.toISOString().slice(0, 10);
export const stars = (r?: number) =>
  r == null ? "" : "★".repeat(Math.floor(r)) + (r % 1 ? "½" : "") + "☆".repeat(5 - Math.ceil(r));
export const minutes = (body = "") => Math.max(1, Math.round(body.split(/\s+/).length / 230));
