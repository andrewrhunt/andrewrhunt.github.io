# andrewrhunt.me

Personal site: writing, book reviews, resume. [Astro](https://astro.build), hosted free on GitHub Pages.

## Writing and publishing

- **In the browser or on a phone:** go to `andrewrhunt.me/admin`, sign in with a GitHub token, write, and
  press Publish. That commits to `master`, and the site rebuilds in about a minute.
- **As files:** add a Markdown file to `src/content/writing/` (essays and notes) or `src/content/books/` (reviews),
  commit, push. Front matter fields are defined in `src/content.config.ts`.
- `draft: true` keeps something off the live site but visible in `npm run dev`.

## Local

`npm install`, then `npm run dev` (preview at localhost:4321) or `npm run build`.

## Resume

The PDF lives in [andrewrhunt/resume](https://github.com/andrewrhunt/resume): every change builds a new release, and the resume page links to the latest one.
