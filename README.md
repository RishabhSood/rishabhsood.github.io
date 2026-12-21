# encode.rs

Static portfolio and connected technical notes, built with Astro for GitHub Pages.
Use Node.js 24 (or the included VS Code dev container).

```sh
npm ci
npm run dev
```

Open http://localhost:4321/ and choose **Studio** in the header. The button,
editor and preview endpoint only exist under `npm run dev`, not in the static
build or `npm run preview`. Keep the development server on localhost.

On mobile, the homepage gives the particle artwork and wordmark their own space
above the biography and touch-sized links. **Pause motion** stops the artwork;
the system's reduced-motion preference starts it paused.

Internal page links play a brief wordmark and particle-wave transition while
the browser navigates normally. It skips same-page jumps, downloads and Studio.
The system's reduced-motion preference disables the splash.

## Local Studio

- Studio opens on a start screen, not a sample draft. Choose **Edit existing**
  to browse the active posts folder. The repository's `_posts` tree is
  available without granting folder access. The sun/moon button switches the
  editor and preview together and shares your saved theme with the public site.
- In Chrome or Edge, open **Studio settings** and choose **Connect project**
  to grant access to the repository root containing `_posts` and drawing assets.
  Alternatively, **Choose posts folder** makes any local notes folder the
  Studio root. This browser remembers the choice. If access expires, choose
  **Reconnect** or use **Forget folder** in settings to return to the default
  tree. These settings do not change what gets published.
- **Start a new note** (or **New** while editing) asks for a title and
  description. Check the date and suggested URL slug, select Markdown or
  MDX, and optionally specify a nested folder, categories and tags.
  **Create note** writes `YYYY-MM-DD-slug.md` or `.mdx` under the connected
  posts root and opens it with just the front matter. Without folder access,
  **Start draft** keeps it in the editor until you save it yourself.
- Open a file from the connected tree to edit it in place.
  **Save** (Ctrl/Cmd+S) updates the open file. **Save as** (Ctrl/Cmd+Shift+S)
  accepts a path relative to the selected posts root, e.g. `Math/Linear Algebra/bases.md`.
  Missing folders are created on save. A new filename must give a unique slug.
  Without folder access, use **Open file** and the browser's save picker or
  move the downloaded copy to `_posts` manually. Saving does not publish.
- Select text and use the Markdown tools, Ctrl/Cmd+F to find, or the outline to
  jump to headings. **Heading** sets the current line to H1 through H6 or
  back to a paragraph. **Link note** searches saved notes by title or slug.
  Optionally search the selected note's headings by title or anchor, then
  click a result or use the arrow keys and Enter. Leave **Section** blank
  for a whole-note link. Selected editor text becomes the suggested label.
  Drag the divider or switch to source or preview only.
  **Table** builds an editable Markdown table. **Image** inserts an existing
  asset path with alt text and an optional caption.
- **LaTeX** on the right of the toolbar searches local, rendered examples
  by command or concept, e.g. `\frac`, `gradient` or `matrix`. Filter by
  category, **Copy** the raw code, or **Insert** it at the current selection.
  Enter inserts the first result. In prose Studio adds math delimiters;
  inside an equation it inserts just the example. Escape closes the panel.
- **Mermaid** inserts a flowchart, sequence or state diagram into the live
  preview. For a drawing, open **Excalidraw** and enter a stem like
  `gpu/scheduler`. With the project root connected, **Save scene** writes
  `scenes/diagrams/gpu/scheduler.excalidraw`. **Export PNG & insert** saves
  both that scene and `assets/posts/gpu/scheduler.png`, then opens the caption
  form. Click the preview image or **Edit drawing** to reopen a matching scene.
  It fits the viewport automatically; use **Fit drawing** to recenter it.
  Choose **Update drawing** to replace both files without inserting a second
  image. You can also **Connect project** inside Excalidraw. Without a project,
  download the scene and PNG separately, move them to those matching paths,
  and use **Open scene** to edit. The static site publishes only the PNG.
- The preview sends text to the local development server, uses local assets
  and does not execute MDX imports. Check interactive components in the
  actual note after saving. Only build trusted MDX and Python code.

### Optional Azure writing assistant

1. Open **Studio settings → Configure Azure assistant** on localhost. Paste
   the Foundry project or Responses URL to fill the resource and project,
   or enter their names separately. Enter the resource API key.
2. **Fetch deployments** queries the project when you click it. Choose a
   deployment supporting streaming Responses. If listing requires additional
   permissions, enter the deployment name (not the base model ID) manually.
   **Save connection** stores the settings locally, without calling the model.
   Deployment lookup uses the project; inference uses the same resource's
   direct `/openai/v1/responses` endpoint, with no automatic paid retries.
3. Choose **Assist → Ask**. Selected text appears as a removable chip like
   `gradient-descent:81-140` (inclusive source lines). Type `@` or click
   **@** to search the open note, its headings and the active folder's notes.
   Use arrows and Enter or Tab to attach a result. The mention stays in
   your prompt (e.g. `Match the style of @gradient-descent`) and the chip
   confirms what's attached. Delete the last mention to detach a reference,
   or remove its chip to clear all its mentions. A heading includes its
   subsections. The open note includes unsaved edits. No chip means no
   source text is attached. Enter sends; Shift+Enter adds a line. **Stop**
   cancels the request. Azure may still bill for work already done.
4. Select source text and press **Ctrl/Cmd+K** for **Edit**.
   Review the original and proposed Markdown, then **Apply edit** or
   **Discard**. An edit is one undoable change, not a save. If you change
   the source before applying, request a fresh edit. Check generated MDX
   before saving or building it.

In both modes, **Effort** sets how much reasoning the model uses. **Default**
leaves it to the deployment. Higher levels can take longer and cost more;
reasoning and the answer share the 8,192-token output limit. **Summary**
is off by default. Choose **Auto** or **Detailed** to request a collapsible
reasoning summary. Azure may stream it, return it at the end, or omit it.
This is a public summary, not private reasoning. It never becomes part of
an edit or chat history sent back to Azure. Supported options vary by model.

The local server owns `.studio/.env.local`, a gitignored, plaintext file
separate from Astro's environment. Keep it private. Leave the key blank to
reuse it for the same resource, enter a replacement to rotate it locally,
or **Forget connection** to remove the file. Keep Studio on loopback.
Neither the assistant route nor its settings ship with the static site.

Sending an instruction shares the chosen text with Azure, not the note tree.
Ask includes up to four prior questions and replies, not their original
attachments. References added with `@` clear after a successful answer.
The selection chip follows the active selection. Edits can use attached
references but only replace the selection. Clear chat or switch notes to
discard the in-memory conversation. Requests use `store: false`; Azure's
own service data policies still apply.

## Writing

Put `.md` and `.mdx` files anywhere under `_posts`, including nested folders.
The library builds the folder tree automatically. Parent folders include their
descendants. Folders and topics are independent. For example,
`_posts/Georgia Tech/2026-10-14-cs7295-gpu-hw-sw.md`
publishes to `/posts/cs7295-gpu-hw-sw/`. Moving it does not change the URL.

The Tags and Categories indexes use `tags` and `categories` from front matter.
Search tags by name or sort by note count. Category cards link to the three
most recent notes in each category. Counts and previews treat each collection
as one note, including when a tag appears only on a child page.
Use unique, case-preserving filenames with letters, digits, hyphens and
underscores, optionally prefixed by `YYYY-MM-DD-`. Update relative MDX imports
after moving a file.

```md
---
title: "A short note"
date: "2026-12-15"
description: "What this note explains."
categories: [Computer Systems]
tags: [gpu, hardware]
---

## First principles

A CUDA block of $T$ threads occupies this many warps:

$$
W = \lceil T / 32 \rceil
$$

[[cs7295-gpu-hw-sw#gpu-warp-scheduling|Read about GPU warp scheduling]].

```

- Add a short `featured:` sentence to the front matter to include an essay on
  the homepage.
- Edit the public biography, career and education in `_tabs/about.md`. Experience
  renders this Markdown directly and search indexes each `<article>`. Keep its
  `id` stable for incoming links. The first Career entry's `<h3>` supplies the
  current role for the homepage and site metadata; keep the introduction in sync.
  Use transparent organization marks from `assets/img/experience/`.
- Use `[[slug]]`, `[[slug|text]]` or `[[slug#heading|text]]`. Direct Markdown
  links to `/posts/slug/` also create backlinks. In the note map, switch
  between **All connections**, **Note links** (solid) and **Shared definitions**
  (dotted). Select a shared term to jump to its first mention in the other
  note, or to the note itself if it only declares the term. Use Ctrl/Cmd+K
  to search.
- Save sections and resume reading
  in the same browser; clearing local site data removes these records.
- Fenced `mermaid` diagrams,
  legacy prompt blocks, image width annotations and `/assets/posts/` paths
  work in Markdown. Use `\$` for currency. For multiline equations put both
  `$$` delimiters on lines of their own.
- Use `![Alt text](/assets/posts/gpu/example.png "Optional caption")`.
  A legacy italic caption on the next line also works. Click a note image
  or press Enter when focused to enlarge it. Use Left/Right to browse,
  Zoom in for detail and Escape to return to the article.

### Chapters and standalone notes

Leave the front matter as above for one continuous article. For a course,
choose **one** of these formats:

- **One file:** add `chapterDepth: 3` to start a chapter at each `###`
  heading. Use `2` for `##`, and so on. Use at least two headings at the
  chosen level, outside lists and quotes. Shallower headings group chapters
  in the sidebar; their introductory text belongs to the first chapter in
  the group. The reader opens in chapter view. **Read all** restores the
  continuous article without changing the file, URL or section IDs.
- **Separate pages:** create the introductory note normally. In each child
  note, set `parent: an-introduction-to-quantum-computing` (the parent's
  filename slug) and optionally `order: 1`. These are also **Parent note**
  and **Chapter order** in Studio's new-note dialog. Children can have
  children. Siblings sort by positive integer order, then title, with
  unordered pages last. The introduction gets a chapter index. Every page
  keeps its own URL. Library folders, topics, tags and categories show one
  card per collection or standalone note. The collection uses its root's
  folder and includes tags and categories from its chapters. Reading time
  counts the overview and all descendants together at 210 words per minute,
  rounding up once. The chapter count excludes the overview but includes
  nested chapters. Each chapter still shows its own reading time. Search and
  bookmarks still link to individual chapters. The collection's **Continue**
  link opens the most recently saved reading position.

Use **Chapters** on the left, **On this page** on the right, or the previous
and next links below the text. On small screens the two navigation buttons
open drawers from opposite sides. Section links, definition links and saved
bookmarks open the containing chapter directly.

### LaTeX diagrams

Use **TikZ** in Studio to insert an editable example, or write a `tikz` fence
in Markdown or MDX. Text after `tikz` becomes the caption and image description.

````md
```tikz An action moves the system from one state to the next.
\begin{tikzpicture}[>=Stealth]
  \node[draw,circle] (a) {$s_t$};
  \node[draw,circle,right=2cm of a] (b) {$s_{t+1}$};
  \draw[->,thick] (a) -- node[above] {$a_t$} (b);
\end{tikzpicture}
```
````

Studio requests the text and outline immediately on open, then fills in
TikZ diagrams independently. Edits refresh after a short typing pause.
The local dev server and static build use the same
[Node-TikZJax](https://github.com/prinsss/node-tikzjax) WebAssembly worker.
The first render loads TeX; unchanged diagrams are cached in memory.
No system TeX installation or external rendering service is needed. Readers
get a self-contained SVG image with embedded fonts and gallery zoom, not a
TeX runtime. Studio shows errors at the affected diagram with its source
line number, keeping the rest of the preview readable. Errors stop publication.

Use one `tikzpicture` per fence, without `\documentclass` or `\begin{document}`.
`arrows.meta`, `calc` and `positioning` are preloaded. Put optional declarations
such as `\usepackage{pgfplots}` above the picture. Only packages and libraries
bundled with Node-TikZJax are available. A diagram has 12 seconds to compile
once the engine is ready. After compilation, the required local fonts are read
asynchronously and embedded in the SVG, separately from the TeX time limit.
Regular equations still use KaTeX.

### Definitions and imports

Use **Definitions** to insert an editable YAML block anywhere in Markdown or
MDX. A declaration is not printed. It marks every matching occurrence in the
note's prose, even earlier in the note, excluding headings, links, code and
math. Hover, focus or tap a term to read it. Short uppercase acronyms are
case sensitive. The first occurrence is the search target.

````md
```definition
term: Thread block
aliases: [thread blocks]
meaning: A group of CUDA threads that can cooperate through shared memory.
```
````

`full:` is an optional expansion. The ID defaults to the lowercased name with
words joined by hyphens. Set `id:` explicitly for symbolic terms. Definitions
are local by default. To reuse another saved note's declarations, import by
filename slug and ID. To make a definition available by ID in the shared
glossary, add `global: true` to its declaration and save the note:

````md
```definition
term: Qubit
full: Quantum bit
aliases: [qubits, quantum bits]
meaning: A two-level quantum system.
global: true
```
````

`glossary` is a lookup of all `global: true` declarations in saved notes, not
a separate file to maintain. Add or change a term in the note that explains
it. Keep its ID stable when renaming it (`id: bellman` for *Bellman equation*,
for example). A global ID must be unique across the site.

Promotion **does not** annotate other notes automatically. Import only the
terms needed in each other note. Imports do not re-export other imports.

````md
```import-definitions
from: cs7295-gpu-hw-sw
terms: [thread-block]
```

```import-definitions
from: glossary
terms: [gpu, sm, warp, qubit]
```
````

**Notes → Definitions** lists every definition without displaying authoring
scope. Search by name, expansion, alias or meaning, or filter by note.
The links under a definition lead to its first occurrence in each relevant
note, falling back to the matching heading or the declaring note itself.

Unresolved imports, duplicate IDs and conflicting aliases are reported in
preview and fail the build. Two notes connect when they share an explicit
definition from the same source. Independent local definitions with identical
names do not create a connection.

### Quizzes

The **Quiz** menu inserts a working example. Edit the YAML directly and
test the answers in the preview. Quote strings containing `: ` or `#`.

````md
```quiz
type: multi
question: Which numbers are powers of two?
options: [8, 10, 16, 24]
answer: [8, 16]
explanation: Both 8 and 16 are powers of two.
```
````

- `single`: list `options` and use one option's value as `answer`, not its index.
- `multi`: list all correct values. Order does not matter; partial or extra choices fail.
- `numeric`: use a number. Comparison is exact unless you add a non-negative
  absolute `tolerance`, for example `0.005` for rounding to two decimals.
- `keyword`: quote the answer as text. The entire answer must match, ignoring
  case and surrounding whitespace.

`explanation` is optional. Self-checks are graded in the browser, not stored
or sent anywhere. Answers are part of the static page.

## Manim

To create new clips, install `uv` and the
[Manim prerequisites](https://docs.manim.community/en/stable/installation/uv.html).
TeX-based scenes also require a local LaTeX installation.

```sh
npm run scene -- scenes/vectors.py VectorAddition
```

Replace the example path and class name with your own. Commit the Python
source and the rendered `assets/scenes/VectorAddition.mp4` together.
In MDX, import `src/components/Manim.astro` relative to your note and use
`<Manim scene="VectorAddition" caption="Describe the motion." />`.
The browser and Pages build do not require Python.

## Publishing

The résumé viewer and its download both use `assets/info/cv_rishabh.pdf`.
Replace that file to update the résumé; no external project link is needed.

```sh
npm run build
npm test
npm run preview
```

Tests check production links, anchors, math and learning blocks. The GitHub Actions
workflow publishes `dist` on pushes to `main` or `master` after the tests pass.
Use GitHub Actions as the Pages source. The historical `/about/` URL redirects
to `/experience/`. The old Jekyll output is not used.
