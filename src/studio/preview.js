import { createMarkdownProcessor, parseFrontmatter } from '@astrojs/markdown-remark';
import { markdownConfig, highlighting } from '../lib/markdown.mjs';
import { renderTikz } from '../lib/tikz.mjs';

const processor = createMarkdownProcessor({ ...markdownConfig({ deferTikz: true }), ...highlighting });

export async function GET() {
  const { notes } = await import('../lib/library.mjs');
  return Response.json(notes.map(({ slug, title, sections }) => ({
    slug, title, sections: sections.filter(section => section.id).map(({ id, title }) => ({ id, title }))
  })));
}

export async function POST({ request }) {
  const source = await request.text();
  const params = new URL(request.url).searchParams;
  try {
    if (params.has('tikz')) return Response.json({ src: await renderTikz(source) });
    return await preview(source, params.has('outline'));
  } catch (error) {
    return Response.json({ error: error.reason || error.message }, { status: 422 });
  }
}

async function preview(source, outlineOnly) {
  const { content, frontmatter } = parseFrontmatter(source);
  // Never execute a draft as JavaScript. MDX components run only after author review.
  const body = content
    .replace(/^import .+ from ['"].+['"];?[ \t]*$/gm, '')
    .replace(/^<Manim scene="(\w+)" caption="[^"]*" \/>$/gm,
      '<video controls src="/assets/scenes/$1.mp4"></video>')
    .replace(/^<([A-Z]\w*)\b[^>]*\/>$/gm, '> Interactive component: `$1`');
  const offset = source.split('\n').length - content.split('\n').length;
  // Keep parser diagnostics and the outline on the same lines as the editor.
  const { code, metadata } = await (await processor).render('\n'.repeat(offset) + body, { frontmatter });
  const outline = metadata.frontmatter.sections.slice(1).map(({ id, title, line, depth }) => ({
    id, title, depth, line
  }));
  if (outlineOnly) return Response.json({ outline });
  return Response.json({ title: frontmatter.title, code, outline, terms: metadata.frontmatter.terms });
}
