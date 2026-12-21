import { execFileSync } from 'node:child_process';
import { noteSlug } from './note-paths.mjs';
import { organizeChapters } from './chapters.mjs';

const files = import.meta.glob('/_posts/**/*.{md,mdx}', { eager: true });
const slugs = new Set();
const readingMinutes = words => Math.ceil(words / 210);
export const notes = Object.entries(files).map(([file, { frontmatter, Content }]) => {
  const folder = file.slice('/_posts/'.length).split('/').slice(0, -1).join('/');
  const slug = noteSlug(file);
  const { title, description, featured, date, tags = [], categories = [], sections, mentions, terms, outgoing,
    parent, order, chapterDepth } = frontmatter;
  if (!title || !description || !Number.isFinite(Date.parse(date)) || !sections || !mentions ||
      !Array.isArray(tags) || !Array.isArray(categories) || !/^[\w-]+$/.test(slug) || slugs.has(slug)) {
    throw new Error(`Invalid metadata or duplicate slug in ${file}`);
  }
  slugs.add(slug);
  const updated = execFileSync('git', ['log', '-1', '--format=%cI', '--', file.slice(1)], { encoding: 'utf8' }).trim();
  const words = sections.reduce((count, s) => count + (s.text ? s.text.split(/\s+/).length : 0), 0);
  return {
    slug, folder, href: `/posts/${slug}/`, Content, title, description, featured, tags, categories, sections, mentions, terms, outgoing,
    date: new Date(date), updated, words, minutes: readingMinutes(words), parent, order, chapterDepth,
    headingMentions: frontmatter.headingMentions
  };
}).sort((a, b) => b.date - a.date);

export const roots = organizeChapters(notes);

// Browse by collection, including topics that only appear on a child page.
export const listings = roots.map(root => {
  if (!root.series) return root;
  const pages = [root, ...notes.filter(note => note.parent && note.series === root.series)];
  const words = pages.reduce((sum, page) => sum + page.words, 0);
  return {
    ...root, words, minutes: readingMinutes(words),
    tags: [...new Set(pages.flatMap(note => note.tags))],
    categories: [...new Set(pages.flatMap(note => note.categories))]
  };
});

const definitions = new Map();
for (const note of notes) {
  for (const term of note.terms) {
    const source = term.from || note.slug;
    const id = term.global ? `global:${term.id}` : `local:${source}:${term.id}`;
    if (!definitions.has(id)) definitions.set(id, { id, term, source, references: [] });
    const entry = definitions.get(id);
    if (entry.source !== source) throw new Error(`Duplicate global definition "${term.id}" in ${entry.source} and ${source}.`);
    if (!term.from || term.id in note.mentions || term.id in note.headingMentions) {
      entry.references.push({ title: note.title, href: termLink(note, term), slug: note.slug });
    }
  }
}
export const glossary = [...definitions.values()].sort((a, b) => a.term.name.localeCompare(b.term.name));

export function connections(note) {
  return notes.filter(n => n !== note).map(other => ({
    note: other,
    backlink: note.slug in other.outgoing,
    linksTo: other.slug in note.outgoing,
    shared: note.terms.filter(term => other.terms.some(candidate =>
      candidate.id === term.id && (candidate.from || other.slug) === (term.from || note.slug)))
  })).filter(c => c.backlink || c.linksTo || c.shared.length)
    .sort((a, b) => Number(b.backlink || b.linksTo) - Number(a.backlink || a.linksTo) || b.shared.length - a.shared.length);
}

export function termLink(note, term) {
  const id = term.id in note.mentions ? `term-${term.id}` : note.headingMentions[term.id];
  return note.href + (id ? `#${id}` : '');
}

export const formatDate = date => new Date(date).toLocaleDateString('en-GB', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'Asia/Kolkata'
});
export const key = name => name.toLowerCase().replace(/[ _]+/g, '-');
export const label = name => name.replaceAll('_', ' ');
export const folderLink = folder => folder ? `/notes/?folder=${encodeURIComponent(folder)}#library` : '/notes/#library';
