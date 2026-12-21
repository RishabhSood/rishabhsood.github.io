import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import GithubSlugger from 'github-slugger';
import { toString } from 'hast-util-to-string';
import { visit, SKIP } from 'unist-util-visit';
import { learningBlocks } from './learning.mjs';
import { tikzBlocks } from './tikz.mjs';
import { mathOptions } from './math.mjs';

function wikiLinks() {
  return tree => {
    visit(tree, (node, index, parent) => {
      if (['link', 'linkReference', 'heading'].includes(node.type)) return SKIP;
      if (node.type !== 'text' || !node.value.includes('[[')) return;
      const parts = [];
      let start = 0;
      for (const match of node.value.matchAll(/\[\[([\w-]+)(#[\w-]+)?(?:\|([^\]\n]+))?\]\]/g)) {
        const [token, slug, fragment = '', label = slug.replaceAll('-', ' ')] = match;
        parts.push({ type: 'text', value: node.value.slice(start, match.index) });
        parts.push({
          type: 'link', url: `/posts/${slug}/${fragment}`,
          children: [{ type: 'text', value: label }]
        });
        start = match.index + token.length;
      }
      if (!start) return;
      parts.push({ type: 'text', value: node.value.slice(start) });
      parent.children.splice(index, 1, ...parts);
      return [SKIP, index + parts.length];
    });
  };
}

function legacyMarkdown() {
  return (tree, file) => {
    visit(tree, 'inlineMath', node => {
      // Many older notes use paired $$ on one line, including inside lists.
      if (String(file).startsWith('$$', node.position.start.offset)) {
        node.data.hProperties.className = ['math-display'];
      }
    });
    visit(tree, 'image', (node, index, parent) => {
      if (node.url.startsWith('assets/')) node.url = `/${node.url}`;
      const next = parent.children[index + 1];
      const size = next?.type === 'text' && next.value.match(/^\{:\s*(?:w|width)=["'](\d+)["'](?:\s+height=["'](\d+)["'])?\s*\}/);
      const props = { loading: 'lazy', decoding: 'async' };
      if (size) {
        props.width = Number(size[1]);
        if (size[2]) props.height = Number(size[2]);
        next.value = next.value.slice(size[0].length);
      }
      node.data = { hProperties: props };
    });
    visit(tree, (node, index, parent) => {
      if (!['blockquote', 'paragraph', 'list'].includes(node.type)) return;
      let last = node;
      while (last.children?.length) last = last.children.at(-1);
      const next = parent.children[index + 1];
      for (const text of [last, next?.type === 'paragraph' && next.children[0]]) {
        if (text?.type !== 'text') continue;
        const prompt = text.value.match(/(?:^|\n)\{:\s*\.prompt-(tip|info|warning|danger)\s*\}$/);
        if (!prompt) continue;
        node.data = { hProperties: { className: ['prompt', prompt[1]], 'data-label': prompt[1] } };
        text.value = text.value.slice(0, prompt.index);
        if (text !== last && next.children.length === 1 && !text.value) parent.children.splice(index + 1, 1);
        break;
      }
    });
    visit(tree, 'code', node => {
      if (node.lang === 'mermaid') {
        node.data = { hProperties: { className: ['language-mermaid', 'mermaid'] } };
      }
    });
  };
}

function indexSections() {
  return (tree, file) => {
    const lookup = file.data.termLookup;
    const aliases = [...lookup.keys()].sort((a, b) => b.length - a.length).map(RegExp.escape);
    const pattern = aliases.length && new RegExp(`(?<![\\p{L}\\p{N}_])(?:${aliases.join('|')})(?![\\p{L}\\p{N}_])`, 'giu');
    const slugger = new GithubSlugger();
    const sections = [{ id: '', title: '', depth: 0, text: '' }];
    const mentions = {};
    const headingMentions = {};
    function matchedTerm(value) {
      const term = lookup.get(value.toLowerCase());
      const alias = term?.aliases.find(item => item.toLowerCase() === value.toLowerCase());
      if (/^[A-Z]{1,5}s?$/.test(alias) && value !== alias) return;
      return term;
    }
    const outgoing = {};
    visit(tree, node => {
      if (/^h[1-6]$/.test(node.tagName)) {
        const raw = toString(node);
        const title = raw.trim();
        const id = node.properties.id ||= slugger.slug(raw || 'section');
        sections.push({ id, title, depth: Number(node.tagName[1]), line: node.position?.start.line, text: '' });
        if (pattern) for (const match of title.matchAll(pattern)) {
          const term = matchedTerm(match[0]);
          if (term) headingMentions[term.id] ??= id;
        }
        return SKIP;
      }
      if (node.type === 'text') sections.at(-1).text += node.value + ' ';
      if (node.tagName === 'a') {
        const target = node.properties.href?.match(/^(?:\/posts\/|\.\.\/)([\w-]+)\/?(?:#.*)?$/);
        if (target) outgoing[target[1]] ??= sections.at(-1).id;
      }
      if (['pre', 'code', 'a', 'button', 'script', 'style', 'kbd', 'self-check'].includes(node.tagName)) {
        sections.at(-1).text += toString(node) + ' ';
        return SKIP;
      }
      if (!node.children || !pattern) return;
      const children = [];
      for (const child of node.children) {
        if (child.type !== 'text') {
          children.push(child);
          continue;
        }
        let start = 0;
        for (const match of child.value.matchAll(pattern)) {
          const term = matchedTerm(match[0]);
          if (!term) continue;
          const first = !(term.id in mentions);
          mentions[term.id] ??= sections.at(-1).id;
          children.push({ type: 'text', value: child.value.slice(start, match.index) });
          children.push({
            type: 'element', tagName: 'button',
            properties: {
              type: 'button', 'data-term': term.id, 'aria-describedby': 'definition',
              ...(first && { id: `term-${term.id}` })
            },
            children: [{ type: 'text', value: match[0] }]
          });
          start = match.index + match[0].length;
        }
        children.push(start ? { type: 'text', value: child.value.slice(start) } : child);
      }
      node.children = children;
    });
    for (const section of sections) section.text = section.text.replace(/\s+/g, ' ').trim();
    Object.assign(file.data.astro.frontmatter, { sections, mentions, headingMentions, outgoing, terms: file.data.definitions });
  };
}

const element = (tagName, properties, children) => ({ type: 'element', tagName, properties, children });
const text = value => ({ type: 'text', value });
const whitespace = node => node.type === 'text' && !node.value.trim();

function formatBlocks() {
  return tree => {
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName !== 'p' || parent.tagName === 'figure') return;
      const children = node.children.filter(child => !whitespace(child));
      const image = children.find(child => child.tagName === 'img');
      if (!image) return;
      const after = children.slice(children.indexOf(image) + 1);
      if (after.length > 1 || (after.length && after[0].tagName !== 'em')) return;
      let caption = after[0]?.children;
      if (!caption && image.properties.title) caption = [text(image.properties.title)];
      // Chirpy captions may be on the next line or in their own paragraph.
      if (!caption) {
        let next = index + 1;
        while (parent.children[next] && whitespace(parent.children[next])) next++;
        const candidate = parent.children[next];
        if (candidate?.tagName === 'p' && candidate.children.length === 1 && candidate.children[0].tagName === 'em'
            && /^fig(?:ure)?\.?\s+\d/i.test(toString(candidate).trim())) {
          caption = candidate.children[0].children;
          parent.children.splice(index + 1, next - index);
          while (parent.children[index + 1]) {
            let line = index + 1;
            while (parent.children[line] && whitespace(parent.children[line])) line++;
            const detail = parent.children[line];
            if (detail?.tagName !== 'p' || detail.children.length !== 1 || detail.children[0].tagName !== 'em'
                || !/^\((?:top|bottom|left|right) figure\)/i.test(toString(detail))) break;
            caption.push(element('br', {}, []), ...detail.children[0].children);
            parent.children.splice(index + 1, line - index);
          }
        }
      }
      const before = node.children.slice(0, node.children.indexOf(image));
      const figure = element('figure', { className: ['illustration'] }, [image]);
      if (caption) figure.children.push(element('figcaption', {}, caption));
      if (before.some(child => !whitespace(child))) {
        node.children = before;
        parent.children.splice(index + 1, 0, figure);
      } else {
        parent.children[index] = figure;
      }
    });
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName === 'table') {
        parent.children[index] = element('div', { className: ['table-scroll'], tabIndex: 0, role: 'region', 'aria-label': 'Table' }, [node]);
        return SKIP;
      }
      if (node.tagName !== 'pre' || node.children[0]?.tagName !== 'code') return;
      const classes = node.children[0].properties.className || [];
      if (classes.some(name => ['mermaid', 'math-display', 'language-math'].includes(name))) return;
      const language = node.properties['data-language'] || node.properties.dataLanguage || 'text';
      const label = element('div', { className: ['code-bar'] }, [text(language)]);
      parent.children[index] = element('div', { className: ['listing'] }, [label, node]);
      return SKIP;
    });
  };
}

export const highlighting = {
  syntaxHighlight: { type: 'shiki', excludeLangs: ['mermaid'] },
  shikiConfig: {
    themes: { light: 'vitesse-light', dark: 'vitesse-dark' },
    defaultColor: false,
    langAlias: { cuda: 'cpp' }
  }
};

export function markdownConfig({ deferTikz = false } = {}) {
  return {
    smartypants: false,
    remarkPlugins: [remarkMath, learningBlocks, [tikzBlocks, { defer: deferTikz }], legacyMarkdown, wikiLinks],
    rehypePlugins: [
      formatBlocks,
      indexSections,
      [rehypeKatex, mathOptions]
    ]
  };
}

export const markdown = markdownConfig();
