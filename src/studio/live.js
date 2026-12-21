import { enhanceProse, renderDiagrams } from '../scripts/prose.js';
import { bindDefinitions } from '../scripts/definitions.js';

const frame = document.querySelector('#preview');
const status = document.querySelector('#preview-status');
const outline = document.querySelector('#headings');
const ready = new Promise(resolve => frame.addEventListener('load', resolve, { once: true }));
frame.srcdoc = `<!doctype html><html lang="en" data-theme="${document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'}">
<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data: blob:; media-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; base-uri 'none'; form-action 'none'">
<link rel="stylesheet" href="/src/studio/paper.css"><body><h1></h1><article class="prose"></article></body></html>`;

const root = document.documentElement;
function syncTheme() {
  frame.contentDocument.documentElement.dataset.theme = root.dataset.theme;
}
ready.then(() => {
  syncTheme();
  new MutationObserver(syncTheme).observe(root, { attributeFilter: ['data-theme'] });
});

const diagrams = new Map();
async function requestTikz(source) {
  const response = await fetch('/studio/preview/?tikz', { method: 'POST', body: source });
  if (response.status === 422) throw new Error((await response.json()).error);
  if (!response.ok) throw new Error(`Diagram request failed (${response.status}).`);
  return (await response.json()).src;
}

async function fillTikz(slot, signal) {
  const { tikz, line } = slot.dataset;
  // A later edit can reuse an in-flight compile, but never update an obsolete preview.
  const result = diagrams.get(tikz) ?? requestTikz(tikz);
  diagrams.set(tikz, result);
  if (diagrams.size > 40) diagrams.delete(diagrams.keys().next().value);
  try {
    const src = await result;
    if (signal.aborted) return;
    const image = slot.ownerDocument.createElement('img');
    image.alt = slot.parentElement.querySelector('figcaption')?.textContent || 'TikZ diagram';
    image.src = src;
    slot.replaceWith(image);
  } catch (error) {
    if (diagrams.get(tikz) === result) diagrams.delete(tikz);
    if (signal.aborted) return;
    slot.className = 'diagram-error';
    slot.textContent = `TikZ at line ${line}: ${error.message}`;
  }
}

let timer, pending, dispose;
export let previewHeadings = [];
export function updatePreview(source, jump, bindDrawings, immediate) {
  previewHeadings = [];
  clearTimeout(timer);
  pending?.abort();
  pending = new AbortController();
  const { signal } = pending;
  status.textContent = 'Rendering…';
  status.removeAttribute('data-error');
  timer = setTimeout(async () => {
    try {
      const response = await fetch('/studio/preview/', { method: 'POST', body: source, signal });
      if (response.status === 422) throw new Error((await response.json()).error);
      if (!response.ok) throw new Error(`Preview failed (${response.status}). Check front matter and Markdown.`);
      const { code, title, terms, outline: headings } = await response.json();
      await ready;
      if (signal.aborted) return;
      const doc = frame.contentDocument;
      const article = doc.querySelector('article');
      const scroll = doc.scrollingElement.scrollTop;
      dispose?.();
      doc.querySelector('h1').textContent = title || '';
      doc.onclick = event => {
        const link = event.target.closest('a');
        if (!link) return;
        event.preventDefault();
        const href = link.getAttribute('href');
        if (href?.startsWith('#')) doc.getElementById(href.slice(1))?.scrollIntoView();
      };
      article.innerHTML = code;
      bindDrawings(article);
      const cleanup = enhanceProse(article);
      const definitions = bindDefinitions(article, terms);
      dispose = () => { cleanup(); definitions.dispose(); };
      doc.scrollingElement.scrollTop = scroll;
      previewHeadings = headings;
      outline.replaceChildren();
      if (!headings.length) outline.textContent = 'No headings yet';
      for (const { id, title, line, depth } of headings) {
        const button = document.createElement('button');
        button.textContent = title;
        button.style.paddingLeft = `${.35 + Math.max(0, depth - 2) * .6}rem`;
        button.classList.toggle('major', depth <= 2);
        button.onclick = () => {
          jump(line);
          doc.getElementById(id)?.scrollIntoView();
        };
        outline.append(button);
      }
      const slots = article.querySelectorAll('figure.tikz > [data-tikz]');
      if (slots.length) status.textContent = 'Rendering diagrams…';
      await Promise.all([renderDiagrams(article), ...Array.from(slots, slot => fillTikz(slot, signal))]);
      if (signal.aborted) return;
      const errors = article.querySelectorAll('.katex-error,.diagram-error').length;
      status.toggleAttribute('data-error', errors > 0);
      status.textContent = errors ? `${errors} rendering error(s)` : 'Live preview';
    } catch (error) {
      if (signal.aborted) return;
      status.setAttribute('data-error', '');
      status.textContent = error.message;
    }
  }, immediate ? 0 : 320);
}
