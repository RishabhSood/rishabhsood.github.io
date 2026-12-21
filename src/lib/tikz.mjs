import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import { visit } from 'unist-util-visit';

let worker;
let queue = Promise.resolve();
const cache = new Map();

// Font file I/O is part of packaging the SVG, not the timed TeX execution.
async function embedFonts(svg) {
  const families = new Set(Array.from(svg.matchAll(/font-family="([a-z0-9]+)"/g), match => match[1]));
  if (!families.size) return svg;
  const fonts = new URL('../css/bakoma/ttf/', import.meta.resolve('node-tikzjax'));
  const signal = AbortSignal.timeout(60000);
  const css = await Promise.all(Array.from(families, async family => {
    const data = await readFile(new URL(`${family}.ttf`, fonts), { encoding: 'base64', signal });
    return `@font-face{font-family:${family};src:url(data:font/ttf;base64,${data})}`;
  }));
  return svg.replace(/<svg[^>]*>/, `$&<style>${css.join('')}</style>`);
}

async function compile(source) {
  let signal;
  let reply;
  try {
    if (!worker) {
      // Loading the TeX format and unpacking its libraries can dominate a cold CI build.
      worker = new Worker(resolve('src/lib/tikz-worker.mjs'), { execArgv: [] });
      await once(worker, 'message', { signal: AbortSignal.timeout(60000) });
    }
    worker.ref();
    signal = AbortSignal.timeout(12000);
    const response = once(worker, 'message', { signal });
    worker.postMessage(source);
    [reply] = await response;
    worker.unref();
  } catch (error) {
    await worker?.terminate();
    worker = undefined;
    if (signal?.aborted) throw new Error('Rendering timed out. Check loops and diagram complexity.');
    if (!signal && error.name === 'AbortError') throw new Error('Timed out loading the local TeX engine.');
    throw error;
  }
  if (reply.error) throw new Error(reply.error);
  return `data:image/svg+xml;base64,${Buffer.from(await embedFonts(reply.svg)).toString('base64')}`;
}

export function renderTikz(source) {
  if (cache.has(source)) return cache.get(source);
  const picture = source.indexOf('\\begin{tikzpicture}');
  if (picture < 0 || !source.includes('\\end{tikzpicture}', picture)) {
    throw new Error('Expected \\begin{tikzpicture} ... \\end{tikzpicture}.');
  }
  const document = `${source.slice(0, picture)}\n\\begin{document}\n${source.slice(picture)}\n\\end{document}`;
  // The WASM runtime has one mutable TeX filesystem. Share in-flight renders too.
  const result = queue.then(() => compile(document));
  cache.set(source, result);
  if (cache.size > 40) cache.delete(cache.keys().next().value);
  queue = result.then(() => {}, () => cache.delete(source));
  return result;
}

export function tikzBlocks({ defer = false } = {}) {
  return async (tree, file) => {
    const blocks = [];
    visit(tree, 'code', (node, index, parent) => {
      if (node.lang === 'tikz') blocks.push({ node, index, parent });
    });
    for (const { node, index, parent } of blocks) {
      try {
        const caption = node.meta?.trim();
        const children = [defer ? {
          type: 'element', tagName: 'span',
          properties: { 'data-tikz': node.value, 'data-line': node.position.start.line, role: 'status' },
          children: [{ type: 'text', value: 'Rendering TikZ…' }]
        } : {
          type: 'element', tagName: 'img', children: [],
          properties: { src: await renderTikz(node.value), alt: caption || 'TikZ diagram', loading: 'lazy', decoding: 'async' }
        }];
        if (caption) children.push({
          type: 'element', tagName: 'figcaption', properties: {}, children: [{ type: 'text', value: caption }]
        });
        parent.children[index] = {
          type: 'paragraph', children: [],
          data: { hName: 'figure', hProperties: { className: ['illustration', 'tikz'] }, hChildren: children }
        };
      } catch (error) {
        file.fail(`TikZ at line ${node.position.start.line}: ${error.message}`, node);
      }
    }
  };
}
