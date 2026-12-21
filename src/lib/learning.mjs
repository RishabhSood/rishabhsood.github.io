import { globSync, readFileSync, statSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { fromMarkdown } from 'mdast-util-from-markdown';
import { visit, SKIP } from 'unist-util-visit';
import { parse } from 'yaml';
import { noteSlug } from './note-paths.mjs';
import { validateQuiz } from './quiz.mjs';

const text = value => typeof value === 'string' && value.trim().length > 0;
const imports = new Map();
const declarations = new Map();

// The Markdown compiler reads definitions without executing the source as a module.
export const definitionUpdates = {
  name: 'encode-rs:definition-updates',
  apply: 'serve',
  hotUpdate({ file, modules }) {
    if (!/\.mdx?$/.test(file)) return;
    const affected = new Set(modules);
    for (const [note, sources] of imports) {
      if (!sources.has(file) && !sources.has('*')) continue;
      for (const mod of this.environment.moduleGraph.getModulesByFile(note) || []) affected.add(mod);
    }
    return [...affected];
  }
};

function block(node) {
  const data = parse(node.value, { maxAliasCount: 0 });
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('Expected YAML fields.');
  return data;
}

function definition(node) {
  const { term, full = '', meaning, aliases = [], id, global = false } = block(node);
  if (!text(term) || !text(meaning) || typeof full !== 'string' || !Array.isArray(aliases) || !aliases.every(text)) {
    throw new Error('Define a term and meaning, with optional full name and list of aliases.');
  }
  if (typeof global !== 'boolean') throw new Error('Set global to true or false.');
  const key = id ?? term.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  if (!text(key) || !/^[\w-]+$/.test(key) || key in Object.prototype) throw new Error(`Supply a unique alphanumeric id for "${term}".`);
  return {
    id: key, name: term.trim(), expansion: full.trim(), meaning: meaning.trim(), global,
    aliases: [term, full, ...aliases].map(value => value.trim()).filter(Boolean)
  };
}

// Read only declarations, never execute another note's MDX or follow its imports.
function declaredIn(file) {
  const { mtimeMs, size } = statSync(file);
  const cached = declarations.get(file);
  if (cached?.mtimeMs === mtimeMs && cached.size === size) return cached.terms;
  const source = readFileSync(file, 'utf8');
  const terms = [];
  if (/(?:`{3,}|~{3,})\s*definition\b/.test(source)) {
    visit(fromMarkdown(source), 'code', node => {
      if (node.lang !== 'definition') return;
      try { terms.push(definition(node)); }
      catch (error) { throw new Error(`${file}:${node.position.start.line}: ${error.message}`); }
    });
  }
  declarations.set(file, { mtimeMs, size, terms });
  return terms;
}

function glossary(files) {
  const shared = new Map();
  for (const file of files) {
    for (const term of declaredIn(file)) {
      if (!term.global) continue;
      const from = noteSlug(file);
      if (shared.has(term.id)) {
        throw new Error(`Duplicate global definition "${term.id}" in ${from} and ${shared.get(term.id).from}.`);
      }
      shared.set(term.id, { ...term, from });
    }
  }
  return shared;
}

function imported({ from, terms }, sources) {
  if (!text(from) || !/^[\w-]+$/.test(from) || !Array.isArray(terms) || !terms.length || !terms.every(text)) {
    throw new Error('Specify "from" as a note slug or glossary, and "terms" as a list of definition IDs.');
  }
  const files = globSync('_posts/**/*.{md,mdx}').map(path => path.split(sep).join('/'));
  let available;
  if (from === 'glossary') {
    available = glossary(files);
  } else {
    const file = files.find(path => noteSlug(path) === from);
    if (!file) throw new Error(`No note named "${from}" to import definitions from.`);
    available = new Map(declaredIn(file).map(term => [term.id, { ...term, from }]));
  }
  return terms.map(id => {
    const term = available.get(id);
    if (!term) {
      // A declaration may be saved after its importer during a multi-note edit.
      sources.add('*');
      throw new Error(`No definition "${id}" declared in ${from}.`);
    }
    const file = files.find(path => noteSlug(path) === term.from);
    sources.add(resolve(file).split(sep).join('/'));
    return term;
  });
}

export function learningBlocks() {
  return (tree, file) => {
    const definitions = [];
    const lookup = new Map();
    const sources = new Set();
    if (file.path) imports.set(file.path.split(sep).join('/'), sources);
    visit(tree, 'code', (node, index, parent) => {
      if (!['definition', 'import-definitions', 'quiz'].includes(node.lang)) return;
      try {
        if (node.lang === 'quiz') {
          const quiz = block(node);
          validateQuiz(quiz);
          parent.children[index] = {
            type: 'paragraph', children: [{ type: 'text', value: quiz.question }],
            data: { hName: 'self-check', hProperties: { 'data-quiz': JSON.stringify(quiz) } }
          };
          return SKIP;
        }
        const entries = node.lang === 'definition' ? [definition(node)] : imported(block(node), sources);
        for (const entry of entries) {
          if (definitions.some(term => term.id === entry.id)) throw new Error(`Duplicate definition "${entry.id}".`);
          definitions.push(entry);
          for (const alias of entry.aliases) {
            const key = alias.toLowerCase();
            if (lookup.has(key) && lookup.get(key) !== entry) throw new Error(`Ambiguous definition for "${alias}".`);
            lookup.set(key, entry);
          }
        }
        parent.children.splice(index, 1);
        return [SKIP, index];
      } catch (error) {
        file.fail(`${node.lang} at line ${node.position.start.line}: ${error.message}`, node);
      }
    });
    file.data.definitions = definitions;
    file.data.termLookup = lookup;
  };
}
