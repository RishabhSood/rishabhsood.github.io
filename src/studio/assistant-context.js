import { noteSlug } from '../lib/note-paths.mjs';

function lineLabel(path, start, end) {
  return `${noteSlug(path)}:${start}${start === end ? '' : `-${end}`}`;
}

export function selectionContext(state, path) {
  const { doc, selection } = state;
  const { from, to, empty } = selection.main;
  if (empty || selection.ranges.length !== 1) return;
  const start = doc.lineAt(from).number;
  // The end of a CodeMirror selection is exclusive, including when it ends on the next line.
  const end = doc.lineAt(to - 1).number;
  return { label: lineLabel(path, start, end), from, to };
}

export function mentionRanges(value, label) {
  // A whole note, a section of it and a longer slug can all share the same prefix.
  const pattern = new RegExp(String.raw`(?<![\w@])@${RegExp.escape(label)}(?![\w-]|:\d)`, 'g');
  return Array.from(value.matchAll(pattern), match => ({ from: match.index, to: match.index + match[0].length }));
}

export function mentionAt(value, cursor, attached = []) {
  const match = value.slice(0, cursor).match(/(?:^|\s)@([^@\n]*)$/);
  if (!match) return;
  const from = cursor - match[1].length - 1;
  if (attached.some(label => mentionRanges(value, label).some(range => range.from === from))) return;
  return { from, to: cursor, query: match[1].trim().toLowerCase() };
}

export function contextChoices({ editor, file, workspace, headings }) {
  const slug = noteSlug(file.path);
  const selection = selectionContext(editor.state, file.path);
  const items = [];
  if (selection) items.push({ title: selection.label, id: 'Current selection', selection: true });
  items.push({ title: slug, id: 'Open note · unsaved edits included', label: slug });
  for (const entry of workspace.notes) {
    if (file.directory === workspace && entry.path === file.path) continue;
    const title = noteSlug(entry.path);
    items.push({ title, id: `Note · ${entry.path}`, label: title, entry });
  }
  for (const [index, heading] of headings.entries()) {
    if (!heading.line) continue;
    items.push({ title: heading.title, id: `Section · #${heading.id} · line ${heading.line}`, index });
  }
  return items;
}

export function sectionContext({ editor, file, headings }, index) {
  const { doc } = editor.state;
  const { line, depth, title } = headings[index];
  const next = headings.find((heading, i) => i > index && heading.line && heading.depth <= depth);
  let end = next ? next.line - 1 : doc.lines;
  while (end > line && !doc.line(end).text.trim()) end--;
  return {
    label: lineLabel(file.path, line, end), title,
    text: doc.sliceString(doc.line(line).from, doc.line(end).to), doc
  };
}
