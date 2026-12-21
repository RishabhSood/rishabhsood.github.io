import { basicSetup } from 'codemirror';
import { markdown } from '@codemirror/lang-markdown';
import { languages } from '@codemirror/language-data';
import { syntaxHighlighting } from '@codemirror/language';
import { classHighlighter } from '@lezer/highlight';
import { EditorState } from '@codemirror/state';
import { EditorView, keymap } from '@codemirror/view';
import { undo, redo } from '@codemirror/commands';
import { openSearchPanel } from '@codemirror/search';
import { notePath, noteSlug } from '../lib/note-paths.mjs';
import { download, drawingFiles, listFiles, readFile, readNote, saveFiles, writeFile } from './files.js';
import { previewHeadings, updatePreview } from './live.js';
import { prepareLink, wikiLink } from './links.js';
import { setupAssistant } from './assistant.js';
import { setupWorkspace } from './workspace.js';
import { noteTemplate, suggestedSlug } from './new-note.js';

const $ = id => document.getElementById(id);
let workspace, file, editor;
let dirty = false;
const frontmatter = /^---\n[\s\S]*?\n---(?:\n|$)/;
const narrow = matchMedia('(max-width: 940px)');
function sidebar(open) {
  if (open && narrow.matches && !$('reference').hidden) reference(false);
  if (open && narrow.matches && !$('assistant').hidden) assist(false);
  $('explorer').hidden = !open;
  $('sidebar').setAttribute('aria-expanded', String(open));
}
sidebar(false);
narrow.onchange = () => { if (file) sidebar(!narrow.matches); };
$('sidebar').onclick = () => sidebar($('explorer').hidden);
$('start-new').onclick = () => $('new').click();
$('start-edit').onclick = () => {
  sidebar(true);
  ($('tree').querySelector('button') || $('back-start')).focus();
};
$('back-start').onclick = () => {
  sidebar(false);
  $('start-edit').focus();
};
$('change-root').onclick = () => $('settings').click();
$('start-reconnect').onclick = () => $('reconnect').click();

function report(message, error = false) {
  $('file-status').textContent = message;
  $('file-status').toggleAttribute('data-error', error);
}

function onError(error) {
  if (error.name === 'AbortError') return report('Canceled');
  report(error.message, true);
  console.error(error);
}

function jump(line) {
  if (narrow.matches) sidebar(false);
  if ($('mode').value === 'preview' || !line || line > editor.state.doc.lines) return;
  const anchor = editor.state.doc.line(line).from;
  editor.dispatch({ selection: { anchor }, effects: EditorView.scrollIntoView(anchor, { y: 'start', yMargin: 20 }) });
  editor.focus();
}

function pathLabel() {
  const path = (file.directory ? `${file.directory.name}/` : '') + file.path;
  $('path').textContent = (dirty ? '● ' : '') + path;
  $('path').title = path;
  $('path').toggleAttribute('data-dirty', dirty);
}

function refresh({ immediate = false } = {}) {
  const source = editor.state.doc.toString();
  dirty = source !== file.saved;
  pathLabel();
  const prose = source.replace(frontmatter, '').replace(/^(`{3,}|~{3,})[ \t]*(?:definition|import-definitions)[ \t]*\n[\s\S]*?^\1[ \t]*$/gm, '');
  const count = prose.match(/\S+/g)?.length || 0;
  $('stats').textContent = `${count.toLocaleString()} words · ${Math.ceil(count / 210)} min`;
  updatePreview(source, jump, bindDrawings, immediate);
}

function state(doc, created) {
  return EditorState.create({
    doc,
    selection: { anchor: created ? doc.length : doc.match(frontmatter)?.[0].length || 0 },
    extensions: [
      keymap.of([
        { key: 'Mod-b', run: () => format('bold') },
        { key: 'Mod-i', run: () => format('italic') },
        { key: 'Mod-k', run: () => assist(true, true) }
      ]),
      basicSetup, markdown({ codeLanguages: languages }), syntaxHighlighting(classHighlighter),
      EditorView.lineWrapping, EditorView.contentAttributes.of({ 'aria-label': 'Markdown source' }),
      EditorView.updateListener.of(update => {
        if (update.docChanged) refresh();
        if (!$('assistant').hidden && (update.selectionSet || update.docChanged)) assistant.sync();
      })
    ]
  });
}
const connectProject = setupWorkspace(root => {
  if (file && workspace !== root) assistant.reset();
  if (file?.directory && file.directory !== root) {
    file = { ...file, directory: undefined, handle: undefined };
  }
  workspace = root;
  $('connect-drawing').hidden = !!root.project || !window.showDirectoryPicker;
  renderTree(root);
  if (file) {
    sidebar(!narrow.matches);
    refresh();
  }
}, report, repository => {
  if (workspace !== repository) return;
  renderTree(repository);
  if (file) refresh();
});
function load(note, created = false) {
  if (!created && dirty && !confirm('Discard unsaved edits to this note?')) return false;
  const initial = !file;
  file = created && !note.handle ? { ...note, saved: undefined } : note;
  document.body.classList.remove('starting');
  const next = state(note.saved, created);
  if (editor) editor.setState(next);
  else editor = new EditorView({ parent: $('source'), state: next });
  assistant.reset();
  $('preview').contentWindow.scrollTo(0, 0);
  if (initial || narrow.matches) sidebar(!narrow.matches);
  for (const button of $('tree').querySelectorAll('button')) {
    if (file.directory === workspace && button.title === file.path) button.setAttribute('aria-current', 'true');
    else button.removeAttribute('aria-current');
  }
  refresh({ immediate: true });
  report(created ? (note.handle ? 'Created locally' : 'New draft · Save to choose a file') : 'Opened');
  if (created && $('mode').value === 'preview') setMode('split');
  editor.focus();
  return true;
}

async function open(entry, directory) {
  const { handle, path } = entry;
  const source = await readNote(entry);
  if (directory && directory !== workspace) return;
  const opened = load({ handle, path, directory, ...source });
  if (opened && !handle) report('Repository note · Connect project in settings or save a copy');
}

function renderTree(directory) {
  const { notes } = directory;
  const tree = document.createDocumentFragment();
  const folders = new Map([['', tree]]);
  for (const entry of notes) {
    const { path } = entry;
    const parts = path.split('/');
    const name = parts.pop();
    let key = '';
    for (const part of parts) {
      const parent = folders.get(key);
      key += `${part}/`;
      if (folders.has(key)) continue;
      const group = document.createElement('details');
      group.open = true;
      const label = document.createElement('summary');
      label.textContent = part;
      group.append(label);
      parent.append(group);
      folders.set(key, group);
    }
    const button = document.createElement('button');
    button.textContent = name.replace(/^\d{4}-\d\d-\d\d-/, '');
    button.title = path;
    if (file?.directory === directory && file.path === path) button.setAttribute('aria-current', 'true');
    button.onclick = () => open(entry, directory).catch(onError);
    folders.get(key).append(button);
  }
  $('tree').replaceChildren(tree);
  $('folder-hint').textContent = `${directory.name} · ${notes.length} ${notes.length === 1 ? 'note' : 'notes'}`;
  if (!notes.length) $('folder-hint').textContent = `${directory.name} · No notes here yet. Start a new note or change folders in settings.`;
  const root = directory.project ? `${directory.project.name} / ` : '';
  $('start-root').textContent = `${root}${directory.name} · ${directory.folder ? 'Connected' : 'Repository preview'}`;
  $('post-folders').replaceChildren(...[...folders.keys()].filter(Boolean).map(path => new Option(path.slice(0, -1))));
}

$('open').onclick = async () => {
  if (!window.showOpenFilePicker) return $('upload').click();
  try {
    const [handle] = await window.showOpenFilePicker({
      types: [{ description: 'Notes', accept: { 'text/markdown': ['.md', '.mdx'] } }],
      excludeAcceptAllOption: true
    });
    await open({ handle, path: handle.name });
  } catch (error) { onError(error); }
};
$('upload').onchange = async event => {
  const [blob] = event.target.files;
  if (!blob) return;
  event.target.value = '';
  try { load({ path: blob.name, saved: (await blob.text()).replaceAll('\r\n', '\n') }); }
  catch (error) { onError(error); }
};

let saving = false;
async function checkDestination(destination, path, creating = false) {
  const notes = destination.folder ? await listFiles(destination.folder) : destination.notes;
  const duplicate = notes.find(other => (creating || other.path !== path) && noteSlug(other.path) === noteSlug(path));
  if (duplicate) throw new Error(`This note URL is already used by ${duplicate.path}. Choose a different filename.`);
}

async function save(as = false, path) {
  if (!file) return report('Start a new note or open an existing one first.');
  if (saving) throw new Error('A save is already in progress.');
  const note = file;
  const content = editor.state.doc.toString();
  const output = note.crlf ? content.replaceAll('\n', '\r\n') : content;
  let handle = !as && note.handle;
  const destination = workspace;
  if (!handle && destination.folder && !path) {
    $('save-title').textContent = `Save in ${destination.name}`;
    $('filename').value = note.path;
    $('save-dialog').querySelector('[role=alert]').textContent = '';
    $('save-dialog').showModal();
    return;
  }
  saving = true;
  try {
    if (path) {
      await checkDestination(destination, path);
      [handle] = await saveFiles(destination.folder, [{ path, content: output }]);
    } else if (handle) {
      if ((await handle.getFile()).lastModified !== note.modified && !confirm('This note changed on disk. Overwrite those changes?')) {
        return report('Save canceled');
      }
      await writeFile(handle, output);
    } else if (window.showSaveFilePicker) {
      handle = await window.showSaveFilePicker({ suggestedName: note.path.split('/').pop() });
      await writeFile(handle, output);
    } else {
      download(new Blob([output], { type: 'text/markdown' }), note.path.split('/').pop());
      report('Download requested · move the copy into _posts');
      return;
    }
    note.modified = (await handle.getFile()).lastModified;
    if (handle !== note.handle) {
      note.path = path || handle.name;
      note.directory = path ? destination : undefined;
      note.handle = handle;
    }
    note.saved = content;
    if (file === note) {
      dirty = content !== editor.state.doc.toString();
      pathLabel();
      report(dirty ? 'Newer edits unsaved' : 'Saved locally');
    }
    if (path && workspace === destination) {
      destination.notes = await listFiles(destination.folder);
      renderTree(destination);
    }
  } finally { saving = false; }
}
$('save').onclick = () => save().catch(onError);
$('save-as').onclick = () => save(true).catch(onError);
window.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
    event.preventDefault();
    if (file && !document.querySelector('dialog[open]')) save(event.shiftKey).catch(onError);
  }
});
window.addEventListener('beforeunload', event => {
  if (dirty || saving) { event.preventDefault(); event.returnValue = true; }
});

function insert(before, value = '', after = '') {
  if ($('mode').value === 'preview') setMode('split');
  const { from, to } = editor.state.selection.main;
  const anchor = from + before.length;
  editor.dispatch({
    changes: { from, to, insert: before + value + after },
    selection: { anchor, head: anchor + value.length }, scrollIntoView: true
  });
  editor.focus();
}

const tools = {
  bold: ['**', 'bold', '**'], italic: ['_', 'italic', '_'],
  link: ['[', 'text', '](https://)'],
  math: ['$', 'x_t', '$'], display: ['\n\n$$\n', 'x_t', '\n$$\n\n'],
  code: ['\n\n```python\n', 'print("Hello")', '\n```\n\n']
};
function format(name) {
  const [before, placeholder, after] = tools[name];
  insert(before, editor.state.sliceDoc(editor.state.selection.main.from, editor.state.selection.main.to) || placeholder, after);
  return true;
}
for (const button of document.querySelectorAll('[data-tool]')) button.onclick = () => format(button.dataset.tool);
$('heading').onchange = event => {
  if (!event.target.value) return;
  const level = Number(event.target.value);
  event.target.value = '';
  if ($('mode').value === 'preview') setMode('split');
  const line = editor.state.doc.lineAt(editor.state.selection.main.from);
  const prefix = level ? `${'#'.repeat(level)} ` : '';
  const title = line.text.replace(/^#{1,6}\s+/, '');
  const value = title || (level ? 'Heading' : '');
  const head = line.from + prefix.length + value.length;
  editor.dispatch({
    changes: { from: line.from, to: line.to, insert: prefix + value },
    selection: { anchor: title ? head : line.from + prefix.length, head }, scrollIntoView: true
  });
  editor.focus();
};
const quizExamples = {
  single: `question: How many warps does a block of 80 threads need?
options: [2, 3, 4]
answer: 3
explanation: The first 64 threads fill two warps. The remaining 16 require a third.`,
  multi: `question: Which of these numbers are powers of two?
options: [8, 10, 16, 24]
answer: [8, 16]
explanation: Eight is 2 cubed and sixteen is 2 to the fourth power.`,
  numeric: `question: What is the square root of 2 to two decimal places?
answer: 1.41421356
tolerance: 0.005
explanation: The rounded value is 1.41.`,
  keyword: `question: Which NVIDIA programming platform lets you launch GPU kernels?
answer: CUDA
explanation: CUDA stands for Compute Unified Device Architecture.`
};
const definitionExamples = {
  definition: `term: CUDA
full: Compute Unified Device Architecture
aliases: []
global: false
meaning: NVIDIA's platform for parallel programming on GPUs.`,
  'import-definitions': `from: cs7295-gpu-hw-sw
terms: [thread-block]`,
  glossary: `from: glossary
terms: [gpu, sm, warp]`
};
$('quiz').onchange = event => {
  const type = event.target.value;
  if (type) insert(`\n\n\`\`\`quiz\ntype: ${type}\n${quizExamples[type]}\n\`\`\`\n\n`);
  event.target.value = '';
};
$('definitions').onchange = event => {
  const key = event.target.value;
  if (!key) return;
  const kind = key === 'definition' ? key : 'import-definitions';
  insert(`\n\n\`\`\`${kind}\n${definitionExamples[key]}\n\`\`\`\n\n`);
  event.target.value = '';
};
for (const [id, action] of Object.entries({ undo, redo, find: openSearchPanel })) {
  $(id).onclick = () => {
    if ($('mode').value === 'preview') setMode('split');
    editor.focus();
    action(editor);
  };
}
const diagrams = {
  flow: 'flowchart LR\n  A[Input] --> B{Ready?}\n  B -->|Yes| C[Execute]\n  B -->|No| A',
  sequence: 'sequenceDiagram\n  CPU->>GPU: Launch kernel\n  GPU-->>CPU: Complete',
  state: 'stateDiagram-v2\n  [*] --> Waiting\n  Waiting --> Ready\n  Ready --> Running\n  Running --> [*]'
};
$('mermaid').onchange = event => {
  if (!event.target.value) return;
  insert('\n\n```mermaid\n', diagrams[event.target.value], '\n```\n\n');
  event.target.value = '';
};
$('tikz').onclick = () => insert('\n\n```tikz A transition between two states\n', String.raw`\begin{tikzpicture}[>=Stealth]
  \node[draw,circle] (a) {$s_t$};
  \node[draw,circle,right=2cm of a] (b) {$s_{t+1}$};
  \draw[->,thick] (a) -- node[above] {$a_t$} (b);
\end{tikzpicture}`, '\n```\n\n');

const assistant = setupAssistant(() => ({ editor, file, workspace, headings: previewHeadings }), () => {
  if ($('mode').value === 'preview') setMode('split');
  if (narrow.matches) assist(false);
  editor.focus();
});
function assist(open, edit = false) {
  if (open && narrow.matches) sidebar(false);
  if (open && !$('reference').hidden) reference(false);
  $('assistant').hidden = !open;
  $('assist').setAttribute('aria-expanded', String(open));
  if (open) assistant.open(edit);
  else {
    assistant.stop();
    editor.focus();
  }
  return true;
}
$('assist').onclick = () => assist($('assistant').hidden);
$('close-assistant').onclick = () => assist(false);
$('assistant').onkeydown = event => {
  if (event.key === 'Escape') {
    event.preventDefault();
    assist(false);
  }
};

let docs;
async function reference(open) {
  if (open && narrow.matches) sidebar(false);
  if (open && !$('assistant').hidden) assist(false);
  $('reference').hidden = !open;
  $('latex').setAttribute('aria-expanded', String(open));
  if (!open) {
    editor.focus();
    return;
  }
  $('latex-query').focus();
  $('latex-query').select();
  if (docs) return;
  $('latex-count').textContent = 'Loading…';
  try {
    docs = await import('./latex.js');
    docs.setupReference(code => {
      const { from } = editor.state.selection.main;
      const [before, after] = docs.delimiters(editor.state.doc.toString(), from, code);
      insert(before + code + after);
      if (narrow.matches) reference(false);
    }, onError);
  } catch (error) {
    $('latex-count').textContent = 'Unavailable';
    onError(error);
  }
}
$('latex').onclick = () => reference($('reference').hidden);
$('close-reference').onclick = () => reference(false);
$('reference').onkeydown = event => {
  if (event.key === 'Escape') {
    event.preventDefault();
    reference(false);
  }
};

function form(id, submit) {
  const dialog = $(`${id}-dialog`);
  const error = dialog.querySelector('[role=alert]');
  if (id !== 'save') $(id).onclick = () => { error.textContent = ''; dialog.showModal(); };
  dialog.querySelector('form').onsubmit = async event => {
    event.preventDefault();
    try {
      await submit();
      dialog.close();
      editor.focus();
    } catch (reason) { error.textContent = reason.message; }
  };
}
for (const button of document.querySelectorAll('[data-cancel]')) button.onclick = () => button.closest('dialog').close();
const newDialog = $('new-dialog');
const newForm = newDialog.querySelector('form');
let customSlug;
function noteLocation() {
  const folder = $('note-folder').value.trim();
  const filename = `${$('note-date').value}-${$('note-slug').value.trim()}.${$('note-format').value}`;
  return folder ? `${folder}/${filename}` : filename;
}
function updateDestination() {
  const root = workspace.folder ? `Save in ${workspace.name}/` : 'Unsaved draft · Suggested path: ';
  $('note-destination').textContent = root + noteLocation();
}
newForm.oninput = event => {
  if (event.target === $('note-slug')) customSlug = !!event.target.value;
  if (event.target === $('note-title') && !customSlug) $('note-slug').value = suggestedSlug(event.target.value);
  updateDestination();
};
newDialog.oncancel = event => { if (saving) event.preventDefault(); };
form('new', async () => {
  if (saving) throw new Error('A save is already in progress.');
  const destination = workspace;
  const path = notePath(noteLocation());
  const saved = noteTemplate({
    title: $('note-title').value, date: $('note-date').value, description: $('note-description').value,
    categories: $('note-categories').value, tags: $('note-tags').value,
    parent: $('note-parent').value, order: $('note-order').value
  });
  saving = true;
  const cancel = newForm.querySelector('[data-cancel]');
  $('create-note').disabled = cancel.disabled = true;
  try {
    await checkDestination(destination, path, true);
    if (dirty && !confirm('Discard unsaved edits to this note?')) return;
    let handle;
    if (destination.folder) {
      [handle] = await saveFiles(destination.folder, [{ path, content: saved }], { createOnly: true });
      destination.notes = await listFiles(destination.folder);
    }
    load({ path, saved, handle, directory: handle && destination, modified: (await handle?.getFile())?.lastModified }, true);
    renderTree(destination);
  } finally {
    saving = false;
    $('create-note').disabled = cancel.disabled = false;
  }
});
$('new').addEventListener('click', () => {
  newForm.reset();
  $('note-parent').replaceChildren(new Option('Standalone', ''),
    ...workspace.notes.map(entry => new Option(noteSlug(entry.path), noteSlug(entry.path))));
  $('note-order').disabled = true;
  customSlug = false;
  $('note-date').value = new Date().toLocaleDateString('sv-SE');
  $('create-note').textContent = workspace.folder ? 'Create note' : 'Start draft';
  updateDestination();
});
$('note-parent').onchange = () => { $('note-order').disabled = !$('note-parent').value; };
form('save', () => save(true, notePath($('filename').value)));
form('wiki', () => {
  insert(wikiLink());
});
$('wiki').addEventListener('click', () => {
  const { from, to } = editor.state.selection.main;
  prepareLink(editor.state.sliceDoc(from, to), workspace.folder ? workspace.notes : undefined);
});
form('table', () => {
  const cols = $('cols').valueAsNumber;
  const rows = $('rows').valueAsNumber;
  const labels = $('labels').value.split(',').map(text => text.trim().replaceAll('|', '\\|'));
  if (labels.length > cols) throw new Error('Increase the column count to fit all headings.');
  const row = cells => `| ${cells.join(' | ')} |\n`;
  const header = row(Array.from({ length: cols }, (_, i) => labels[i] || `Column ${i + 1}`));
  insert(`\n\n${header}${row(Array(cols).fill($('alignment').value))}${row(Array(cols).fill(' ')).repeat(rows)}\n`);
});
form('image', () => {
  const path = $('image-path').value.trim();
  if (!/^(?:\/?assets\/posts\/|https:\/\/)[^<>]+$/.test(path)) throw new Error('Use an assets/posts/ path or an HTTPS URL.');
  const caption = $('caption').value.trim().replace(/["\\]/g, '\\$&');
  const alt = $('alt').value.trim().replace(/[[\]\\]/g, '\\$&');
  if (!alt) throw new Error('Describe the image for readers.');
  insert(`\n\n![${alt}](<${path}>${caption ? ` "${caption}"` : ''})\n\n`);
  $('image-dialog').querySelector('form').reset();
});

async function previewDrawing(img) {
  const project = workspace.project;
  const path = img.dataset.drawingPath;
  if (!project) {
    img.src = `${path}?v=${Date.now()}`;
    return;
  }
  // A connected project can live outside the dev server's asset tree.
  img.removeAttribute('src');
  const png = await readFile(project, path.slice(1));
  if (!img.isConnected || workspace.project !== project) return;
  const url = URL.createObjectURL(png);
  img.loading = 'eager';
  img.src = url;
  try { await img.decode(); }
  finally { URL.revokeObjectURL(url); }
}

function bindDrawings(article) {
  for (const img of article.querySelectorAll('img')) {
    const stem = img.getAttribute('src')?.match(/^\/assets\/posts\/([\w/-]+)\.png$/)?.[1];
    if (!stem || !workspace.drawings.has(stem)) continue;
    img.dataset.drawingPath = img.getAttribute('src');
    if (workspace.project) previewDrawing(img).catch(onError);
    img.title = 'Edit in Excalidraw';
    img.classList.add('editable-drawing');
    const edit = article.ownerDocument.createElement('button');
    edit.type = 'button';
    edit.className = 'edit-drawing';
    edit.textContent = 'Edit drawing';
    edit.setAttribute('aria-label', `Edit drawing: ${img.alt}`);
    edit.onclick = img.onclick = () => openDrawing(stem);
    img.after(edit);
  }
}

async function afterExport(path, message, editing) {
  if (workspace.project) workspace.drawings = await drawingFiles(workspace.project);
  $('drawing').close();
  if (editing) {
    for (const image of $('preview').contentDocument.querySelectorAll('article img[data-drawing-path]')) {
      if (image.dataset.drawingPath === path) await previewDrawing(image);
    }
  } else {
    $('image-path').value = path;
    $('alt').value = path.split('/').pop().replace(/\.png$/, '').replaceAll('-', ' ');
    $('image').click();
  }
  report(message);
}

let drawing;
async function openDrawing(stem) {
  $('drawing').showModal();
  try {
    if (!drawing) {
      $('drawing-status').textContent = 'Loading drawing tools…';
      window.EXCALIDRAW_ASSET_PATH = '/node_modules/@excalidraw/excalidraw/dist/prod/';
      const { mount } = await import('./drawing.js');
      drawing = mount(() => workspace.project, afterExport, connectProject);
    }
    if (stem) await drawing.open(await workspace.drawings.get(stem).getFile(), stem);
    else drawing.resume();
  } catch (error) {
    $('drawing-status').textContent = `Could not load Excalidraw. ${error.message}`;
    console.error(error);
  }
}
$('draw').onclick = () => openDrawing();

function setMode(mode) {
  $('mode').value = mode;
  $('panes').dataset.mode = mode;
  editor.requestMeasure();
}
$('mode').onchange = event => setMode(event.target.value);
const divider = $('divider');
const stacked = matchMedia('(max-width: 680px)');
function orient() { divider.setAttribute('aria-orientation', stacked.matches ? 'horizontal' : 'vertical'); }
orient();
stacked.onchange = orient;
function resize(value) {
  const ratio = Math.round(Math.max(20, Math.min(value, 80)));
  $('panes').style.setProperty('--split', `${ratio}%`);
  divider.setAttribute('aria-valuenow', String(ratio));
}
divider.onpointerdown = event => {
  divider.setPointerCapture(event.pointerId);
  divider.classList.add('drag');
};
divider.onlostpointercapture = () => divider.classList.remove('drag');
divider.onpointermove = event => {
  if (!divider.hasPointerCapture(event.pointerId)) return;
  const bounds = $('panes').getBoundingClientRect();
  resize(100 * (stacked.matches ? (event.clientY - bounds.top) / bounds.height : (event.clientX - bounds.left) / bounds.width));
};
divider.onkeydown = event => {
  const delta = { ArrowLeft: -5, ArrowUp: -5, ArrowRight: 5, ArrowDown: 5 }[event.key];
  if (!delta) return;
  event.preventDefault();
  resize(Number(divider.getAttribute('aria-valuenow')) + delta);
};
