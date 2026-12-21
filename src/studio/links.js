import { noteSlug } from '../lib/note-paths.mjs';

const note = document.querySelector('#target-note');
const section = document.querySelector('#target-section');
const hint = document.querySelector('#link-hint');
const label = document.querySelector('#link-text');
let notes = [];
let headings = [];
let selectedSection;
let loading;

export function choiceList(input, choose) {
  const list = document.getElementById(input.getAttribute('aria-controls'));
  let active = -1;
  let results = [];

  function close() {
    list.hidden = true;
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
    active = -1;
  }
  function activate(index) {
    if (active !== -1) list.children[active].setAttribute('aria-selected', 'false');
    active = index;
    const row = list.children[active];
    row.setAttribute('aria-selected', 'true');
    input.setAttribute('aria-activedescendant', row.id);
    row.scrollIntoView({ block: 'nearest' });
  }
  function select(item) {
    close();
    choose(item);
  }
  function show(items, first = true, empty = 'No matches') {
    close();
    results = items;
    list.replaceChildren();
    for (const [index, item] of results.entries()) {
      const row = document.createElement('div');
      row.role = 'option';
      row.id = `${list.id}-${index}`;
      const key = document.createElement('small');
      key.textContent = input === section ? `#${item.id}` : item.id;
      row.append(item.title);
      if (item.id) row.append(key);
      row.onclick = () => select(item);
      list.append(row);
    }
    if (!results.length) list.textContent = empty;
    list.hidden = false;
    list.scrollTop = 0;
    input.setAttribute('aria-expanded', 'true');
    if (first && results.length) activate(0);
  }
  input.onblur = close;
  list.onmousedown = event => event.preventDefault();
  function keydown(event) {
    if (list.hidden || event.isComposing) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!results.length) return;
      const down = event.key === 'ArrowDown';
      const index = active < 0 ? (down ? 0 : results.length - 1) : (active + (down ? 1 : -1) + results.length) % results.length;
      activate(index);
    } else if ((event.key === 'Enter' || (event.key === 'Tab' && input.tagName === 'TEXTAREA')) && active !== -1) {
      event.preventDefault();
      select(results[active]);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      close();
    }
  }
  return { show, close, keydown };
}

export function combobox(input, choices, choose) {
  const list = document.getElementById(input.getAttribute('aria-controls'));
  const toggle = input.nextElementSibling;
  const menu = choiceList(input, choose);
  function show(query = '') {
    const filter = query.trim().toLowerCase();
    const matches = choices().filter(item => `${item.title} ${item.id}`.toLowerCase().includes(filter));
    menu.show(matches, !!query, input === note && loading ? 'Loading notes…' : 'No matches');
  }
  input.oninput = () => show(input.value);
  input.onclick = () => { if (list.hidden) show(); };
  toggle.onmousedown = event => event.preventDefault();
  toggle.onclick = () => {
    input.focus();
    if (list.hidden) show();
    else menu.close();
  };
  input.onkeydown = event => {
    if (list.hidden && ['ArrowDown', 'ArrowUp'].includes(event.key)) show();
    menu.keydown(event);
  };
  return menu.close;
}

async function syncSections() {
  const current = notes.find(item => item.slug === note.value.trim());
  selectedSection = undefined;
  section.value = '';
  section.disabled = section.nextElementSibling.disabled = true;
  headings = [];
  if (current?.handle && !current.sections) {
    hint.textContent = 'Reading headings…';
    try {
      const source = await (await current.handle.getFile()).text();
      const response = await fetch('/studio/preview/?outline', { method: 'POST', body: source });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not read headings.');
      current.sections = data.outline;
    } catch (error) {
      if (note.value.trim() === current.slug) hint.textContent = error.message;
      return;
    }
    if (notes.find(item => item.slug === note.value.trim()) !== current) return;
  }
  headings = current?.sections || [];
  section.disabled = section.nextElementSibling.disabled = !headings.length;
  hint.textContent = current
    ? `${headings.length} ${headings.length === 1 ? 'heading' : 'headings'} · Leave the section blank to link to the whole note.`
    : 'Choose a note to browse its headings, or type a slug#section directly.';
}

const closeNotes = combobox(note, () => notes, item => {
  note.value = item.slug;
  syncSections();
});
const closeSections = combobox(section, () => headings, item => {
  section.value = item.title || item.id;
  selectedSection = item;
});
note.addEventListener('input', syncSections);
section.addEventListener('input', () => { selectedSection = undefined; });

export async function prepareLink(selection, files) {
  loading?.abort();
  loading = new AbortController();
  const { signal } = loading;
  closeNotes();
  closeSections();
  notes = [];
  note.value = '';
  label.value = selection;
  syncSections();
  if (files) {
    loading = undefined;
    notes = files.map(({ path, handle }) => ({ id: noteSlug(path), slug: noteSlug(path), title: path, handle }));
    note.placeholder = 'Search by folder or slug';
    return;
  }
  note.placeholder = 'Search by title or slug';
  hint.textContent = 'Loading notes and headings…';
  try {
    const response = await fetch('/studio/preview/', { signal });
    if (!response.ok) throw new Error(`Note index unavailable (${response.status}).`);
    const index = await response.json();
    if (signal.aborted) return;
    loading = undefined;
    notes = index.map(item => ({ ...item, id: item.slug }));
    if (note.getAttribute('aria-expanded') === 'true') note.dispatchEvent(new Event('input'));
    else syncSections();
  } catch (error) {
    if (signal.aborted) return;
    loading = undefined;
    closeNotes();
    hint.textContent = `${error.message} Type a slug or slug#section manually.`;
  }
}

export function wikiLink() {
  const target = note.value.trim();
  const text = label.value.trim();
  if (!/^[\w-]+(#[\w-]+)?$/.test(target) || /[\]\n]/.test(text)) throw new Error('Use a slug such as cs7295-gpu-hw-sw or cs7295-gpu-hw-sw#gpu-warp-scheduling.');
  const query = section.value.trim();
  let fragment = '';
  if (query) {
    const matches = headings.filter(item => item.id === query || item.title.toLowerCase() === query.toLowerCase());
    const heading = selectedSection || (matches.length === 1 && matches[0]);
    if (!heading) throw new Error('Choose a matching section or clear the field to link to the whole note.');
    fragment = `#${heading.id}`;
  }
  return `[[${target}${fragment}${text ? `|${text}` : ''}]]`;
}
