import { bindDefinitions } from './definitions.js';
import { enhanceProse, renderDiagrams } from './prose.js';
import { loadReading, saveReading } from '../lib/reading.js';

const prose = document.querySelector('.prose');
const definitions = bindDefinitions(prose, JSON.parse(prose.dataset.definitions));

const outline = document.querySelector('#outline');
const links = [...outline.querySelectorAll('a')];
function target(hash) {
  const id = hash.slice(1);
  try { return document.getElementById(decodeURIComponent(id)); }
  catch (error) {
    if (!(error instanceof URIError)) throw error;
    return document.getElementById(id);
  }
}
let visible = links;
let headings = links.map(a => target(a.hash));
const chapters = document.querySelector('#chapters');
const entries = [...document.querySelectorAll('#chapters a[data-start]')];
const drawer = document.querySelector('#reader-drawer');
const narrow = matchMedia('(max-width: 960px)');
function reveal(link) {
  if (!link) return;
  const panel = link.closest('.panel-scroll');
  if (!panel.clientHeight) return;
  const offset = link.getBoundingClientRect().top - panel.getBoundingClientRect().top;
  if (offset < 0 || offset > panel.clientHeight - link.offsetHeight) panel.scrollTop += offset - panel.clientHeight / 3;
}
for (const opener of document.querySelectorAll('[data-open]')) {
  const panel = document.getElementById(opener.dataset.open);
  const rail = panel.parentElement;
  opener.hidden = panel.hidden;
  opener.onclick = () => {
    const menu = document.querySelector('#menu');
    if (menu.ariaExpanded === 'true') menu.click();
    drawer.append(panel);
    drawer.setAttribute('aria-label', panel.getAttribute('aria-label'));
    drawer.onclose = () => {
      rail.append(panel);
      opener.focus({ preventScroll: true });
      reveal(panel.querySelector('[aria-current]'));
    };
    drawer.showModal();
    reveal(panel.querySelector('[aria-current]'));
  };
}
drawer.onclick = event => {
  if (event.target === drawer || event.target.closest('a, [aria-label="Close navigation"]')) drawer.close();
};
drawer.onkeydown = event => {
  if (event.key === 'Escape') {
    event.preventDefault();
    drawer.close();
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') drawer.close();
};
narrow.onchange = () => {
  if (drawer.open) drawer.close();
  reveal(chapters?.querySelector('[aria-current]'));
  reveal(outline.querySelector('[aria-current]'));
};
for (const button of document.querySelectorAll('#chapters button')) {
  button.ariaExpanded = 'false';
  button.onclick = () => { button.ariaExpanded = String(button.ariaExpanded !== 'true'); };
}
function branches(link) {
  const buttons = [];
  for (let li = link.closest('li'); li; li = li.parentElement.closest('li')) {
    const button = li.querySelector(':scope > button');
    if (button) buttons.unshift(button);
  }
  return buttons;
}
function markChapter(link) {
  if (!link) return;
  const previous = chapters.querySelector('[aria-current]');
  if (previous !== link) {
    previous?.removeAttribute('aria-current');
    link.setAttribute('aria-current', 'location');
  }
  for (const button of branches(link)) button.ariaExpanded = 'true';
  reveal(link);
}
const progress = document.querySelector('#progress');
const bookmark = document.querySelector('#bookmark');
const path = location.pathname;
const status = document.querySelector('#saved-status');
let active = -1;
let current;
let bookmarks = loadReading()[path]?.bookmarks || [];

function diagrams(container) {
  renderDiagrams(container).catch(error => { status.textContent = error.message; });
}
function setupChapters(toggle) {
  const nav = document.querySelector('.chapter-nav');
  const header = document.querySelector('.reading header');
  const title = header.querySelector('h1');
  const book = document.querySelector('#book-title');
  const position = document.querySelector('#chapter-position');
  const duration = position.textContent;
  const starts = new Set(entries.slice(1).map(a => a.dataset.start));
  const parts = [];
  for (const child of [...prose.childNodes]) {
    if (!parts.length || starts.has(child.id)) {
      const part = document.createElement('div');
      part.dataset.chapter = parts.length;
      parts.push(part);
      prose.append(part);
    }
    parts.at(-1).append(child);
  }
  if (parts.length !== entries.length) {
    status.textContent = 'Chapter headings must be outside lists and quotes. Showing the complete note.';
    diagrams(prose);
    return;
  }
  const labels = entries.map(entry => document.getElementById(entry.dataset.heading));
  const groups = new Set([...chapters.querySelectorAll('[data-group]')].map(button => button.dataset.group));
  const rendered = new Set();
  let all = false;
  function display(anchor) {
    const part = anchor?.closest('[data-chapter]') || parts[0];
    const index = parts.indexOf(part);
    const entry = entries[index];
    title.textContent = all ? book.textContent : entry.textContent;
    position.textContent = all ? duration : `Chapter ${index + 1} of ${entries.length}`;
    book.hidden = all;
    header.querySelectorAll('[data-crumb]').forEach(link => link.remove());
    if (!all) for (const button of branches(entry)) {
      const crumb = document.createElement('a');
      crumb.dataset.crumb = '';
      crumb.href = `#${button.dataset.group}`;
      crumb.textContent = button.textContent;
      book.parentElement.append(crumb);
    }
    for (const section of parts) {
      section.hidden = !all && section !== part;
      if (!section.hidden && !rendered.has(section)) {
        rendered.add(section);
        diagrams(section);
      }
    }
    for (const label of labels) label.hidden = !all;
    for (const id of groups) document.getElementById(id).hidden = !all;
    visible = links.filter(link => {
      const heading = target(link.hash);
      link.hidden = !all && (!part.contains(heading) || groups.has(heading.id));
      return !link.hidden;
    });
    headings = visible.map(link => target(link.hash));
    nav.hidden = all;
    for (const [direction, neighbor] of [['prev', entries[index - 1]], ['next', entries[index + 1]]]) {
      const link = nav.querySelector(`[rel=${direction}]`);
      link.hidden = !neighbor;
      if (!neighbor) continue;
      link.href = neighbor.hash;
      link.querySelector('span').textContent = neighbor.textContent;
    }
    outline.querySelector('[aria-current]')?.removeAttribute('aria-current');
    active = -1;
  }
  function navigate(anchor) {
    display(anchor);
    if (anchor) (anchor.hidden ? header : anchor).scrollIntoView();
    else if (!location.hash) window.scrollTo(0, 0);
    track();
  }
  toggle.hidden = false;
  toggle.onclick = () => {
    const anchor = headings[active];
    all = !all;
    toggle.textContent = all ? 'Chapter view' : 'Read all';
    history.replaceState(history.state, '', `#${anchor.id}`);
    navigate(anchor);
  };
  window.addEventListener('hashchange', () => {
    const anchor = target(location.hash);
    if (!anchor || prose.contains(anchor)) navigate(anchor);
  });
  document.addEventListener('click', event => {
    if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a');
    if (!link?.hash || link.href !== location.href) return;
    // A second click on a hidden chapter heading doesn't fire hashchange.
    const anchor = target(link.hash);
    if (anchor?.hidden && prose.contains(anchor)) {
      event.preventDefault();
      navigate(anchor);
    }
  });
  navigate(target(location.hash));
}

function refreshBookmark() {
  const saved = bookmarks.some(mark => mark.id === current.id);
  bookmark.setAttribute('aria-pressed', String(saved));
  const action = saved ? 'Remove saved' : 'Save section';
  bookmark.querySelector('span').textContent = action;
  bookmark.setAttribute('aria-label', action);
  bookmark.title = current.title;
}
function persist(change) {
  try {
    saveReading(path, change);
    return true;
  } catch (error) {
    status.textContent = 'Browser storage unavailable. Changes not saved.';
    console.error(error);
    return false;
  }
}
bookmark.onclick = () => {
  const next = bookmarks.filter(mark => mark.id !== current.id);
  if (next.length === bookmarks.length) next.push(current);
  if (persist({ bookmarks: next })) {
    bookmarks = next;
    refreshBookmark();
  }
};
function track() {
  const rect = prose.getBoundingClientRect();
  progress.style.transform = `scaleX(${Math.min(1, Math.max(0, (innerHeight - rect.top) / rect.height))})`;
  if (!headings.length) { bookmark.hidden = true; return; }
  let lo = 0, hi = headings.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (headings[mid].getBoundingClientRect().top <= 146) lo = mid;
    else hi = mid;
  }
  if (lo === active) return;
  visible[active]?.removeAttribute('aria-current');
  active = lo;
  const link = visible[lo];
  link.setAttribute('aria-current', 'location');
  reveal(link);
  const part = headings[lo].closest('[data-chapter]');
  if (part && !entries[part.dataset.chapter].hasAttribute('aria-current')) markChapter(entries[part.dataset.chapter]);
  current = { id: headings[lo].id, title: link.textContent };
  refreshBookmark();
  if (lo || scrollY > 100 || Number(part?.dataset.chapter) > 0) {
    persist({ position: { ...current, readAt: Date.now() } });
  }
}
const toggle = document.querySelector('#read-all');
if (toggle) setupChapters(toggle);
else {
  markChapter(chapters?.querySelector('[aria-current]'));
  diagrams(prose);
}
window.addEventListener('scroll', track, { passive: true });
window.addEventListener('resize', track);
new ResizeObserver(track).observe(prose);
track();
function focusTerm() {
  if (!location.hash.startsWith('#term-')) return;
  const term = document.getElementById(location.hash.slice(1));
  if (term?.dataset.term) {
    term.focus({ preventScroll: true });
    definitions.show(term);
  }
}
window.addEventListener('hashchange', focusTerm);
window.addEventListener('load', () => requestAnimationFrame(focusTerm));

enhanceProse(prose);
document.querySelector('#discussion').onclick = event => {
  const button = event.currentTarget;
  const script = document.createElement('script');
  script.src = 'https://giscus.app/client.js';
  script.crossOrigin = 'anonymous';
  Object.assign(script.dataset, {
    repo: 'RishabhSood/rishabhsood.github.io', repoId: 'R_kgDOQipXtQ',
    category: 'General', categoryId: 'DIC_kwDOQipXtc4CzZn3',
    mapping: 'pathname', reactionsEnabled: '1', lang: 'en',
    theme: document.documentElement.dataset.theme
  });
  script.onerror = () => { button.textContent = 'Could not load comments. Retry'; button.disabled = false; };
  script.onload = () => button.remove();
  button.disabled = true;
  button.after(script);
};
