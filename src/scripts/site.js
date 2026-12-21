if (import.meta.hot) import.meta.hot.on('encode:notes-changed', () => location.reload());

const menu = document.querySelector('#menu');
menu.onclick = () => {
  const open = document.querySelector('#navigation').classList.toggle('open');
  menu.setAttribute('aria-expanded', String(open));
};

const dialog = document.querySelector('#search');
const input = dialog.querySelector('input');
const results = dialog.querySelector('#results');
let index;

function showMatches() {
  if (!index) return;
  const query = input.value.trim().toLowerCase();
  const matches = index.filter(item => item.search.includes(query))
    .sort((a, b) => Number(b.title.toLowerCase().includes(query)) - Number(a.title.toLowerCase().includes(query)));
  results.replaceChildren();
  if (!matches.length) results.textContent = 'No matches. Try another phrase.';
  for (const { href, title, source, text } of matches.slice(0, 30)) {
    const link = document.createElement('a');
    link.href = href;
    const context = document.createElement('small');
    context.textContent = source;
    const excerpt = document.createElement('span');
    const start = Math.max(0, text.toLowerCase().indexOf(query) - 42);
    excerpt.textContent = (start ? '…' : '') + text.slice(start, start + 140) + (text.length > start + 140 ? '…' : '');
    link.append(context, title, excerpt);
    link.onclick = () => dialog.close();
    results.append(link);
  }
}

async function openSearch() {
  dialog.showModal();
  input.select();
  if (index) return;
  results.textContent = 'Loading search…';
  try {
    const response = await fetch('/search.json');
    if (!response.ok) throw new Error(`Search index: ${response.status}`);
    index = (await response.json()).map(item => ({ ...item, search: `${item.title} ${item.text}`.toLowerCase() }));
    showMatches();
  } catch (error) {
    results.textContent = 'Could not load search. Close and reopen to retry.';
    console.error(error);
  }
}
document.querySelector('#open-search').onclick = openSearch;
dialog.querySelector('button').onclick = () => dialog.close();
input.oninput = showMatches;
input.onkeydown = event => {
  if (event.key === 'Enter') results.querySelector('a')?.click();
  if (event.key === 'ArrowDown') results.querySelector('a')?.focus();
};
document.addEventListener('keydown', event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    openSearch();
  }
  if (event.key === 'Escape' && menu.ariaExpanded === 'true') menu.click();
});
