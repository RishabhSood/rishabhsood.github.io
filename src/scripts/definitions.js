export function bindDefinitions(prose, definitions) {
  const doc = prose.ownerDocument;
  const view = doc.defaultView;
  const terms = new Map(definitions.map(term => [term.id, term]));
  const bubble = doc.createElement('aside');
  bubble.id = 'definition';
  bubble.hidden = true;
  const title = doc.createElement('strong');
  const meaning = doc.createElement('p');
  const source = doc.createElement('a');
  source.className = 'link';
  bubble.append(title, meaning, source);
  doc.body.append(bubble);
  const controller = new AbortController();
  const { signal } = controller;
  let dismiss;
  let active;
  let pinned = false;
  function hide() {
    clearTimeout(dismiss);
    bubble.hidden = true;
    pinned = false;
  }
  function position() {
    if (bubble.hidden) return;
    const rect = active.getBoundingClientRect();
    if (rect.bottom < 0 || rect.top > view.innerHeight) return hide();
    const left = Math.max(8, Math.min(view.innerWidth - bubble.offsetWidth - 10, rect.left));
    bubble.style.left = `${left}px`;
    bubble.style.top = `${rect.bottom + bubble.offsetHeight + 16 < view.innerHeight ? rect.bottom + 6 : Math.max(8, rect.top - bubble.offsetHeight - 6)}px`;
  }
  function show(link, pin = true) {
    const term = terms.get(link.dataset.term);
    if (!term) return;
    clearTimeout(dismiss);
    active = link;
    pinned = pin;
    title.textContent = [term.name, term.expansion].filter(Boolean).join(' · ');
    meaning.textContent = term.meaning;
    source.hidden = !term.from;
    if (!source.hidden) {
      source.href = term.href || `/posts/${term.from}/`;
      source.textContent = `Defined in ${term.sourceTitle || term.from} →`;
    }
    bubble.hidden = false;
    position();
  }
  function hideSoon() { dismiss = setTimeout(hide, 220); }
  for (const event of ['pointerover', 'focusin', 'click']) {
    prose.addEventListener(event, e => {
      const link = e.target.closest('[data-term]');
      if (link && !(pinned && event === 'pointerover')) show(link, event !== 'pointerover');
    }, { signal });
  }
  for (const event of ['pointerout', 'focusout']) {
    prose.addEventListener(event, e => {
      if (e.target === active && (event === 'focusout' || !pinned)) hideSoon();
    }, { signal });
  }
  bubble.onmouseenter = bubble.onfocusin = () => clearTimeout(dismiss);
  bubble.onmouseleave = () => { if (!pinned) hideSoon(); };
  bubble.onfocusout = hideSoon;
  doc.addEventListener('pointerdown', event => {
    if (!event.target.closest('[data-term],#definition')) hide();
  }, { signal });
  doc.addEventListener('keydown', event => {
    if (bubble.hidden) return;
    if (event.key === 'Escape') {
      if (bubble.contains(doc.activeElement)) active.focus();
      hide();
    } else if (event.key === 'Tab' && !event.shiftKey && event.target === active && !source.hidden) {
      event.preventDefault();
      source.focus();
    }
  }, { signal });
  view.addEventListener('scroll', position, { passive: true, signal });
  view.addEventListener('resize', position, { signal });
  return { show, dispose() { hide(); controller.abort(); bubble.remove(); } };
}
