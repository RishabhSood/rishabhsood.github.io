export function organizeChapters(notes) {
  const bySlug = new Map(notes.map(note => [note.slug, note]));
  const children = new Map();
  for (const note of notes) {
    const { parent, order, chapterDepth, slug } = note;
    if (chapterDepth !== undefined && (!Number.isInteger(chapterDepth) || chapterDepth < 1 || chapterDepth > 6)) {
      throw new Error(`Invalid chapterDepth in ${slug}. Use a heading level from 1 to 6.`);
    }
    if (order !== undefined && (!parent || !Number.isSafeInteger(order) || order < 1)) {
      throw new Error(`Invalid chapter order in ${slug}. Set a parent and a positive integer order.`);
    }
    if (parent === undefined) continue;
    if (!bySlug.has(parent)) throw new Error(`Missing parent "${parent}" for ${slug}.`);
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(note);
  }
  const visited = new Set();
  const roots = notes.filter(note => !note.parent);
  for (const root of roots) {
    const pages = [];
    function add(note, number) {
      visited.add(note);
      const page = { title: note.title, href: note.href, slug: note.slug, number };
      pages.push(page);
      const nested = children.get(note.slug) || [];
      nested.sort((a, b) => (a.order ?? Infinity) - (b.order ?? Infinity) || a.title.localeCompare(b.title));
      return { ...page, children: nested.map((child, i) => add(child, number ? `${number}.${i + 1}` : `${i + 1}`)) };
    }
    const tree = add(root, '');
    for (const page of pages) {
      const note = bySlug.get(page.slug);
      if (pages.length > 1) {
        if (note.chapterDepth) throw new Error(`Use separate pages or chapterDepth, not both, in ${note.slug}.`);
        note.series = pages;
        note.chapterCount = pages.length - 1;
        note.tree = [{ ...pages[0], title: 'Overview' }, ...tree.children];
      } else if (note.chapterDepth) {
        headingChapters(note);
        note.chapterCount = note.chapters.length;
      }
    }
  }
  if (visited.size !== notes.length) throw new Error(`Circular parent chain for ${notes.find(n => !visited.has(n)).slug}.`);
  return roots;
}

function headingChapters(note) {
  const chapters = [];
  const tree = [];
  const groups = [];
  let start;
  for (const heading of note.sections) {
    if (!heading.id || heading.depth > note.chapterDepth) continue;
    if (heading.depth < note.chapterDepth) {
      start ??= heading.id;
      while (groups.at(-1)?.depth >= heading.depth) groups.pop();
      groups.push({ depth: heading.depth, title: heading.title, id: heading.id, children: [] });
      continue;
    }
    let branch = tree;
    for (const group of groups) {
      if (!group.children.length) branch.push(group);
      branch = group.children;
    }
    start ??= heading.id;
    const chapter = { start, id: heading.id, title: heading.title, href: `#${start}` };
    branch.push(chapter);
    chapters.push(chapter);
    start = undefined;
  }
  if (chapters.length < 2) throw new Error(`Expected at least two level ${note.chapterDepth} chapters in ${note.slug}.`);
  note.chapters = chapters;
  note.tree = tree;
}
