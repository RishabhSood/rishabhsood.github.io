export function suggestedSlug(title) {
  return title.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

export function noteTemplate({ title, date, description, categories, tags, parent, order }) {
  if (!title.trim() || !description.trim()) throw new Error('Enter a title and description.');
  const list = value => value.split(',').map(item => item.trim()).filter(Boolean);
  const fields = {
    title: title.trim(), date, description: description.trim(), categories: list(categories), tags: list(tags)
  };
  if (parent) {
    fields.parent = parent;
    if (order) {
      if (!Number.isSafeInteger(Number(order)) || Number(order) < 1) throw new Error('Enter a positive chapter number.');
      fields.order = Number(order);
    }
  }
  const metadata = Object.entries(fields).map(([name, value]) => `${name}: ${JSON.stringify(value)}`);
  return ['---', ...metadata, '---', '', ''].join('\n');
}
