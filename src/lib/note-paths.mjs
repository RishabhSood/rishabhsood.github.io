export function noteSlug(path) {
  return path.split('/').pop().replace(/^\d{4}-\d\d-\d\d-/, '').replace(/\.mdx?$/, '');
}

export function notePath(value) {
  const path = value.trim().replaceAll('\\', '/').replace(/^_posts\//, '');
  const parts = path.split('/');
  const name = parts.pop();
  if (!/^[\w-]+\.mdx?$/.test(name) || !noteSlug(name) || parts.some(part => !part.trim() || part.startsWith('.') ||
      part !== part.trim() || /[<>:"|?*]|\.$/.test(part))) {
    throw new Error('Use a relative path like Math/Linear Algebra/bases.md or gpu.mdx.');
  }
  return path;
}
