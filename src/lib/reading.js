export function loadReading() {
  try {
    return JSON.parse(localStorage.getItem('encode:library') || '{}');
  } catch (error) {
    console.warn('Could not load reading history', error);
    return {};
  }
}

export function saveReading(path, change) {
  const entries = loadReading();
  entries[path] = { ...entries[path], ...change };
  localStorage.setItem('encode:library', JSON.stringify(entries));
}
