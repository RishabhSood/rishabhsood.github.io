export async function listFiles(directory, extension = /\.mdx?$/, prefix = '') {
  const files = [];
  for await (const entry of directory.values()) {
    if (entry.name.startsWith('.')) continue;
    const path = prefix + entry.name;
    if (entry.kind === 'directory') {
      files.push(...await listFiles(entry, extension, `${path}/`));
    } else if (extension.test(entry.name)) {
      files.push({ path, handle: entry });
    }
  }
  return files.sort((a, b) => a.path.localeCompare(b.path));
}

export async function drawingFiles(project) {
  const drawings = new Map();
  if (!project) return drawings;
  try {
    const scenes = await project.getDirectoryHandle('scenes');
    const directory = await scenes.getDirectoryHandle('diagrams');
    for (const { path, handle } of await listFiles(directory, /\.excalidraw$/)) {
      drawings.set(path.replace(/\.excalidraw$/, ''), handle);
    }
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error;
  }
  return drawings;
}

export async function readNote({ handle, read }) {
  const file = await handle?.getFile();
  const source = file ? await file.text() : await read();
  return { saved: source.replaceAll('\r\n', '\n'), crlf: source.includes('\r\n'), modified: file?.lastModified };
}

export async function writeFile(handle, content) {
  const stream = await handle.createWritable();
  await stream.write(content);
  await stream.close();
}

async function resolveFile(directory, path, create) {
  const parts = path.split('/');
  const filename = parts.pop();
  for (const name of parts) directory = await directory.getDirectoryHandle(name, { create });
  return directory.getFileHandle(filename, { create });
}

export async function readFile(directory, path) {
  const handle = await resolveFile(directory, path, false);
  return handle.getFile();
}

export async function saveFiles(directory, files, { createOnly = false } = {}) {
  const existing = [];
  for (const { path } of files) {
    try {
      await resolveFile(directory, path, false);
      existing.push(path);
    } catch (error) {
      if (error.name !== 'NotFoundError') throw error;
    }
  }
  if (existing.length && createOnly) throw new Error(`${existing[0]} already exists. Choose a different filename.`);
  if (existing.length && !confirm(`Replace ${existing.join(' and ')}?`)) {
    throw new DOMException('Save canceled', 'AbortError');
  }
  const handles = [];
  for (const { path, content } of files) {
    const handle = await resolveFile(directory, path, true);
    await writeFile(handle, content);
    handles.push(handle);
  }
  return handles;
}

export function download(blob, name) {
  const link = document.createElement('a');
  link.download = name;
  link.href = URL.createObjectURL(blob);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
