import { createStore, get, set, del } from 'idb-keyval';
import { drawingFiles, listFiles } from './files.js';
import { repository } from './repository.js';

const $ = id => document.getElementById(id);
const settings = $('settings-dialog');
const store = createStore('encode-studio', 'folders');
const key = 'posts-root';
let remembered;

async function resolveRoot({ handle, project }) {
  let folder = handle;
  if (project) {
    try { folder = await handle.getDirectoryHandle('_posts'); }
    catch (error) {
      if (error.name !== 'NotFoundError') throw error;
      throw new Error('Select the repository root containing _posts, or use Choose posts folder.');
    }
  }
  const root = project ? handle : undefined;
  const [notes, drawings] = await Promise.all([listFiles(folder), drawingFiles(root)]);
  return { name: folder.name, folder, project: root, notes, drawings };
}

export function setupWorkspace(activate, report, refreshRepository) {
  // Changes to the raw file globs must not reload the editor during a save or export.
  if (import.meta.hot) {
    import.meta.hot.accept('./repository.js', updated => {
      if (updated) refreshRepository(Object.assign(repository, updated.repository));
    });
  }
  let busy = false;
  function display(root) {
    activate(root);
    $('start-reconnect').hidden = $('reconnect').hidden = true;
    $('reset-root').hidden = !remembered;
    $('root-name').textContent = root.project ? `${root.project.name} / ${root.name}` : root.name;
    $('root-description').textContent = root === repository
      ? 'Repository preview. Connect the project to save in place, or save a copy.'
      : root.project ? 'Connected project. Notes and diagrams save locally.' : 'Connected folder. Notes save here; diagrams download separately.';
  }

  async function change(action) {
    if (busy) return;
    busy = true;
    $('settings-status').textContent = '';
    const controls = ['folder', 'project', 'reset-root', 'reconnect', 'start-reconnect', 'start-edit', 'start-new', 'new', 'open'];
    for (const id of controls) $(id).disabled = true;
    try {
      await action();
    } finally {
      busy = false;
      for (const id of controls) $(id).disabled = false;
    }
  }

  async function choose(project) {
    const handle = await window.showDirectoryPicker({ mode: 'readwrite' });
    const choice = { handle, project };
    const root = await resolveRoot(choice);
    let message = 'Folder connected';
    try {
      await set(key, choice, store);
      remembered = choice;
    } catch (error) {
      message = `Connected for this session only: ${error.message}`;
    }
    display(root);
    settings.close();
    report(message, remembered !== choice);
  }

  function showError(error) {
    if (error.name === 'AbortError') return;
    if (settings.open) $('settings-status').textContent = error.message;
    else report(error.message, true);
  }
  $('settings').onclick = () => {
    $('settings-status').textContent = '';
    settings.showModal();
  };
  $('folder').onclick = () => change(() => choose(false)).catch(showError);
  const connectProject = () => change(() => choose(true));
  $('project').onclick = () => connectProject().catch(showError);
  $('reset-root').onclick = () => change(async () => {
    await del(key, store);
    remembered = undefined;
    display(repository);
    settings.close();
    report('Using repository posts');
  }).catch(showError);
  $('reconnect').onclick = () => change(async () => {
    if (await remembered.handle.requestPermission({ mode: 'readwrite' }) !== 'granted') {
      throw new Error('Access not granted. Choose another folder in Studio settings.');
    }
    display(await resolveRoot(remembered));
    report('Folder reconnected');
  }).catch(showError);

  display(repository);
  if (!window.showDirectoryPicker) {
    $('directory-actions').hidden = true;
    $('root-help').textContent = 'Folder access needs a supported browser such as Chrome or Edge on localhost.';
    return;
  }
  change(async () => {
    remembered = await get(key, store);
    if (!remembered) return;
    $('reset-root').hidden = false;
    $('start-reconnect').hidden = $('reconnect').hidden = false;
    $('start-reconnect').textContent = $('reconnect').textContent = `Reconnect ${remembered.handle.name}`;
    if (await remembered.handle.queryPermission({ mode: 'readwrite' }) === 'granted') {
      display(await resolveRoot(remembered));
    } else {
      report('Showing repository posts until you reconnect the saved folder.');
    }
  }).catch(showError);
  return connectProject;
}
