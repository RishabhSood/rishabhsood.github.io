import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { Excalidraw, exportToBlob, loadFromBlob, serializeAsJSON } from '@excalidraw/excalidraw';
import '@excalidraw/excalidraw/index.css';
import { download, saveFiles } from './files.js';

export function mount(getProject, insert, connectProject) {
  const status = document.querySelector('#drawing-status');
  const input = document.querySelector('#scene-file');
  const name = document.querySelector('#diagram-name');
  const root = createRoot(document.querySelector('#canvas'));
  let api, editing, saved, version = 0;
  const exportButton = document.querySelector('#export');
  const fit = document.querySelector('#fit-drawing');
  const connect = document.querySelector('#connect-drawing');
  function fitDrawing() {
    api.scrollToContent(api.getSceneElements(), { fitToViewport: true, viewportZoomFactor: .8 });
  }
  fit.onclick = fitDrawing;
  connect.onclick = async () => {
    try {
      await connectProject();
      if (getProject()) status.textContent = 'Project connected. Export saves both the editable scene and PNG.';
    } catch (error) { status.textContent = error.name === 'AbortError' ? 'Connection canceled' : error.message; }
  };
  function mode(stem) {
    editing = stem;
    exportButton.textContent = stem ? 'Update drawing' : 'Export PNG & insert';
  }
  function render(initialData) {
    root.render(createElement(Excalidraw, {
      key: ++version,
      initialData: {
        ...initialData,
        appState: { ...initialData?.appState, theme: document.documentElement.dataset.theme }
      },
      autoFocus: true,
      excalidrawAPI: instance => {
        api = instance;
        status.textContent = getProject() ? '' : 'Connect a project to save the scene and PNG together. Otherwise, save both downloads separately.';
        if (initialData) requestAnimationFrame(fitDrawing);
      }
    }));
  }
  async function open(file, stem) {
    const elements = api?.getSceneElements();
    if (elements?.length && saved !== JSON.stringify(elements) && !confirm('Replace the current drawing? Save the scene first to keep your changes.')) return;
    const scene = await loadFromBlob(file);
    name.value = stem || file.name.replace(/\.(excalidraw|json)$/i, '');
    mode(stem);
    saved = JSON.stringify(scene.elements);
    render(scene);
  }
  document.querySelector('#load-drawing').onclick = () => input.click();
  input.onchange = async () => {
    const [file] = input.files;
    if (!file) return;
    input.value = '';
    try { await open(file); }
    catch (error) { status.textContent = `Could not open scene: ${error.message}`; }
  };
  name.oninput = () => { if (name.value !== editing) mode(); };

  async function save(png) {
    const stem = name.value.trim().replaceAll('\\', '/');
    if (!/^[\w-]+(?:\/[\w-]+)*$/.test(stem)) throw new Error('Use a path like gpu/scheduler, without an extension.');
    const elements = api.getSceneElements();
    if (!elements.length) throw new Error('Draw something before exporting.');
    const appState = api.getAppState();
    const files = api.getFiles();
    const scenePath = `scenes/diagrams/${stem}.excalidraw`;
    const path = png ? `assets/posts/${stem}.png` : scenePath;
    const scene = new Blob([serializeAsJSON(elements, appState, files, 'local')], { type: 'application/json' });
    const content = png
      ? await exportToBlob({ elements, files, appState: { ...appState, exportBackground: true }, mimeType: 'image/png' })
      : scene;
    const project = getProject();
    if (project) {
      const outputs = [{ path: scenePath, content: scene }];
      if (png) outputs.push({ path, content });
      await saveFiles(project, outputs);
      saved = JSON.stringify(elements);
    } else download(content, path.split('/').pop());
    const message = project ? `Saved ${path}` : `Move the downloaded file to ${path}`;
    if (png) await insert(`/${path}`, message, editing === stem);
    else status.textContent = message;
  }
  for (const id of ['save-drawing', 'export']) {
    document.getElementById(id).onclick = async event => {
      const button = event.currentTarget;
      button.disabled = true;
      try { await save(id === 'export'); }
      catch (error) { status.textContent = error.name === 'AbortError' ? 'Save canceled' : error.message; }
      finally { button.disabled = false; }
    };
  }
  return {
    open,
    resume() {
      mode();
      if (!api) render();
      else api.updateScene({ appState: { theme: document.documentElement.dataset.theme } });
    }
  };
}
