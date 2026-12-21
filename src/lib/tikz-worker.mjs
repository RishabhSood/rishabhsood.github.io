import { parentPort } from 'node:worker_threads';
import tikz from 'node-tikzjax';

await tikz.load();
parentPort.postMessage('ready');
parentPort.on('message', async source => {
  // TikZJax only exposes TeX diagnostics through its worker's console.
  const log = console.log;
  let diagnostic;
  console.log = line => {
    if (!diagnostic && typeof line === 'string' && line.startsWith('! ')) diagnostic = line.slice(2, 300);
  };
  try {
    const svg = await tikz.default(source, { showConsole: true, tikzLibraries: 'arrows.meta,calc,positioning' });
    if (diagnostic) throw new Error(diagnostic);
    if (!/<(?:path|circle|ellipse|rect|line|polyline|polygon|text)\b/.test(svg)) throw new Error('Empty diagram.');
    parentPort.postMessage({ svg });
  } catch (error) {
    parentPort.postMessage({ error: diagnostic || error.message });
  } finally {
    console.log = log;
  }
});
