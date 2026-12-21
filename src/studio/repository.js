const posts = import.meta.glob('/_posts/**/*.{md,mdx}', { query: '?raw', import: 'default' });
const scenes = import.meta.glob('/scenes/diagrams/**/*.excalidraw', { query: '?raw', import: 'default' });

export const repository = {
  name: '_posts',
  notes: Object.entries(posts).map(([path, read]) => ({ path: path.slice('/_posts/'.length), read })),
  drawings: new Map(Object.entries(scenes).map(([path, read]) => [
    path.slice('/scenes/diagrams/'.length, -'.excalidraw'.length),
    { getFile: async () => new File([await read()], path.split('/').pop(), { type: 'application/json' }) }
  ]))
};
