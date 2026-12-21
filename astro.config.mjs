import { cpSync, existsSync } from 'node:fs';
import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { highlighting, markdown } from './src/lib/markdown.mjs';
import { definitionUpdates } from './src/lib/learning.mjs';

const noteUpdates = {
  name: 'encode-rs:note-updates',
  apply: 'serve',
  hotUpdate: {
    order: 'post',
    handler({ file, modules, timestamp, server }) {
      const env = this.environment;
      if (env.config.consumer !== 'server' || !modules.length || !/\/_posts\/.*\.mdx?$/.test(file)) return;
      // Invalidate the note and its importers before Astro broadcasts a reload to every tab.
      const invalidated = new Set();
      for (const mod of modules) env.moduleGraph.invalidateModule(mod, invalidated, timestamp, true);
      const evaluated = env.runner.evaluatedModules;
      for (const mod of invalidated) {
        const cached = mod.id && evaluated.getModuleById(mod.id);
        if (cached) evaluated.invalidateModule(cached);
      }
      server.environments.client.hot.send('encode:notes-changed', {});
      return [];
    }
  }
};

const publishing = {
  name: 'encode-rs',
  hooks: {
    'astro:config:setup': ({ command, injectRoute }) => {
      if (command === 'dev') {
        injectRoute({ pattern: '/studio', entrypoint: './src/studio/Editor.astro' });
        injectRoute({ pattern: '/studio/preview', entrypoint: './src/studio/preview.js', prerender: false });
        injectRoute({ pattern: '/studio/assistant', entrypoint: './src/studio/assistant-api.js', prerender: false });
      }
    },
    'astro:build:done': ({ dir }) => {
      for (const name of ['img', 'info', 'posts', 'scenes']) {
        if (name === 'scenes' && !existsSync('assets/scenes')) continue;
        cpSync(`assets/${name}`, new URL(`assets/${name}`, dir), { recursive: true });
      }
      cpSync(new URL('sitemap-index.xml', dir), new URL('sitemap.xml', dir));
    }
  }
};

export default defineConfig({
  site: 'https://rishabhsood.github.io',
  trailingSlash: 'always',
  integrations: [mdx(), sitemap(), publishing],
  markdown: {
    processor: unified(markdown),
    ...highlighting
  },
  redirects: {
    '/Machine-Learning': '/categories/machine-learning/',
    '/Quantum-Computing': '/categories/quantum-computing/',
    '/archives': '/notes/',
    '/about': '/experience/'
  },
  devToolbar: { enabled: false },
  vite: {
    plugins: [definitionUpdates, noteUpdates],
    server: { watch: { usePolling: Boolean(process.env.REMOTE_CONTAINERS), ignored: ['**/.studio/**'] } }
  }
});
