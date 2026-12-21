import rss from '@astrojs/rss';
import { notes } from '../lib/library.mjs';

export function GET({ site }) {
  return rss({
    title: 'encode.rs',
    description: 'Rishabh Sood’s technical notes and experiments',
    site,
    items: notes.map(n => ({ title: n.title, description: n.description, pubDate: n.date, link: n.href }))
  });
}
