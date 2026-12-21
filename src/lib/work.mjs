import { load } from 'cheerio/slim';
import { compiledContent } from '../../_tabs/about.md';

const $ = load(await compiledContent());
export const currentRole = $('#career + article h3').text().trim();
if (!currentRole) throw new Error('Expected a current role under Career in _tabs/about.md');

export const experience = $('article').toArray().map(node => {
  const entry = $(node);
  const id = entry.attr('id');
  const org = entry.find('header a').text().trim();
  const role = entry.find('h3').text().trim();
  if (!id || !org || !role) throw new Error('Each Experience article needs an id, organization link and role in _tabs/about.md');
  const metadata = entry.find('header small').map((_, el) => $(el).text()).get().join(' ');
  const details = entry.children().not('header').text();
  return { id, org, role, text: `${metadata} ${details}`.replace(/\s+/g, ' ').trim() };
});
