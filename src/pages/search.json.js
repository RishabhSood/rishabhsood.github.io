import { notes, termLink } from '../lib/library.mjs';
import { experience } from '../lib/work.mjs';

export function GET() {
  return Response.json([
    ...notes.map(n => ({ href: n.href, title: n.title, source: 'Notes', text: n.description })),
    ...notes.flatMap(n => n.terms.filter(c => c.id in n.mentions || c.id in n.headingMentions).map(c => ({
      href: termLink(n, c), title: [c.name, c.expansion].filter(Boolean).join(' · '),
      source: `Term in ${n.title}`, text: `${c.meaning} ${c.aliases.join(' ')}`
    }))),
    ...experience.map(({ id, org, role, text }) => ({ href: `/experience/#${id}`, title: `${org} · ${role}`, source: 'Experience', text })),
    ...notes.flatMap(n => n.sections.map(s => ({
      href: s.id ? `${n.href}#${s.id}` : n.href, title: s.title || n.title, source: n.title, text: s.text
    })))
  ]);
}
