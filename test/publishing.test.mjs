import assert from 'node:assert/strict';
import { existsSync, globSync, readFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import test from 'node:test';
import { load } from 'cheerio';
import katex from 'katex';
import { createMarkdownProcessor, parseFrontmatter } from '@astrojs/markdown-remark';
import { markdown } from '../src/lib/markdown.mjs';
import { mathOptions } from '../src/lib/math.mjs';
import { delimiters, searchCommands } from '../src/studio/latex.js';
import { noteTemplate, suggestedSlug } from '../src/studio/new-note.js';
import { notePath, noteSlug } from '../src/lib/note-paths.mjs';
import { organizeChapters } from '../src/lib/chapters.mjs';
import { isCorrect, validateQuiz } from '../src/lib/quiz.mjs';
import { POST as preview } from '../src/studio/preview.js';

test('explicit terms annotate every mention without altering code, math or links', async () => {
  const renderer = await createMarkdownProcessor({ ...markdown, syntaxHighlight: false });
  const { code, metadata } = await renderer.render(
    '```import-definitions\nfrom: glossary\nterms: [gpu]\n```\n\n' +
    '## Example\n\nGPU and GPU. [[cs7295-gpu-hw-sw#gpu-warp-scheduling|Scheduling]]\n\n`[[sample]] GPU` $GPU$ [GPU](https://example.org)\n\n## Next\n\nGPU'
  );
  const $ = load(code);
  assert.equal($('[data-term=gpu]').length, 3);
  assert.equal($('#term-gpu').length, 1);
  assert.equal($('code').text(), '[[sample]] GPU');
  assert.equal($('a').first().attr('href'), '/posts/cs7295-gpu-hw-sw/#gpu-warp-scheduling');
  assert.equal(metadata.frontmatter.terms[0].from, 'cs7295-gpu-hw-sw');
  assert.equal(metadata.frontmatter.outgoing['cs7295-gpu-hw-sw'], 'example');
  assert.equal($('.katex annotation').text(), 'GPU');
});

test('local terms apply throughout one note and only explicit imports cross note boundaries', async () => {
  const renderer = await createMarkdownProcessor({ ...markdown, syntaxHighlight: false });
  const { code, metadata } = await renderer.render([
    '## Thread block',
    'Thread block, blocks and thread blocks. GPU is not imported.',
    '```definition\nterm: Block\naliases: [blocks]\nmeaning: A unit of work.\n```',
    '```import-definitions\nfrom: cs7295-gpu-hw-sw\nterms: [thread-block]\n```'
  ].join('\n\n'));
  const $ = load(code);
  assert.equal($('[data-term=thread-block]').length, 2);
  assert.equal($('[data-term=block]').text(), 'blocks');
  assert.equal($('h2 button, [data-term=gpu], pre').length, 0);
  assert.equal(metadata.frontmatter.terms.find(term => term.id === 'thread-block').from, 'cs7295-gpu-hw-sw');
  const other = await renderer.render('Thread blocks. GPU.');
  assert.doesNotMatch(other.code, /data-term/);
  assert.deepEqual(other.metadata.frontmatter.terms, []);
});

test('promoted definitions require explicit imports and keep their source and heading targets', async () => {
  const renderer = await createMarkdownProcessor({ ...markdown, syntaxHighlight: false });
  const plain = await renderer.render('A quantum bit is a qubit.');
  assert.doesNotMatch(plain.code, /data-term/);
  const { code, metadata } = await renderer.render(
    '## Quantum bits\n\n```import-definitions\nfrom: glossary\nterms: [qubit]\n```'
  );
  assert.doesNotMatch(code, /data-term/);
  assert.equal(metadata.frontmatter.headingMentions.qubit, 'quantum-bits');
  assert.equal(metadata.frontmatter.terms[0].from, 'qubits-quantum-states-complex-vector-spaces');
  await assert.rejects(renderer.render('```import-definitions\nfrom: glossary\nterms: [thread-block]\n```'), /No definition/);
  await assert.rejects(renderer.render('```definition\nterm: Test\nmeaning: Example\nglobal: "false"\n```'), /true or false/);
});

test('chapter pages follow sibling order and visit descendants before the next sibling', () => {
  const root = { slug: 'course' }, standalone = { slug: 'essay' };
  const notes = [root, standalone, { slug: 'last', parent: 'course', order: 2 },
    { slug: 'nested', parent: 'first' }, { slug: 'first', parent: 'course', order: 1 }];
  assert.deepEqual(organizeChapters(notes), [root, standalone]);
  assert.equal(standalone.series, undefined);
  assert.deepEqual(root.series.map(p => [p.slug, p.number]), [
    ['course', ''], ['first', '1'], ['nested', '1.1'], ['last', '2']
  ]);
  assert.equal(root.tree[1].children[0].slug, 'nested');
  assert.throws(() => organizeChapters([{ slug: 'a', parent: 'missing' }]), /Missing parent/);
  assert.throws(() => organizeChapters([{ slug: 'a', parent: 'b' }, { slug: 'b', parent: 'a' }]), /Circular/);
  assert.throws(() => organizeChapters([{ slug: 'a', chapterDepth: 2 }, { slug: 'b', parent: 'a' }]), /not both/);
});

test('a section group includes its introduction and every chapter until the next group', () => {
  const note = { slug: 'lectures', chapterDepth: 3, sections: [
    { id: 'intro', depth: 3 }, { id: 'part', depth: 2 }, { id: 'first', depth: 3 },
    { id: 'detail', depth: 4 }, { id: 'second', depth: 3 }, { id: 'next-part', depth: 2 }, { id: 'third', depth: 3 }
  ] };
  organizeChapters([note]);
  assert.deepEqual(note.chapters.map(c => c.start), ['intro', 'part', 'second', 'next-part']);
  assert.deepEqual(note.tree[1].children.map(c => c.id), ['first', 'second']);
  assert.throws(() => organizeChapters([{ ...note, chapterDepth: 4 }]), /at least two/);
});

test('quiz grading checks full sets, whole case-insensitive answers and numeric tolerance', () => {
  const multi = { type: 'multi', answer: [2, 5] };
  assert.ok(isCorrect(multi, ['5', '2']));
  assert.ok(!isCorrect(multi, ['2']));
  assert.ok(!isCorrect(multi, ['2', '5', '8']));
  assert.ok(isCorrect({ type: 'single', answer: 0 }, '0'));
  const keyword = { type: 'keyword', answer: 'Warp' };
  assert.ok(isCorrect(keyword, ' wArP '));
  assert.ok(!isCorrect(keyword, 'warps'));
  const numeric = { type: 'numeric', answer: 1.4 };
  assert.ok(!isCorrect(numeric, '1.41'));
  assert.ok(isCorrect({ ...numeric, tolerance: .01 }, '1.41'));
  assert.ok(!isCorrect({ ...numeric, tolerance: .01 }, '1.411'));
  assert.ok(!isCorrect({ type: 'numeric', answer: 0 }, ''));
  assert.throws(() => validateQuiz({ ...numeric, question: 'Estimate', tolerance: -1 }), /Tolerance/);
  assert.throws(() => validateQuiz({ ...multi, question: 'Choose', options: [2, 3] }), /correct options/);
});

test('Studio paths preserve nested folders without changing or escaping the note URL', () => {
  const path = notePath('_posts\\Computer Systems\\GPU\\2026-01-01-CUDA.mdx');
  assert.equal(path, 'Computer Systems/GPU/2026-01-01-CUDA.mdx');
  assert.equal(noteSlug(path), noteSlug('Graphics/CUDA.md'));
  for (const invalid of ['../file.md', 'C:\\temp\\test.md', 'abc//file.md', 'dir/../file.md', '/file.md', 'a.js', '2026-01-01-.md']) {
    assert.throws(() => notePath(invalid), /relative path/);
  }
});

test('new notes preserve Markdown punctuation in metadata and have no sample body', () => {
  const title = 'Notes: "Résumé" & linear algebra';
  const description = 'Line one\n---\n# Not a new heading';
  const date = '2026-12-15';
  const input = { title, description, date, categories: 'Math, Computer Science', tags: 'gpu,  ,ml' };
  const { frontmatter, content } = parseFrontmatter(noteTemplate(input));
  assert.equal(suggestedSlug(title), 'notes-resume-linear-algebra');
  assert.deepEqual(frontmatter, { title, description, date, categories: ['Math', 'Computer Science'], tags: ['gpu', 'ml'] });
  assert.equal(content.trim(), '');
  const child = parseFrontmatter(noteTemplate({ ...input, parent: 'course', order: '2' }));
  assert.deepEqual(child.frontmatter, { ...frontmatter, parent: 'course', order: 2 });
  assert.throws(() => noteTemplate({ ...input, parent: 'course', order: '0' }), /positive chapter/);
  assert.throws(() => noteTemplate({ ...input, description: '   ' }), /description/);
});

test('figures preserve rich captions, nearby prose and unrelated emphasis', async () => {
  const renderer = await createMarkdownProcessor({ ...markdown, syntaxHighlight: false });
  const { code } = await renderer.render([
    'Before\n![Diagram](assets/posts/diagram.png){: w="480"}\n_Figure 1: [Example](#example) $x$_',
    '![Test](</assets/posts/test.png> "Simple caption")',
    '![No caption](test.png)', '_An unrelated thought._',
    '![Second](test.png)', '_Figure 2: A comparison_',
    'After ![Inline](image.png) text'
  ].join('\n\n'));
  const $ = load(code);
  assert.equal($('figure').length, 4);
  assert.equal($('figure img').first().attr('width'), '480');
  assert.equal($('figcaption a').attr('href'), '#example');
  assert.equal($('figcaption .katex annotation').text(), 'x');
  assert.equal($('figcaption').eq(1).text(), 'Simple caption');
  assert.equal($('figcaption').last().text(), 'Figure 2: A comparison');
  assert.equal($('p em').text(), 'An unrelated thought.');
  assert.equal($('p').first().text().trim(), 'Before');
  assert.equal($('p').last().text(), 'After  text');
});

test('preview keeps heading locations and separates display math, tables, diagrams and listings', async () => {
  const body = [
    '---', 'title: Test', '---', 'import Example from "./component";', '',
    '## Explore', '', '<Example />', '', '$$', 'x^2', '$$', '',
    '| a | b |', '| - | - |', '| 1 | 2 |', '',
    '```mermaid', 'flowchart LR', 'A-->B', '```', '',
    '```js', 'const a = 3;', '```'
  ].join('\n');
  const request = new Request('http://localhost/studio/preview/', { method: 'POST', body });
  const { code, outline } = await (await preview({ request })).json();
  const $ = load(code);
  assert.equal(outline[0].line, 6);
  assert.equal($('h2').attr('id'), outline[0].id);
  assert.match($('blockquote').text(), /Interactive component: Example/);
  assert.equal($('.table-scroll > table td').length, 2);
  assert.equal($('.katex-display').length, 1);
  assert.equal($('code.mermaid').length, 1);
  assert.equal($('.listing').length, 1);
  assert.equal($('.listing .code-bar').text(), 'js');
  assert.equal($('.listing code').text(), 'const a = 3;');
});

test('LaTeX reference ranks commands, renders every example and respects existing math', () => {
  for (const { code } of searchCommands('')) katex.renderToString(code, mathOptions);
  assert.equal(searchCommands('\\Gamma')[0].code, '\\Gamma');
  assert.equal(searchCommands('gradient')[0].code, '\\nabla f');
  assert.equal(searchCommands('gradient', 'Greek').length, 0);
  const matrix = searchCommands('bmatrix')[0].code;
  for (const prefix of ['$$\nx + ', 'Inline $x + ', 'Inline $$x + ']) {
    assert.deepEqual(delimiters(prefix, prefix.length, matrix), ['', '']);
  }
  const text = 'Cost: \\$5. Compare $x$ with ';
  assert.deepEqual(delimiters(text, text.length, '\\alpha'), ['$', '$']);
  assert.deepEqual(delimiters('', 0, matrix), ['\n\n$$\n', '\n$$\n\n']);
});

const diagram = drawing => `\`\`\`tikz State transition\n\\begin{tikzpicture}\n${drawing}\n\\end{tikzpicture}\n\`\`\``;

test('Studio previews prose and headings independently of unfinished TikZ diagrams', async () => {
  const post = (body, query = '') => preview({ request: new Request(`http://localhost/studio/preview/${query}`, {
    method: 'POST', body
  }) });
  const arrow = '\\draw[<->] (0,0) -- (2,0) node[right] {$x_1$};';
  const body = `---\ntitle: Graphs\n---\n\n${diagram('\\draw (0,0) circle (1)')}\n\n## Next\n\nStill here.\n\n${diagram(arrow)}`;
  const response = await post(body);
  assert.equal(response.status, 200);
  const { code, outline } = await response.json();
  const $ = load(code);
  assert.equal($('p').text(), 'Still here.');
  assert.equal(outline[0].title, 'Next');
  assert.deepEqual(await (await post(body, '?outline')).json(), { outline });
  const slots = $('figure.tikz > [data-tikz]');
  assert.deepEqual(slots.toArray().map(slot => slot.attribs['data-line']), ['5', '15']);
  assert.equal(slots.last().attr('data-tikz'), `\\begin{tikzpicture}\n${arrow}\n\\end{tikzpicture}`);
  assert.equal($('.tikz img').length, 0);
  const source = slots.first().attr('data-tikz');
  const broken = await post(source, '?tikz');
  assert.equal(broken.status, 422);
  assert.match((await broken.json()).error, /semicolon/);
  const fixed = await post(source.replace('circle (1)', 'circle (1);'), '?tikz');
  assert.match((await fixed.json()).src, /^data:image\/svg\+xml;base64,/);
});

test('publishing compiles multiple independent, self-contained TikZ images', async () => {
  const renderer = await createMarkdownProcessor({ ...markdown, syntaxHighlight: false });
  await assert.rejects(renderer.render(diagram('\\draw (0,0) circle (1)')), /TikZ at line 1: .*semicolon/);
  const arrow = diagram('\\draw[->] (0,0) -- (2,0) node[right] {$x_1$};');
  const { code } = await renderer.render(`${arrow}\n\n${diagram('\\draw (0,0) circle (1);')}`);
  const $ = load(code);
  assert.equal($('[data-tikz]').length, 0);
  assert.equal($('.listing, script, svg').length, 0);
  assert.equal($('.tikz figcaption').first().text(), 'State transition');
  const images = $('.tikz img').toArray();
  assert.equal(images.length, 2);
  const [first, second] = images.map(img => {
    assert.equal(img.attribs.alt, 'State transition');
    assert.match(img.attribs.src, /^data:image\/svg\+xml;base64,/);
    return Buffer.from(img.attribs.src.split(',')[1], 'base64').toString();
  });
  const svg = load(first, { xml: true });
  assert.ok(svg('path').length >= 2);
  assert.equal(svg('text').text(), 'x1');
  assert.match(svg('style').text(), /data:font\/ttf;base64,/);
  assert.doesNotMatch(first, /@import|<script/);
  assert.match(second, /<path /);
  assert.doesNotMatch(second, /<text /);
});

test('every published section, internal link, diagram source and asset resolves', () => {
  assert.ok(existsSync('dist/index.html'), 'Run npm run build first');
  assert.ok(!existsSync('dist/studio'), 'The editor is local only');
  const home = load(readFileSync('dist/index.html', 'utf8'));
  assert.equal(home('a[href="/studio/"]').length, 0);
  const resume = load(readFileSync('dist/resume/index.html', 'utf8'));
  assert.equal(resume('[data-pdf]').attr('data-pdf'), resume('a[download]').attr('href'));
  const ids = new Map();
  const links = [];
  for (const file of globSync('dist/**/*.html')) {
    const path = '/' + relative('dist', file).split(sep).join('/').replace(/index\.html$/, '');
    const $ = load(readFileSync(file, 'utf8'));
    ids.set(path, new Set($('[id]').map((_, el) => el.attribs.id).get()));
    if (path.startsWith('/posts/')) {
      assert.equal($('.katex-error').length, 0, `Invalid TeX in ${path}`);
      const terms = JSON.parse($('.prose').attr('data-definitions'));
      for (const term of terms) {
        assert.equal($(`[id="term-${term.id}"]`).length, 1);
        if (term.from) {
          assert.ok(term.href.startsWith(`/posts/${term.from}/`), `Missing source for ${term.id} in ${path}`);
          links.push([path, new URL(term.href, 'https://test.invalid')]);
        }
      }
      for (const el of $('self-check')) validateQuiz(JSON.parse(el.attribs['data-quiz']));
      assert.doesNotMatch($('.prose').text(), /\{:\s*(?:\.prompt-|w(?:idth)?=)/, path);
    }
    for (const el of $('[href], [src]')) {
      const target = new URL(el.attribs.href ?? el.attribs.src, `https://test.invalid${path}`);
      if (target.origin === 'https://test.invalid') links.push([path, target]);
    }
  }
  const index = JSON.parse(readFileSync('dist/search.json', 'utf8'));
  for (const entry of index) links.push(['search', new URL(entry.href, 'https://test.invalid')]);
  for (const [from, target] of links) {
    const path = decodeURIComponent(target.pathname);
    assert.ok(ids.has(path) || existsSync(join('dist', path)), `${from} links to missing ${path}`);
    if (target.hash) assert.ok(ids.get(path)?.has(decodeURIComponent(target.hash.slice(1))), `${from} links to missing ${path}${target.hash}`);
  }
});

test('Experience and search preserve the About entries, nested achievements and technology stacks', () => {
  const source = load(readFileSync('_tabs/about.md', 'utf8'));
  const $ = load(readFileSync('dist/experience/index.html', 'utf8'));
  const search = JSON.parse(readFileSync('dist/search.json', 'utf8')).filter(item => item.source === 'Experience');
  const text = node => node.text().replace(/\s+/g, ' ').trim();
  assert.equal(search.length, source('article').length);
  for (const node of source('article')) {
    const entry = source(node);
    const id = entry.attr('id');
    const published = $(`article#${id}`);
    assert.equal(text(published), text(entry), id);
    assert.equal(published.find('li li').length, entry.find('li li').length);
    assert.equal(published.find('code').length, entry.find('code').length);
    assert.equal(published.find('header a').attr('href'), entry.find('header a').attr('href'));
    const result = search.find(item => item.href === `/experience/#${id}`);
    assert.equal(result.title, `${text(entry.find('header a'))} · ${text(entry.find('h3'))}`);
    for (const detail of entry.find('small, li, p')) assert.ok(result.text.includes(text(source(detail))), id);
  }
  const home = load(readFileSync('dist/index.html', 'utf8'));
  const role = text($('#career + article h3'));
  assert.ok(role && text($('#background + p')).includes(role));
  for (const selector of ['title', '.role']) assert.ok(home(selector).text().includes(role));
  assert.ok(home('meta[name=description]').attr('content').includes(role));
});

test('the definitions tab groups shared references and links heading-only terms without inventing a button', () => {
  const $ = load(readFileSync('dist/notes/definitions/index.html', 'utf8'));
  assert.equal($('#term-global, #terms h2 small').length, 0);
  const qubit = $('article[id="global:qubit"]');
  assert.equal(qubit.length, 1);
  assert.ok(qubit.find('a[href="/posts/an-introduction-to-quantum-computing/#term-qubit"]').length);
  assert.ok(qubit.find('a[data-source="qubits-quantum-states-complex-vector-spaces"]').length);
  assert.equal($('article a[href="/posts/quantum-cryptography/#bb84-protocol"]').length, 1);
  const biases = $('article').filter((_, article) => $(article).find('h2 a').text() === 'Bias');
  assert.equal(biases.length, 2);
  assert.notEqual(biases.first().find('p').text(), biases.last().find('p').text());
  for (const entry of biases) assert.equal($(entry).find('[data-source]').length, 1);
});

test('library counts and filtered listings group nested pages under one collection', () => {
  const library = load(readFileSync('dist/notes/index.html', 'utf8'));
  const root = '/posts/an-introduction-to-quantum-computing/';
  assert.equal(Number(library('[data-folder-link=""] small').text()), library('[data-note]').length);
  assert.equal(library('[data-folder-link="Quantum Computing"] small').text(), '1');
  assert.equal(library('[data-folder-link^="Quantum Computing/"]').length, 0);
  assert.equal(library('[data-note][data-folder^="Quantum Computing"]').length, 1);
  const card = library(`[data-note="${root}"]`);
  const pages = JSON.parse(card.attr('data-series'));
  assert.ok(pages.some(page => page.href === '/posts/universal-quantum-gates/'));
  const summary = card.find('.eyebrow').text().trim();
  assert.match(summary, new RegExp(` / \\d+ min / ${pages.length - 1} chapters$`));
  for (const taxonomy of ['tags', 'categories']) {
    const page = load(readFileSync(`dist/${taxonomy}/quantum-computing/index.html`, 'utf8'));
    assert.deepEqual(page('[data-note]').map((_, node) => node.attribs['data-note']).get(), [root]);
    assert.equal(page('[data-note] .eyebrow').text().trim(), summary);
    const index = load(readFileSync(`dist/${taxonomy}/index.html`, 'utf8'));
    const link = index(`main a[href="/${taxonomy}/quantum-computing/"]`);
    assert.equal(link.find('small, .eyebrow').text().trim(), '1 note');
    if (taxonomy === 'categories') {
      assert.deepEqual(link.closest('section').find('a[href^="/posts/"]').map((_, el) => el.attribs.href).get(), [root]);
    }
  }
});

test('the map links shared definitions between courses without a direct backlink', () => {
  const library = load(readFileSync('dist/notes/index.html', 'utf8'));
  const gpu = library('.map header a[href="/posts/cs7295-gpu-hw-sw/"]').closest('section');
  assert.equal(gpu.find('.connection.shared:not(.direct) a[href="/posts/CS6603-ai-ethics-society/#term-ml"]').text(), 'ML');
  const ethics = library('.map header a[href="/posts/CS6603-ai-ethics-society/"]').closest('section');
  assert.equal(ethics.find('.connection.shared:not(.direct) a[href="/posts/cs7295-gpu-hw-sw/#term-ml"]').text(), 'ML');
});

test('nested posts keep their original URLs and multi-line matrices do not consume later sections', () => {
  const library = load(readFileSync('dist/notes/index.html', 'utf8'));
  const url = '/posts/deepmind-x-ucl-introduction-to-reinforcement-learning/';
  assert.equal(library(`[data-note="${url}"]`).attr('data-folder'), 'Machine Learning/Reinforcement Learning');
  const $ = load(readFileSync(`dist${url}index.html`, 'utf8'));
  assert.ok($('#-introduction-to-mdps-').length && $('#what-are-eligibility-traces').length);
  assert.ok($('.katex').length > 500);
  assert.ok($('.katex-display').length > 120);
});
