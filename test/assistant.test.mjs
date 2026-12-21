import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { EditorState } from '@codemirror/state';
import { POST } from '../src/studio/assistant-api.js';
import { readAnswer } from '../src/studio/assistant-client.js';
import { contextChoices, mentionAt, mentionRanges, sectionContext, selectionContext } from '../src/studio/assistant-context.js';
import { readNote } from '../src/studio/files.js';

const origin = 'http://localhost:4321';
const project = { resource: 'example', project: 'notes', model: 'writing' };
const endpoint = 'https://example.services.ai.azure.com/api/projects/notes';

function post(action, data = {}, source = origin) {
  const request = new Request(`${origin}/studio/assistant/`, {
    method: 'POST', headers: { origin: source, 'content-type': 'application/json' },
    body: JSON.stringify({ action, ...data })
  });
  return POST({ request, clientAddress: '::1' });
}

function localSettings(t) {
  const cwd = process.cwd();
  const folder = mkdtempSync(join(tmpdir(), 'encode-assistant-'));
  process.chdir(folder);
  t.after(() => {
    process.chdir(cwd);
    rmSync(join(folder, '.studio', '.env.local'), { force: true });
    if (existsSync(join(folder, '.studio'))) rmdirSync(join(folder, '.studio'));
    rmdirSync(folder);
  });
}

test('Studio persists a write-only key and only uses it for the selected Foundry resource', async t => {
  localSettings(t);
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push({ url: String(url), key: options.headers['api-key'] });
    return Response.json({ value: [{ name: 'writing', modelName: 'example-model' }] });
  });
  assert.equal((await post('save', project, 'https://other.example')).status, 403);
  assert.equal((await post('save', { ...project, key: 'bad\nvalue' })).status, 400);
  assert.equal((await post('settings')).status, 200);
  const saved = await post('save', { ...project, key: 'fixture-1==' });
  assert.deepEqual(await saved.json(), { ...project, hasKey: true });
  assert.ok(existsSync(join('.studio', '.env.local')));
  assert.deepEqual(await (await post('settings')).json(), { ...project, hasKey: true });
  assert.equal((await post('deployments', { ...project, resource: 'another' })).status, 400);
  assert.equal(calls.length, 0);
  const list = await post('deployments', project);
  assert.deepEqual(await list.json(), { models: [{ title: 'writing', id: 'example-model' }] });
  assert.deepEqual(calls[0], { url: `${endpoint}/deployments?api-version=v1&deploymentType=ModelDeployment`, key: 'fixture-1==' });
  await post('save', { ...project, key: 'fixture-2' });
  await post('save', { ...project, model: 'review' });
  await post('deployments', project);
  assert.equal(calls[1].key, 'fixture-2');
  assert.equal((await post('ask', project)).status, 409);
  await post('forget');
  assert.deepEqual(await (await post('settings')).json(), { hasKey: false });
  assert.equal(existsSync(join('.studio', '.env.local')), false);
});

test('deployment discovery follows only project pages and reports restricted listings', async t => {
  localSettings(t);
  const pages = [
    Response.json({ value: [{ name: 'a' }], nextLink: `${endpoint}/deployments?next=2` }),
    Response.json({ value: [{ name: 'b' }] }),
    Response.json({ value: [], nextLink: 'https://unexpected.example/deployments' }),
    new Response(null, { status: 403 })
  ];
  t.mock.method(globalThis, 'fetch', async () => pages.shift());
  const list = () => post('deployments', { ...project, key: 'fixture' });
  assert.deepEqual((await (await list()).json()).models.map(item => item.title), ['a', 'b']);
  assert.match((await (await list()).json()).error, /pagination/);
  assert.match((await (await list()).json()).error, /Azure 403/);
});

function events(...values) {
  return values.map(value => `data: ${JSON.stringify(value)}\r\n\r\n`).join('');
}

test('selection edits stream only requested context and finish on response.completed', async t => {
  localSettings(t);
  const calls = [];
  const data = events(
    { type: 'response.output_text.delta', delta: 'An ' },
    { type: 'response.output_text.delta', delta: 'α term' },
    { type: 'response.completed', response: { status: 'completed', usage: { total_tokens: 30 } } }
  );
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push({ url, body: JSON.parse(options.body) });
    const bytes = new TextEncoder().encode(data);
    const stream = new ReadableStream({
      start(controller) {
        for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
        controller.close();
      }
    });
    return new Response(stream, { headers: { 'content-type': 'text/event-stream; charset=utf-8' } });
  });
  await post('save', { ...project, key: 'fixture' });
  const references = [{ label: 'definitions:1-3', text: '## A definition\n\nExample.' }];
  const input = { ...project, prompt: 'Clarify using @definitions:1-3.', context: 'A term', references, history: ['Earlier', 'Reply'] };
  assert.equal((await post('edit', { ...input, context: '' })).status, 400);
  assert.equal((await post('ask', { ...input, context: 'x'.repeat(300000) })).status, 400);
  const edit = await post('edit', input);
  const chunks = [];
  assert.deepEqual(await readAnswer(edit.body, text => chunks.push(text)), { text: 'An α term', tokens: 30 });
  assert.deepEqual(chunks, ['An ', 'α term']);
  const [{ url, body }] = calls;
  assert.equal(url, 'https://example.services.ai.azure.com/openai/v1/responses');
  assert.equal(body.store, false);
  assert.equal(body.stream, true);
  assert.equal('reasoning' in body, false);
  assert.equal(body.model, project.model);
  assert.equal(body.input.length, 1);
  assert.deepEqual(JSON.parse(body.input[0].content), { instruction: input.prompt, noteText: input.context, references });
  await post('ask', input);
  assert.deepEqual(calls[1].body.input.slice(0, 2), [{ role: 'user', content: 'Earlier' }, { role: 'assistant', content: 'Reply' }]);
});

test('reasoning options are independent, validated before billing and never retried automatically', async t => {
  localSettings(t);
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push(JSON.parse(options.body).reasoning);
    return new Response(null, { status: 400 });
  });
  await post('save', { ...project, key: 'fixture' });
  const input = { ...project, prompt: 'Improve this.', context: 'Draft', history: [] };
  assert.equal((await post('ask', { ...input, effort: 'unknown' })).status, 400);
  assert.equal((await post('ask', { ...input, summary: true })).status, 400);
  for (const options of [{ effort: 'low' }, { summary: 'auto' }, { effort: 'high', summary: 'detailed' }]) {
    const response = await post('edit', { ...input, ...options });
    assert.match((await response.json()).error, /reasoning/i);
  }
  assert.deepEqual(calls, [{ effort: 'low' }, { summary: 'auto' }, { effort: 'high', summary: 'detailed' }]);
});

test('public summary parts stream separately from answers, without repeated final text', async () => {
  const summary = [{ type: 'summary_text', text: 'Reviewing notation.' }, { type: 'summary_text', text: 'Checking units.' }];
  const output = [
    { type: 'reasoning', summary, content: [{ type: 'reasoning_text', text: 'Not a summary' }] },
    { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Edited text' }] }
  ];
  const done = { type: 'response.completed', response: { status: 'completed', output } };
  const frames = [
    { type: 'response.reasoning_text.delta', delta: 'Not a summary' },
    { type: 'response.reasoning_summary_text.delta', output_index: 0, summary_index: 0, delta: 'Reviewing' },
    { type: 'response.reasoning_summary_text.delta', output_index: 0, summary_index: 0, delta: ' notation.' },
    { type: 'response.reasoning_summary_text.done', output_index: 0, summary_index: 0, text: summary[0].text },
    { type: 'response.reasoning_summary_part.done', output_index: 0, summary_index: 1, part: summary[1] },
    { type: 'response.output_text.delta', delta: 'Edited text' },
    done
  ];
  const updates = [];
  const read = (...eventsToRead) => readAnswer(new Response(events(...eventsToRead)).body,
    text => updates.push(['answer', text]), text => updates.push(['summary', text]));
  const full = 'Reviewing notation.\n\nChecking units.';
  assert.equal((await read(...frames)).text, 'Edited text');
  assert.deepEqual(updates, [['summary', 'Reviewing'], ['summary', summary[0].text], ['summary', full], ['answer', 'Edited text']]);
  updates.length = 0;
  assert.equal((await read(done)).text, 'Edited text');
  assert.deepEqual(updates, [['summary', full], ['answer', 'Edited text']]);
  await assert.rejects(read({ ...done, response: { status: 'completed', output: [output[0]] } }), /empty answer/);
});

test('an incomplete, refused or failed stream never yields an applicable edit', async () => {
  const partial = events({ type: 'response.output_text.delta', delta: 'First part' });
  const read = ending => readAnswer(new Response(partial + ending).body, () => {});
  await assert.rejects(read(''), /before completion/);
  await assert.rejects(read('data: [DONE]\n\n'), /before completion/);
  await assert.rejects(read(events({ type: 'response.incomplete' })), /Incomplete/);
  await assert.rejects(read(events({ type: 'response.incomplete',
    response: { incomplete_details: { reason: 'max_output_tokens' } } })), /Lower the reasoning effort/);
  await assert.rejects(read(events({ type: 'response.refusal.delta' })), /declined/);
  await assert.rejects(read(events({ type: 'response.failed', response: { error: { message: 'Service busy' } } })), /Service busy/);
});

test('Azure completion-only text is recovered once, but an empty completion is not an edit', async () => {
  const output = [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Final' }] }];
  const done = { type: 'response.completed', response: { status: 'completed', output } };
  for (const frames of [[done], [{ type: 'response.output_text.delta', delta: 'Final' }, done],
    [{ type: 'response.output_text.done', text: 'Final' }, { ...done, response: { status: 'completed' } }]]) {
    const chunks = [];
    const reply = await readAnswer(new Response(events(...frames)).body, part => chunks.push(part));
    assert.equal(reply.text, 'Final');
    assert.deepEqual(chunks, ['Final']);
  }
  const empty = { type: 'response.completed', response: { status: 'completed', output: [], usage: { total_tokens: 209 } } };
  await assert.rejects(readAnswer(new Response(events(empty)).body, assert.fail), /empty answer.*209 tokens/);
});

test('selection labels use inclusive source lines, even with a backwards drag ending on a new line', () => {
  const path = 'notes/2026-12-16-gradient-descent.mdx';
  const state = EditorState.create({ doc: 'one\ntwo\nthree', selection: { anchor: 8, head: 0 } });
  assert.equal(selectionContext(state, path).label, 'gradient-descent:1-2');
  const single = state.update({ selection: { anchor: 4, head: 6 } }).state;
  assert.equal(selectionContext(single, path).label, 'gradient-descent:2');
  assert.equal(selectionContext(state.update({ selection: { anchor: 2 } }).state, path), undefined);
});

test('inline mentions stay distinct from email, longer slugs and line ranges when editing the prompt', () => {
  const prompt = 'Use @math, @math-notes, @math:2-5 and @math. Not me@math.';
  assert.deepEqual(mentionRanges(prompt, 'math'), [{ from: 4, to: 9 }, { from: 38, to: 43 }]);
  assert.deepEqual(mentionRanges(prompt, 'math:2'), []);
  assert.deepEqual(mentionRanges(prompt, 'math:2-5'), [{ from: 24, to: 33 }]);
  const sentence = 'Follow @math:2-5 and keep going';
  assert.equal(mentionAt(sentence, sentence.length, ['math:2-5']), undefined);
  assert.equal(mentionAt(`${sentence} @other`, sentence.length + 7, ['math:2-5']).query, 'other');
});

test('@ context uses the live section including its children and lists other notes without opening them', async () => {
  const value = 'Explain @new ideas here';
  assert.deepEqual(mentionAt(value, 18), { from: 8, to: 18, query: 'new ideas' });
  assert.equal(mentionAt('a@b.org', 7), undefined);
  const state = EditorState.create({ doc: 'intro\n## One\nunsaved\n### Child\nbody\n\n## Two\nend' });
  const sibling = { path: 'other/file.md', handle: { getFile: async () => new File(['Local\r\ntext'], 'file.md') } };
  const workspace = { notes: [{ path: 'draft.mdx', read: assert.fail }, sibling] };
  const headings = [{ line: 2, depth: 2 }, { line: 4, depth: 3 }, { line: 7, depth: 2 }];
  const current = { editor: { state }, workspace, headings, file: { path: 'draft.mdx', directory: workspace } };
  assert.deepEqual(contextChoices(current).filter(opt => opt.entry).map(opt => opt.entry), [sibling]);
  const ref = sectionContext(current, 0);
  assert.equal(ref.label, 'draft:2-5');
  assert.equal(ref.text, '## One\nunsaved\n### Child\nbody');
  assert.equal(sectionContext(current, 2).text, '## Two\nend');
  assert.equal((await readNote(sibling)).saved, 'Local\ntext');
});
