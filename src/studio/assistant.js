import { isolateHistory } from '@codemirror/commands';
import { diffWordsWithSpace } from 'diff';
import { mathOptions } from '../lib/math.mjs';
import { choiceList, combobox } from './links.js';
import { readNote } from './files.js';
import { contextChoices, mentionAt, mentionRanges, sectionContext, selectionContext } from './assistant-context.js';
import { readAnswer, requestAssistant } from './assistant-client.js';

const $ = id => document.getElementById(id);
const panel = $('assistant');
const modes = $('ai-mode').querySelectorAll('button');
const attachments = $('ai-attachments');
const prompt = $('ai-prompt');
const effort = $('ai-effort');
const summaryMode = $('ai-summary');
const messages = $('ai-messages');
const thread = $('ai-thread');

function report(element, text, error = false) {
  element.textContent = text;
  element.toggleAttribute('data-error', error);
}

function setupConnection(changed) {
  const dialog = $('ai-dialog');
  const controls = dialog.querySelector('fieldset');
  const resource = $('ai-resource');
  const project = $('ai-project');
  const key = $('ai-key');
  const model = $('ai-model');
  const status = $('ai-settings-status');
  let models = [];
  let pending;
  const close = combobox(model, () => models, item => { model.value = item.title; });
  const fields = () => ({
    resource: resource.value.trim(), project: project.value.trim(), key: key.value.trim(), model: model.value.trim()
  });
  function resetModels() {
    models = [];
    close();
    report(status, '');
  }
  resource.oninput = () => {
    const match = resource.value.trim().match(/^https:\/\/([a-z0-9-]+)\.services\.ai\.azure\.com(?:\/api\/projects\/([\w.-]+))?(?:\/openai\/v1(?:\/responses)?)?\/?$/i);
    if (match) {
      resource.value = match[1];
      if (match[2]) project.value = match[2];
    }
    resetModels();
  };
  key.oninput = project.oninput = resetModels;

  async function run(action) {
    const controller = new AbortController();
    pending = controller;
    const discovering = action === 'deployments';
    controls.disabled = true;
    report(status, discovering ? 'Fetching deployments…' : '');
    try {
      const data = action === 'save' || discovering ? fields() : {};
      const result = await requestAssistant({ action, ...data }, controller.signal);
      if (controller.signal.aborted) return;
      if (discovering) {
        models = result.models;
        report(status, models.length ? 'Select a deployment that supports Responses.' : 'No deployments returned. Enter a name manually.');
        controls.disabled = false;
        model.focus();
        if (models.length) model.click();
      } else if (action === 'settings') {
        resource.value = result.resource || '';
        project.value = result.project || '';
        model.value = result.model || '';
        key.placeholder = result.hasKey ? 'Saved · leave blank to keep or enter a new key' : 'Enter resource key';
        $('ai-forget').hidden = !result.hasKey;
        controls.disabled = false;
        resource.focus();
      } else {
        changed(result);
        if ($('settings-dialog').open) {
          report($('settings-status'), result.hasKey ? 'Azure connection saved locally.' : 'Azure connection removed.');
        }
        dialog.close();
      }
    } catch (error) {
      if (!controller.signal.aborted) report(status, error.message + (discovering ? ' Enter the deployment name manually if listing is restricted.' : ''), true);
    } finally {
      if (controller === pending) {
        controls.disabled = false;
        pending = undefined;
      }
    }
  }
  for (const button of document.querySelectorAll('[data-ai-settings]')) {
    button.onclick = () => {
      dialog.querySelector('form').reset();
      resetModels();
      dialog.showModal();
      run('settings');
    };
  }
  dialog.onclose = () => {
    key.value = '';
    pending?.abort();
    close();
  };
  dialog.querySelector('form').onsubmit = event => {
    event.preventDefault();
    run('save');
  };
  $('ai-refresh').onclick = () => run('deployments');
  $('ai-forget').onclick = () => {
    if (confirm('Remove the saved Azure connection and API key from this computer?')) run('forget');
  };
}

function chip(item, remove) {
  const node = document.createElement(remove ? 'button' : 'span');
  node.className = 'ai-chip';
  node.title = item.title || item.label;
  const name = document.createElement('span');
  const [slug, lines] = item.label.split(':');
  name.textContent = slug;
  node.append(name);
  if (lines) node.append(`:${lines}`);
  if (remove) {
    node.type = 'button';
    node.setAttribute('aria-label', `Remove ${item.label}`);
    node.onclick = remove;
  }
  return node;
}

function message(label, text, sources) {
  $('ai-start').hidden = true;
  const row = document.createElement('section');
  const heading = document.createElement('h3');
  heading.textContent = label;
  const body = document.createElement('div');
  body.textContent = text;
  row.append(heading);
  if (sources) {
    row.className = 'ai-question';
    for (const source of sources) row.append(chip(source));
  }
  row.append(body);
  messages.append(row);
  thread.scrollTop = thread.scrollHeight;
  return body;
}

function startTyping(output) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const visible = document.createTextNode('');
  output.append(visible);
  output.className = 'ai-waiting';
  let buffer = '';
  let frame;
  function type() {
    const follow = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60;
    const count = reduced.matches ? buffer.length : Math.max(2, Math.ceil(buffer.length / 5));
    visible.appendData(buffer.slice(0, count));
    buffer = buffer.slice(count);
    if (follow) thread.scrollTop = thread.scrollHeight;
    frame = buffer ? requestAnimationFrame(type) : undefined;
  }
  return {
    write(delta) {
      output.className = 'ai-typing';
      buffer += delta;
      if (!frame) frame = requestAnimationFrame(type);
    },
    finish(answer) {
      cancelAnimationFrame(frame);
      output.className = '';
      if (answer !== undefined) {
        const follow = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60;
        visible.data = answer;
        if (follow) thread.scrollTop = thread.scrollHeight;
      }
    }
  };
}

function summaryPanel(output) {
  const details = document.createElement('details');
  const heading = document.createElement('summary');
  const body = document.createElement('div');
  heading.textContent = 'Reasoning summary';
  details.hidden = details.open = true;
  details.append(heading, body);
  output.before(details);
  return {
    write(text) {
      const follow = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60;
      body.textContent = text;
      details.hidden = false;
      if (follow) thread.scrollTop = thread.scrollHeight;
    },
    finish() {
      details.open = false;
      if (details.hidden) {
        const hint = document.createElement('small');
        hint.textContent = 'Azure returned no reasoning summary.';
        details.replaceWith(hint);
      }
    }
  };
}

function showDiff(body, before, after) {
  const changes = diffWordsWithSpace(before, after, { timeout: 100, maxEditLength: 1000 });
  const original = document.createElement('pre');
  const proposed = document.createElement('pre');
  original.setAttribute('aria-label', 'Original');
  proposed.setAttribute('aria-label', 'Proposed');
  for (const part of changes || [{ removed: true, value: before }, { added: true, value: after }]) {
    if (part.added || part.removed) {
      const mark = document.createElement(part.added ? 'ins' : 'del');
      mark.textContent = part.value;
      (part.added ? proposed : original).append(mark);
    } else {
      original.append(part.value);
      proposed.append(part.value);
    }
  }
  body.replaceChildren(original, proposed);
  body.parentElement.scrollIntoView({ block: 'start' });
}

export function setupAssistant(session, focusSource) {
  const status = $('ai-status');
  let settings, pending, proposal, dismissed, loading, mention, selectionMention;
  let mode = 'ask';
  let references = [];
  let history = [];

  function selection() {
    const { editor, file } = session();
    if (editor && dismissed !== editor.state.selection.main) return selectionContext(editor.state, file.path);
  }

  function removeMentions(label) {
    for (const { from, to } of mentionRanges(prompt.value, label).reverse()) {
      prompt.setRangeText('', from, prompt.value[to] === ' ' ? to + 1 : to, 'preserve');
    }
  }

  function dismissSelection() {
    dismissed = session().editor.state.selection.main;
    mode = 'ask';
  }

  function sync() {
    const state = session().editor?.state;
    const selected = selection();
    const editing = mode === 'edit';
    const busy = !!pending || !!proposal;
    for (const button of modes) {
      button.disabled = busy;
      button.setAttribute('aria-pressed', String(button.value === mode));
    }
    prompt.disabled = $('ai-mention').disabled = effort.disabled = summaryMode.disabled = busy;
    prompt.placeholder = editing ? 'Describe the change…' : 'Ask a question or type @ to attach…';
    const stale = references.some(item => item.doc && item.doc !== state.doc);
    const length = references.reduce((n, ref) => n + ref.text.length, selected ? selected.to - selected.from : 0);
    const issue = stale ? 'Source changed. Remove and reattach the outdated reference.' :
      length > 300000 ? 'Attached text exceeds 300,000 characters.' :
      editing && !selected ? 'Select one passage in the editor to edit.' : '';
    if (!pending) {
      if (selectionMention && selectionMention !== selected?.label) {
        removeMentions(selectionMention);
        selectionMention = undefined;
      }
      attachments.replaceChildren();
      if (selected) attachments.append(chip(selected, () => {
        dismissSelection();
        sync();
        prompt.focus();
      }));
      for (const item of references) {
        const node = chip(item, () => {
          removeMentions(item.label);
          references = references.filter(ref => ref !== item);
          sync();
          prompt.focus();
        });
        node.classList.toggle('stale', !!item.doc && item.doc !== state.doc);
        attachments.append(node);
      }
      const summary = ['Prompt'];
      if (length) summary.push(`${length.toLocaleString()} ${length === 1 ? 'character' : 'characters'}`);
      if (!editing && history.length) summary.push(`${history.length / 2} prior ${history.length === 2 ? 'turn' : 'turns'}`);
      report($('ai-disclosure'), loading ? 'Reading local note…' : issue || `${summary.join(' + ')} to Azure`, !!issue);
    }
    for (const button of attachments.children) button.disabled = busy;
    $('ai-send').disabled = busy || !!issue || !!loading || !settings?.hasKey || !prompt.value.trim();
    $('ai-send').hidden = !!pending;
    $('ai-stop').hidden = !pending;
    $('ai-review').hidden = !proposal;
    $('ai-composer').hidden = !!proposal;
    $('clear-chat').disabled = busy || !messages.childElementCount;
    if (proposal && proposal.doc !== state.doc) {
      $('apply-edit').disabled = true;
      report(status, 'Source changed. Discard this suggestion and request a new edit.', true);
    }
  }

  const menu = choiceList(prompt, async item => {
    const { from, to } = mention;
    const before = prompt.value;
    const request = {};
    loading = request;
    let inserted;
    try {
      const current = session();
      const section = item.index !== undefined ? sectionContext(current, item.index) : undefined;
      const label = section?.label ?? item.label ?? item.title;
      const space = !before[to] || /[\w@ -]/.test(before[to]) || /^:\d/.test(before.slice(to));
      const token = `@${label}${space ? ' ' : ''}`;
      const end = before[to] === ' ' ? to + 1 : to;
      if (before.length - (end - from) + token.length > prompt.maxLength) {
        throw new Error('Shorten the prompt before adding this mention.');
      }
      prompt.setRangeText(token, from, end, 'end');
      prompt.focus();
      inserted = prompt.value;
      if (item.selection) {
        dismissed = undefined;
        selectionMention = label;
        report(status, '');
        return;
      }
      let ref = section;
      if (item.entry) {
        sync();
        const { saved } = await readNote(item.entry);
        ref = { label, title: item.entry.path, text: saved };
      } else if (!section) {
        const { doc } = current.editor.state;
        ref = { label, text: doc.toString(), doc };
      }
      if (loading !== request || !mentionRanges(prompt.value, label).length) return;
      if (!ref.text.trim()) throw new Error('That note is empty.');
      references = references.filter(other => other.label !== ref.label);
      references.push(ref);
      report(status, '');
    } catch (error) {
      if (loading !== request) return;
      if (prompt.value === inserted) {
        prompt.value = before;
        prompt.setSelectionRange(to, to);
      }
      report(status, `Could not attach ${item.title}: ${error.message}`, true);
    } finally {
      if (loading === request) {
        loading = undefined;
        sync();
      }
    }
  });
  function suggest() {
    const labels = references.map(ref => ref.label);
    if (selectionMention) labels.push(selectionMention);
    mention = mentionAt(prompt.value, prompt.selectionStart, labels);
    if (!mention || loading || prompt.selectionStart !== prompt.selectionEnd) return menu.close();
    const matches = contextChoices(session()).filter(item => `${item.title} ${item.id}`.toLowerCase().includes(mention.query));
    menu.show(matches, true, 'No matching notes or headings');
  }
  prompt.oninput = () => {
    references = references.filter(ref => mentionRanges(prompt.value, ref.label).length);
    if (selectionMention && !mentionRanges(prompt.value, selectionMention).length) dismissSelection();
    sync();
    suggest();
  };
  prompt.onclick = suggest;
  $('ai-mention').onclick = () => {
    prompt.focus();
    const space = /\S$/.test(prompt.value.slice(0, prompt.selectionStart));
    prompt.setRangeText(space ? ' @' : '@', prompt.selectionStart, prompt.selectionEnd, 'end');
    prompt.oninput();
  };

  function reset() {
    pending?.abort();
    pending = proposal = dismissed = loading = selectionMention = undefined;
    menu.close();
    history = [];
    references = [];
    messages.replaceChildren();
    $('ai-start').hidden = false;
    mode = 'ask';
    prompt.value = '';
    report(status, '');
    sync();
  }
  function configure(result) {
    if (settings?.hasKey && ['resource', 'project', 'model'].some(field => settings[field] !== result[field])) reset();
    settings = result;
    $('ai-connection').textContent = result.hasKey ? `${result.project} · ${result.model}` : 'Configure Azure Foundry';
    sync();
  }
  setupConnection(configure);

  async function open(edit) {
    if (!pending && !proposal) {
      if (edit) dismissed = undefined;
      mode = edit && selection() ? 'edit' : 'ask';
      prompt.focus();
    }
    sync();
    if (!settings) {
      try { configure(await requestAssistant({ action: 'settings' })); }
      catch (error) { report(status, error.message, true); }
    }
  }

  async function send() {
    const instruction = prompt.value.trim();
    if (!instruction) return report(status, 'Enter a question or editing instruction.', true);
    const state = session().editor.state;
    const selected = selection();
    const editing = mode === 'edit';
    const source = selected ? state.sliceDoc(selected.from, selected.to) : '';
    const controller = new AbortController();
    pending = controller;
    sync();
    report(status, '');
    const question = message('You', instruction, selected ? [selected, ...references] : references);
    const output = message(editing ? 'Suggested edit' : 'Assistant', '');
    const reasoning = summaryMode.value ? summaryPanel(output) : undefined;
    const typing = startTyping(output);
    try {
      const stream = await requestAssistant({
        action: mode, ...settings, prompt: instruction, context: source, history: editing ? [] : history,
        effort: effort.value || undefined, summary: summaryMode.value || undefined,
        references: references.map(({ label, text }) => ({ label, text }))
      }, controller.signal);
      const answer = await readAnswer(stream, typing.write, reasoning?.write);
      reasoning?.finish();
      typing.finish(answer.text);
      if (controller.signal.aborted) return;
      report(status, answer.tokens ? `${answer.tokens.toLocaleString()} tokens used` : '');
      prompt.value = '';
      references = [];
      selectionMention = undefined;
      if (editing) {
        if (answer.text === source) return report(status, 'No changes suggested.');
        showDiff(output, source, answer.text);
        $('apply-edit').disabled = false;
        proposal = { doc: state.doc, from: selected.from, to: selected.to, insert: answer.text };
      } else {
        history = [...history, instruction, answer.text].slice(-8);
        if (answer.text.includes('$')) {
          try {
            const { default: renderMath } = await import('katex/contrib/auto-render');
            renderMath(output, { ...mathOptions, macros: { ...mathOptions.macros }, throwOnError: false,
              delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }] });
          } catch (error) {
            if (pending === controller) report(status, `Could not typeset the answer: ${error.message}`, true);
          }
        }
      }
    } catch (error) {
      typing.finish();
      if (pending !== controller) return;
      question.parentElement.remove();
      output.parentElement.remove();
      $('ai-start').hidden = !!messages.childElementCount;
      report(status, controller.signal.aborted ? 'Stopped. No changes made.' : error.message, true);
    } finally {
      if (pending === controller) {
        pending = undefined;
        sync();
        if (!panel.hidden && document.activeElement === document.body) {
          (proposal ? $('reject-edit') : prompt).focus();
        }
      }
    }
  }

  $('ai-composer').onsubmit = event => {
    event.preventDefault();
    if (!$('ai-send').disabled) send();
  };
  prompt.onkeydown = event => {
    if (event.shiftKey && event.key === 'Enter') return;
    menu.keydown(event);
    if (event.defaultPrevented) return;
    if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) menu.close();
    if (event.key !== 'Enter' || event.isComposing) return;
    event.preventDefault();
    if (!$('ai-choices-context').hidden) return;
    $('ai-composer').requestSubmit();
  };
  for (const button of modes) button.onclick = () => {
    mode = button.value;
    if (mode === 'edit') dismissed = undefined;
    sync();
    prompt.focus();
  };
  $('ai-stop').onclick = () => pending?.abort();
  $('clear-chat').onclick = reset;
  $('reject-edit').onclick = () => {
    proposal = undefined;
    report(status, 'Edit discarded.');
    sync();
    prompt.focus();
  };
  $('apply-edit').onclick = () => {
    const { editor } = session();
    if (editor.state.doc !== proposal.doc) return sync();
    const { from, to, insert } = proposal;
    proposal = undefined;
    editor.dispatch({
      changes: { from, to, insert }, selection: { anchor: from, head: from + insert.length },
      annotations: isolateHistory.of('full'), scrollIntoView: true
    });
    report(status, 'Applied to source. Undo to revert.');
    sync();
    focusSource();
  };
  return { open, reset, sync, stop: () => pending?.abort() };
}
