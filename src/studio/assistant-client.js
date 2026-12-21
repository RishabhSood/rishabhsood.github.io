import { EventSourceParserStream } from 'eventsource-parser/stream';

export async function requestAssistant(data, signal) {
  const response = await fetch('/studio/assistant/', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data), signal
  });
  const type = response.headers.get('content-type') || '';
  if (type.startsWith('application/json')) {
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `Assistant request failed (${response.status}).`);
    return result;
  }
  if (!response.ok || !type.startsWith('text/event-stream')) {
    throw new Error(`Assistant unavailable (${response.status}). Restart the local development server.`);
  }
  return response.body;
}

// Azure can repeat a summary part as deltas, completed text and a final output item.
function summaryStream(show) {
  const parts = new Map();
  let previous = '';
  function readItem(item, index) {
    if (item.type !== 'reasoning') return;
    item.summary?.forEach((part, i) => {
      if (part.type === 'summary_text') parts.set(`${index}:${i}`, part.text);
    });
  }
  return event => {
    const { type, output_index = 0, summary_index = 0 } = event;
    const key = `${output_index}:${summary_index}`;
    if (type === 'response.reasoning_summary_text.delta') parts.set(key, (parts.get(key) || '') + event.delta);
    else if (type === 'response.reasoning_summary_text.done') parts.set(key, event.text);
    else if (type === 'response.reasoning_summary_part.done' && event.part.type === 'summary_text') parts.set(key, event.part.text);
    else if (type === 'response.output_item.done') readItem(event.item, output_index);
    else if (type === 'response.completed') event.response.output?.forEach(readItem);
    else return;
    const text = [...parts.values()].filter(Boolean).join('\n\n');
    if (text !== previous) show(text);
    previous = text;
  };
}

// A dropped stream can contain perfectly plausible, but incomplete, replacement text.
export async function readAnswer(body, append, showSummary) {
  const events = body.pipeThrough(new TextDecoderStream()).pipeThrough(new EventSourceParserStream());
  const updateSummary = showSummary && summaryStream(showSummary);
  let text = '';
  let result;
  const parts = [];
  for await (const { data } of events) {
    if (result || data === '[DONE]') continue;
    const event = JSON.parse(data);
    updateSummary?.(event);
    switch (event.type) {
      case 'response.output_text.delta':
        if (typeof event.delta !== 'string') throw new Error('Invalid text from Azure.');
        text += event.delta;
        append(event.delta);
        break;
      case 'response.output_text.done':
        if (typeof event.text === 'string') parts.push(event.text);
        break;
      case 'response.refusal.delta':
      case 'response.refusal.done':
        throw new Error('The model declined this request. Try a different instruction.');
      case 'response.incomplete':
        if (event.response?.incomplete_details?.reason === 'max_output_tokens') {
          throw new Error('Incomplete response: output token limit reached. Lower the reasoning effort or request a shorter answer.');
        }
        throw new Error('Incomplete response. Try a shorter selection or request.');
      case 'response.failed':
      case 'error':
        throw new Error(event.response?.error?.message || event.message || 'Azure could not finish the response.');
      case 'response.completed': {
        const { status, output = [], usage, error } = event.response;
        if (error || status !== 'completed') throw new Error(error?.message || 'Azure did not finish the response.');
        const messages = output.filter(item => item.type === 'message' && item.role === 'assistant');
        if (messages.some(item => item.status && item.status !== 'completed')) throw new Error('Incomplete assistant message.');
        const content = messages.flatMap(item => item.content);
        if (content.some(part => part.type === 'refusal')) throw new Error('The model declined this request.');
        // Some deployments send the text only in the completed message, not as deltas.
        const final = content.filter(part => part.type === 'output_text').map(part => part.text).join('');
        const answer = final || parts.join('') || text;
        if (!answer.trim()) {
          const cost = usage?.total_tokens ? ` (${usage.total_tokens} tokens used)` : '';
          throw new Error(`Azure returned an empty answer${cost}. Check the model deployment or try a shorter request.`);
        }
        if (!text) append(answer);
        result = { text: answer.replaceAll('\r\n', '\n'), tokens: usage?.total_tokens };
      }
    }
  }
  if (!result) throw new Error('The response stopped before completion. Retry the request.');
  return result;
}
