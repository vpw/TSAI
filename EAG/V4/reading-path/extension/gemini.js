// Minimal Gemini REST client: model list, one turn, streamed turn, schema-checked JSON.
const BASE = 'https://generativelanguage.googleapis.com/v1beta';
export const DEFAULT_MODELS = ['gemini-3.8-flash', 'gemini-3.5-flash-lite'];

async function call(path, { key, body, signal, fetchFn = fetch, onRetry, timeoutMs = 120000 }) {
  if (!key) throw new Error('No Gemini API key. Add it on the options page.');
  for (let attempt = 0; ; attempt++) {
    const limit = AbortSignal.timeout(timeoutMs);
    const res = await fetchFn(`${BASE}/${path}`, {
      method: body ? 'POST' : 'GET', signal: signal ? AbortSignal.any([signal, limit]) : limit,
      headers: { 'x-goog-api-key': key, ...(body && { 'Content-Type': 'application/json' }) },
      ...(body && { body: JSON.stringify(body) })
    }).catch(err => {
      if (err.name === 'TimeoutError') throw new Error(`Gemini did not answer within ${timeoutMs / 1000} s. Try again, or pick the other model.`);
      throw err;
    });
    if (res.ok) return res;
    const detail = await res.json().then(j => j.error?.message).catch(() => '');
    if ((res.status === 429 || res.status >= 500) && attempt < 3) {
      const seconds = 5 * 2 ** attempt;
      onRetry?.(`Gemini ${res.status} (${detail || res.statusText}). Retrying in ${seconds} s.`);
      await new Promise(r => setTimeout(r, seconds * 1000));
      signal?.throwIfAborted();
      continue;
    }
    throw new Error(`Gemini ${res.status}: ${detail || res.statusText}`);
  }
}

export async function listModels(key, fetchFn) {
  const data = await (await call('models?pageSize=200', { key, fetchFn })).json();
  return data.models.filter(m => m.supportedGenerationMethods?.includes('generateContent'))
    .map(m => m.name.replace('models/', ''));
}

export async function generate({ model, key, body, signal, fetchFn, onRetry }) {
  return (await call(`models/${model}:generateContent`, { key, body, signal, fetchFn, onRetry })).json();
}

// Server-sent events: calls onText with the text so far; returns the full text and token usage.
export async function stream({ model, key, body, signal, fetchFn, onText, onRetry }) {
  const res = await call(`models/${model}:streamGenerateContent?alt=sse`, { key, body, signal, fetchFn, onRetry });
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '', text = '', usage = {};
  const take = line => {
    if (!line.startsWith('data:')) return;
    const chunk = JSON.parse(line.slice(5));
    for (const part of chunk.candidates?.[0]?.content?.parts || []) if (part.text && !part.thought) text += part.text;
    usage = chunk.usageMetadata || usage;
    onText?.(text);
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (buffer + value).split('\n');
    buffer = lines.pop();
    lines.forEach(l => take(l.trim()));
  }
  take(buffer.trim());
  return { text, usage };
}

// Enough of JSON Schema for our replies: object, array, string.
export function validate(value, schema, path = 'reply') {
  if (schema.type === 'object') {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return [`${path} must be an object`];
    return [
      ...(schema.required || []).filter(k => !(k in value)).map(k => `${path}.${k} is missing`),
      ...Object.entries(schema.properties).filter(([k]) => k in value).flatMap(([k, s]) => validate(value[k], s, `${path}.${k}`))
    ];
  }
  if (schema.type === 'array') {
    if (!Array.isArray(value)) return [`${path} must be an array`];
    return value.flatMap((v, i) => validate(v, schema.items, `${path}[${i}]`));
  }
  if (typeof value !== schema.type) return [`${path} must be a ${schema.type}`];
  return value.trim?.() === '' ? [`${path} is empty`] : [];
}

export function addUsage(total, usage = {}) {
  total.input += usage.promptTokenCount || 0;
  total.output += (usage.candidatesTokenCount || 0) + (usage.thoughtsTokenCount || 0);
  return total;
}

// Streams a JSON reply, validates it, and retries once with the error message.
export async function structured({ model, key, prompt, schema, signal, fetchFn, onText, onRetry }) {
  const usage = { input: 0, output: 0 };
  let problem = '';
  for (let attempt = 1; attempt <= 2; attempt++) {
    const retry = problem ? `\n\nYour previous reply was rejected: ${problem}. Return JSON that follows the schema.` : '';
    const reply = await stream({
      model, key, signal, fetchFn, onText, onRetry,
      body: {
        contents: [{ role: 'user', parts: [{ text: prompt + retry }] }],
        generationConfig: { responseFormat: { text: { mimeType: 'APPLICATION_JSON', schema } } }
      }
    });
    addUsage(usage, reply.usage);
    try {
      const value = JSON.parse(reply.text);
      const errors = validate(value, schema);
      if (!errors.length) return { value, attempts: attempt, usage };
      problem = errors.join('; ');
    } catch (err) {
      problem = `invalid JSON (${err.message})`;
    }
  }
  throw Object.assign(new Error(`The reply failed validation twice: ${problem}`), { usage, attempts: 2 });
}
