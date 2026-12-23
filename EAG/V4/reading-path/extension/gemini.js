// Minimal Gemini REST client, plus schema-checked JSON for either provider.
import { request, readEvents } from './http.js';
import { streamChat, isOpenRouter } from './openrouter.js';
const BASE = 'https://generativelanguage.googleapis.com/v1beta';
export const DEFAULT_MODELS = ['gemini-3.8-flash', 'gemini-3.5-flash-lite'];
export const HAIKU = 'anthropic/claude-haiku-5.5';
export const keyFor = (model, settings) => isOpenRouter(model) ? settings.openrouterKey : settings.geminiKey;

function call(path, { key, body, signal, fetchFn, onRetry }) {
  if (!key) throw new Error('No Gemini API key. Add it on the options page.');
  return request(`${BASE}/${path}`, { name: 'Gemini', headers: { 'x-goog-api-key': key }, body, signal, fetchFn, onRetry });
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
  let text = '', usage = {};
  await readEvents(res, chunk => {
    for (const part of chunk.candidates?.[0]?.content?.parts || []) if (part.text && !part.thought) text += part.text;
    usage = chunk.usageMetadata || usage;
    onText?.(text);
  });
  return { text, usage: { input: usage.promptTokenCount || 0, output: (usage.candidatesTokenCount || 0) + (usage.thoughtsTokenCount || 0) } };
}

// OpenRouter's strict mode wants every object closed.
export const closed = schema => schema.type === 'object'
  ? { ...schema, additionalProperties: false, properties: Object.fromEntries(Object.entries(schema.properties).map(([k, s]) => [k, closed(s)])) }
  : schema.type === 'array' ? { ...schema, items: closed(schema.items) } : schema;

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

export function addUsage(total, usage) {
  total.input += usage.input;
  total.output += usage.output;
  return total;
}

// Streams a JSON reply, validates it, and retries once with the error message.
export async function structured({ model, key, prompt, schema, signal, fetchFn, onText, onRetry }) {
  const usage = { input: 0, output: 0 };
  let problem = '';
  for (let attempt = 1; attempt <= 2; attempt++) {
    const retry = problem ? `\n\nYour previous reply was rejected: ${problem}. Return JSON that follows the schema.` : '';
    const text_ = prompt + retry;
    const common = { key, signal, fetchFn, onText, onRetry };
    const reply = isOpenRouter(model)
      ? await streamChat({
        ...common,
        body: { model, messages: [{ role: 'user', content: text_ }], response_format: { type: 'json_schema', json_schema: { name: 'summary', strict: true, schema: closed(schema) } } }
      })
      : await stream({
        ...common, model,
        body: { contents: [{ role: 'user', parts: [{ text: text_ }] }], generationConfig: { responseFormat: { text: { mimeType: 'APPLICATION_JSON', schema } } } }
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
