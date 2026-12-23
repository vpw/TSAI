// OpenRouter (OpenAI-style chat completions). Model ids with a "/" go here.
import { request, readEvents } from './http.js';

const URL_ = 'https://openrouter.ai/api/v1/chat/completions';
export const isOpenRouter = model => model.includes('/');

const post = ({ key, body, signal, fetchFn, onRetry }) => {
  if (!key) throw new Error('No OpenRouter API key. Add it on the options page.');
  return request(URL_, { name: 'OpenRouter', headers: { Authorization: `Bearer ${key}` }, body, signal, fetchFn, onRetry });
};

export const toUsage = (u = {}) => ({ input: u.prompt_tokens || 0, output: u.completion_tokens || 0 });

export async function chat(options) {
  const data = await (await post(options)).json();
  if (data.error) throw new Error(`OpenRouter: ${data.error.message}`);
  return data;
}

export async function streamChat({ onText, ...options }) {
  const res = await post({ ...options, body: { ...options.body, stream: true, usage: { include: true } } });
  let text = '', usage;
  await readEvents(res, chunk => {
    if (chunk.error) throw new Error(`OpenRouter: ${chunk.error.message}`);
    text += chunk.choices?.[0]?.delta?.content || '';
    usage = chunk.usage || usage;
    onText?.(text);
  });
  return { text, usage: toUsage(usage) };
}
