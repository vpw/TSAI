// One conversation with tools, for either provider. The whole history is sent on every turn.
import { generate } from './gemini.js';
import { chat, toUsage, isOpenRouter } from './openrouter.js';

export function createSession({ model, key, system, declarations, question, signal, fetchFn }) {
  if (isOpenRouter(model)) {
    const messages = [{ role: 'system', content: system }, { role: 'user', content: question }];
    const tools = declarations.map(d => ({ type: 'function', function: d }));
    return {
      async next(onRetry) {
        const data = await chat({ key, signal, fetchFn, onRetry, body: { model, messages, tools } });
        const message = data.choices?.[0]?.message;
        if (!message) throw new Error('OpenRouter returned no message.');
        messages.push(message); // unchanged, including any reasoning details
        const calls = (message.tool_calls || []).map(c => {
          let args = {};
          try { args = JSON.parse(c.function.arguments || '{}'); } catch { /* reported as a missing argument */ }
          return { id: c.id, name: c.function.name, args };
        });
        return { text: (message.content || '').trim(), calls, usage: toUsage(data.usage) };
      },
      respond(results) {
        for (const r of results) messages.push({ role: 'tool', tool_call_id: r.id, content: JSON.stringify(r.response) });
      },
      say: text => messages.push({ role: 'user', content: text })
    };
  }
  const contents = [{ role: 'user', parts: [{ text: question }] }];
  return {
    async next(onRetry) {
      const reply = await generate({
        model, key, signal, fetchFn, onRetry,
        body: { systemInstruction: { parts: [{ text: system }] }, contents, tools: [{ functionDeclarations: declarations }] }
      });
      const content = reply.candidates?.[0]?.content;
      if (!content?.parts) throw new Error(`Gemini returned no content (${reply.candidates?.[0]?.finishReason || reply.promptFeedback?.blockReason || 'unknown'}).`);
      contents.push(content); // unchanged: thought signatures must go back with their parts
      const u = reply.usageMetadata || {};
      return {
        text: content.parts.filter(p => p.text && !p.thought).map(p => p.text).join('').trim(),
        calls: content.parts.filter(p => p.functionCall).map(p => ({ args: {}, ...p.functionCall })),
        usage: { input: u.promptTokenCount || 0, output: (u.candidatesTokenCount || 0) + (u.thoughtsTokenCount || 0) }
      };
    },
    respond(results) {
      contents.push({ role: 'user', parts: results.map(({ name, id, response }) => ({ functionResponse: { name, ...(id && { id }), response } })) });
    },
    say: text => contents.push({ role: 'user', parts: [{ text }] })
  };
}
