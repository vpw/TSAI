import test from 'node:test';
import assert from 'node:assert/strict';
import { structured, validate } from '../extension/gemini.js';
import { candidates, fetchReferences } from '../extension/sources.js';
import { runAgent, createTools } from '../extension/agent.js';

const schema = { type: 'object', properties: { a: { type: 'string' } }, required: ['a'] };
const sse = text => new Response(`data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text }] } }], usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 } })}\n\n`);

test('validate names the missing or wrong field', () => {
  assert.deepEqual(validate({}, schema), ['reply.a is missing']);
  assert.deepEqual(validate({ a: 1 }, schema), ['reply.a must be a string']);
});

test('structured retries once with the error message', async () => {
  const bodies = [];
  const replies = [sse('{}'), sse('{"a":"ok"}')];
  const result = await structured({ model: 'm', key: 'k', prompt: 'p', schema, fetchFn: async (_, o) => { bodies.push(o.body); return replies.shift(); } });
  assert.equal(result.attempts, 2);
  assert.deepEqual(result.usage, { input: 20, output: 10 });
  assert.match(bodies[1], /reply\.a is missing/);
});

test('structured gives up after the retry', async () => {
  await assert.rejects(structured({ model: 'm', key: 'k', prompt: 'p', schema, fetchFn: async () => sse('nope') }), /failed validation twice/);
});

const ref = (title, extra = {}, cites = 10) => ({ citedPaper: { title, citationCount: cites, externalIds: {} }, isInfluential: false, intents: [], contexts: ['one'], ...extra });

test('candidates keeps a famous but not influential reference and drops a passing mention', () => {
  const list = candidates([ref('passing'), ref('Transformer', { contexts: ['a', 'b'] }, 200000), ref('method', { intents: ['methodology'] })]);
  assert.deepEqual(list.map(c => c.title), ['Transformer', 'method']);
});

test('references retry when rate limited', async () => {
  const replies = [new Response('', { status: 429 }), new Response('{"data":[1]}')];
  assert.deepEqual(await fetchReferences('x', async () => replies.shift(), async () => {}), [1]);
});

function fakeEnv(library = {}) {
  return {
    getPaper: async id => ({ id, title: `T${id}`, abstract: 'a', published: '2020-01-01', category: 'cs.CL' }),
    getReferences: async () => [], readSection: async () => ({}), findSummary: async () => null,
    library: () => library,
    save: async (p, changes) => { library[p.id] = { status: 'to-read', ...p, ...library[p.id], ...changes }; }
  };
}

test('tools enforce depth, understood papers and unknown parents', async () => {
  const library = { b: { status: 'understood' } };
  const { run, path } = createTools('root', fakeEnv(library));
  const add = (arxiv_id, required_by) => run.save_to_library({ arxiv_id, required_by, reason: 'r', area: 'x' });
  await add('a', 'root');
  await add('b', 'root');
  await add('c', 'a');
  await assert.rejects(add('d', 'c'), /stops 2 levels/);
  await assert.rejects(add('e', 'zzz'), /not on the path/);
  await assert.rejects(run.get_references({ arxiv_id: 'c' }), /limit/);
  await assert.rejects(run.get_references({ arxiv_id: 'b' }), /understood/);
  assert.equal(library.b.status, 'understood');
  assert.deepEqual(path().map(s => s.id), ['c', 'a', 'b']);
});

test('the loop returns errors to the model and sends the whole history back', async () => {
  const turn = parts => new Response(JSON.stringify({ candidates: [{ content: { role: 'model', parts } }] }));
  const replies = [
    turn([{ text: 'look up' }, { functionCall: { name: 'get_paper', id: '1', args: {} }, thoughtSignature: 'sig' }]),
    turn([{ functionCall: { name: 'save_to_library', id: '2', args: { arxiv_id: 'a', required_by: 'root', reason: 'r', area: 'x' } } }]),
    turn([{ text: 'Read a first.' }])
  ];
  const bodies = [], events = [];
  const result = await runAgent({ rootId: 'root', model: 'm', key: 'k', env: fakeEnv(), onEvent: e => events.push(e), fetchFn: async (_, o) => { bodies.push(JSON.parse(o.body)); return replies.shift(); } });
  assert.equal(result.path.length, 1);
  assert.equal(bodies[2].contents.length, 5);
  assert.equal(bodies[2].contents[1].parts[1].thoughtSignature, 'sig');
  assert.match(bodies[1].contents[2].parts[0].functionResponse.response.error, /Missing argument/);
  assert.deepEqual(events.map(e => e.type).filter(t => t !== 'waiting'), ['query', 'thought', 'call', 'result', 'call', 'result', 'final']);
});
