import { DEFAULT_MODELS, HAIKU, keyFor, structured } from './gemini.js';
import { SUMMARY_SCHEMA, summaryPrompt } from './tasks.js';
import { fetchReferences, htmlReferences, readSection } from './sources.js';
import { runAgent } from './agent.js';
import { STATUSES, parseArxivId, defaultArea, fetchPaper, findSummary, upsert, toMarkdown } from './papers.js';

const $ = id => document.getElementById(id);
let library = {};
let current = null;
let shownId = null;

const option = (value, label = value) => new Option(label, value);
$('status').append(...STATUSES.map(s => option(s)));
$('filter').append(option('', 'all statuses'), ...STATUSES.map(s => option(s)));

async function persist(next) {
  library = next;
  await chrome.storage.local.set({ library });
  renderList();
}

function renderList() {
  const all = Object.values(library);
  const shown = all.filter(p => !$('filter').value || p.status === $('filter').value);
  $('count').textContent = `${all.filter(p => p.status === 'understood').length} of ${all.length} understood`;
  $('areas').replaceChildren(...[...new Set(all.map(p => p.area))].sort().map(a => option(a)));
  const nodes = [];
  for (const area of [...new Set(shown.map(p => p.area))].sort()) {
    nodes.push(Object.assign(document.createElement('h3'), { textContent: area }));
    for (const p of shown.filter(x => x.area === area)) {
      const item = document.createElement('div');
      item.className = 'item';
      const remove = Object.assign(document.createElement('button'), { textContent: '✕', title: 'Remove' });
      remove.onclick = () => { const { [p.id]: _, ...rest } = library; persist(rest); };
      const link = Object.assign(document.createElement('a'), { textContent: p.title, href: `https://arxiv.org/abs/${p.id}`, target: '_blank' });
      const info = Object.assign(document.createElement('div'), { textContent: `${p.published.slice(0, 4)} · ${p.status}`, className: 'muted' });
      item.append(remove, link, info);
      nodes.push(item);
    }
  }
  $('list').replaceChildren(...nodes);
}

async function showTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const id = parseArxivId(tab?.url || '');
  if (id === shownId) return;
  shownId = id;
  current = null;
  $('paper').hidden = true;
  $('summary').hidden = true;
  $('streaming').hidden = true;
  $('digest').replaceChildren();
  $('message').hidden = false;
  $('message').textContent = id ? `Loading ${id}…` : 'Open an arXiv paper to add it.';
  if (!id) return;
  try {
    const paper = library[id] || await fetchPaper(id);
    if (id !== shownId) return; // the user moved on while we were loading
    current = paper;
    $('title').textContent = paper.title;
    $('meta').textContent = `${paper.authors.slice(0, 3).join(', ')}${paper.authors.length > 3 ? ' et al.' : ''} · ${paper.published}`;
    $('status').value = paper.status || 'to-read';
    $('area').value = paper.area || defaultArea(paper.category);
    $('save').textContent = library[id] ? 'Update' : 'Save to library';
    $('message').hidden = true;
    $('paper').hidden = false;
    const url = await findSummary(id).catch(() => null);
    if (url && id === shownId) { $('summary').href = url; $('summary').hidden = false; }
  } catch (err) {
    if (id === shownId) { $('message').textContent = err.message; shownId = null; }
  }
}

$('save').onclick = async () => {
  if (!current) return;
  const changes = { status: $('status').value, area: $('area').value.trim() || 'Unsorted' };
  await persist(upsert(library, current, changes));
  current = library[current.id];
  $('save').textContent = 'Update';
};
$('filter').onchange = renderList;

const el = (tag, textContent, className = '') => Object.assign(document.createElement(tag), { textContent, className });
const settings = () => chrome.storage.local.get({ geminiKey: '', openrouterKey: '', models: DEFAULT_MODELS });

async function loadModels() {
  const { models } = await settings();
  const chosen = $('model').value;
  const all = [...new Set([...models, HAIKU])];
  $('model').replaceChildren(...all.map(m => option(m)));
  if (all.includes(chosen)) $('model').value = chosen;
}

$('options').onclick = () => chrome.runtime.openOptionsPage();

$('summarise').onclick = async () => {
  const id = shownId;
  $('summarise').disabled = true;
  $('digest').replaceChildren();
  $('streaming').hidden = false;
  $('streaming').textContent = 'Waiting for the model…';
  try {
    const paper = current.abstract ? current : { ...current, ...await fetchPaper(id) };
    const key = keyFor($('model').value, await settings());
    const { value } = await structured({
      model: $('model').value, key, schema: SUMMARY_SCHEMA,
      prompt: summaryPrompt(paper, [...new Set(Object.values(library).map(p => p.area))]),
      onText: text => { if (id === shownId) $('streaming').textContent = text; }
    });
    if (id !== shownId) return;
    $('streaming').hidden = true;
    $('area').value = value.area;
    const list = items => { const ul = el('ul', ''); ul.append(...items.map(i => el('li', i))); return ul; };
    $('digest').replaceChildren(el('p', value.summary), el('h3', 'Key ideas'), list(value.key_ideas),
      el('h3', 'Know this first'), list(value.assumed_background),
      el('p', 'Suggested area filled in above. Save or Update to keep it.', 'muted'));
  } catch (err) {
    if (id === shownId) { $('streaming').hidden = true; $('digest').replaceChildren(el('p', err.message, 'error')); }
  } finally {
    $('summarise').disabled = false;
  }
};

let log = [];
let controller = null;

function renderPath(path) {
  $('path').replaceChildren(...path.map(s => {
    const li = el('li', '');
    li.append(Object.assign(el('a', s.title), { href: `https://arxiv.org/abs/${s.id}`, target: '_blank' }),
      el('div', `level ${s.level} · ${library[s.id]?.status || 'removed'} · ${s.reason}`, 'muted'));
    if (s.summary) li.append(Object.assign(el('a', 'Summary on instaxiv'), { href: s.summary, target: '_blank' }));
    return li;
  }));
}

let ticker = null;
function waiting(rootId, turn) {
  clearInterval(ticker);
  const start = Date.now();
  const show = () => { $('agentState').textContent = `for ${rootId}: waiting for the model, call ${turn} (${Math.round((Date.now() - start) / 1000)} s)`; };
  show();
  ticker = setInterval(show, 1000);
}

function renderEvent(e) {
  if (e.type === 'waiting') { waiting(e.rootId, e.turn); return; }
  if (e.type !== 'note') clearInterval(ticker);
  log.push(e);
  const short = v => { const s = JSON.stringify(v); return s.length > 90 ? s.slice(0, 90) + '…' : s; };
  let node;
  if (e.type === 'call' || e.type === 'result') {
    const value = e.type === 'call' ? e.args : e.response;
    node = el('details', '', e.response?.error ? 'error' : '');
    node.append(el('summary', `${e.type === 'call' ? '→' : '←'} ${e.name} ${short(value)}`), el('pre', JSON.stringify(value, null, 2)));
  } else {
    node = el('p', e.text, e.type);
  }
  $('steps').append(node);
}

$('build').onclick = async () => {
  const rootId = shownId;
  const key = keyFor($('model').value, await settings());
  controller = new AbortController();
  log = [];
  $('agent').hidden = false;
  $('steps').replaceChildren();
  $('path').replaceChildren();
  $('build').disabled = true;
  $('stop').hidden = false;
  $('agentState').textContent = `for ${rootId}: working…`;
  const env = {
    getPaper: fetchPaper, findSummary,
    getReferences: async id => {
      const found = await fetchReferences(id).catch(() => []);
      return found.length ? found : htmlReferences(id);
    },
    readSection: (id, section) => readSection(id, section),
    library: () => library,
    save: (paper, changes) => persist(upsert(library, paper, changes))
  };
  try {
    const result = await runAgent({ rootId, model: $('model').value, key, env, onEvent: e => renderEvent({ ...e, rootId }), signal: controller.signal });
    renderPath(result.path);
    await chrome.storage.local.set({ lastRun: { rootId, path: result.path, log } });
    $('agentState').textContent = `for ${rootId}: ${result.path.length} papers, ${result.turns} model calls`;
  } catch (err) {
    const stopped = controller.signal.aborted;
    renderEvent({ type: stopped ? 'final' : 'error', text: stopped ? 'Stopped.' : err.message, time: new Date().toISOString() });
    $('agentState').textContent = `for ${rootId}: ${stopped ? 'stopped' : 'failed'}`;
    await chrome.storage.local.set({ lastRun: { rootId, path: [], log } });
  } finally {
    clearInterval(ticker);
    $('build').disabled = false;
    $('stop').hidden = true;
  }
};
$('stop').onclick = () => controller?.abort();
$('exportLog').onclick = () => download('agent-log.json', JSON.stringify(log, null, 2));
chrome.storage.onChanged.addListener(changes => { if (changes.models) loadModels(); });

function download(name, text) {
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([text])), download: name });
  a.click();
  URL.revokeObjectURL(a.href);
}
$('exportMd').onclick = () => download('reading-library.md', toMarkdown(library));
$('exportJson').onclick = () => download('reading-library.json', JSON.stringify(library, null, 2));

chrome.tabs.onActivated.addListener(showTab);
chrome.tabs.onUpdated.addListener((_, change) => { if (change.url) showTab(); });

library = (await chrome.storage.local.get({ library: {} })).library;
renderList();
await loadModels();
const { lastRun } = await chrome.storage.local.get('lastRun');
if (lastRun) {
  $('agent').hidden = false;
  lastRun.log.forEach(renderEvent);
  renderPath(lastRun.path);
  $('agentState').textContent = `last run, ${lastRun.rootId}`;
}
showTab();
