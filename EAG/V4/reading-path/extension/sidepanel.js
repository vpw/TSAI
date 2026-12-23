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
showTab();
