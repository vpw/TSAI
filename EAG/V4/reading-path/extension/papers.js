// Pure helpers plus the two network lookups.
export const STATUSES = ['to-read', 'reading', 'understood'];

export function parseArxivId(url) {
  let u;
  try { u = new URL(url); } catch { return null; }
  if (!/^(www\.)?arxiv\.org$/.test(u.hostname)) return null;
  const m = u.pathname.match(/^\/(?:abs|pdf|html)\/(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?\/\d{7})(?:v\d+)?(?:\.pdf)?\/?$/);
  return m ? m[1] : null;
}

const AREAS = {
  'cs.CL': 'Language models and NLP', 'cs.LG': 'Machine learning', 'cs.CV': 'Vision',
  'cs.AI': 'AI and agents', 'cs.DC': 'Systems', 'stat.ML': 'Machine learning'
};
export const defaultArea = category => AREAS[category] || category || 'Unsorted';

export async function fetchPaper(id) {
  const res = await fetch(`https://export.arxiv.org/api/query?id_list=${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(`arXiv returned ${res.status}. Wait a few seconds and try again.`);
  const entry = new DOMParser().parseFromString(await res.text(), 'application/xml').querySelector('entry');
  const text = sel => entry?.querySelector(sel)?.textContent.replace(/\s+/g, ' ').trim() || '';
  if (!entry || !text('published')) throw new Error(`arXiv has no paper with id ${id}.`);
  const category = entry.getElementsByTagName('arxiv:primary_category')[0]?.getAttribute('term') || '';
  return {
    id, title: text('title'), abstract: text('summary'), published: text('published').slice(0, 10), category,
    authors: [...entry.querySelectorAll('author > name')].map(n => n.textContent.trim())
  };
}

// instaxiv answers 200 even for unknown ids, with the placeholder title "arXiv <id> | InstaXiv".
export function isSummaryPage(html) {
  const title = html.match(/<title>([^<]*)<\/title>/i)?.[1].trim();
  return !!title && !/^arXiv \S+ \| InstaXiv$/.test(title);
}
export const summaryUrl = id => `https://instaxiv.com/p/${id}`;
export async function findSummary(id) {
  const res = await fetch(summaryUrl(id));
  return res.ok && isSummaryPage(await res.text()) ? summaryUrl(id) : null;
}

export function upsert(library, paper, changes, now = new Date().toISOString()) {
  const old = library[paper.id];
  const entry = { area: defaultArea(paper.category), status: 'to-read', addedAt: now, ...paper, ...old, ...changes, updatedAt: now };
  return { ...library, [paper.id]: entry };
}

export function toMarkdown(library) {
  const byArea = {};
  for (const p of Object.values(library)) (byArea[p.area] ||= []).push(p);
  return '# Reading library\n' + Object.keys(byArea).sort().map(area =>
    `\n## ${area}\n\n` + byArea[area].sort((a, b) => a.published.localeCompare(b.published)).map(p =>
      `- [${p.status === 'understood' ? 'x' : ' '}] [${p.title}](https://arxiv.org/abs/${p.id}) (${p.published.slice(0, 4)}, ${p.status})`
    ).join('\n') + '\n').join('');
}
