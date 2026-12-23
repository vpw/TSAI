// Semantic Scholar references and arXiv HTML sections.
const sleep = ms => new Promise(r => setTimeout(r, ms));

export async function fetchReferences(id, fetchFn = fetch, wait = sleep) {
  const url = `https://api.semanticscholar.org/graph/v1/paper/arXiv:${id}/references?fields=title,year,externalIds,citationCount,isInfluential,intents,contexts&limit=500`;
  for (let attempt = 0; ; attempt++) {
    const res = await fetchFn(url);
    if (res.ok) return (await res.json()).data || [];
    if (res.status === 429 && attempt < 4) { await wait(2000 * 2 ** attempt); continue; }
    throw new Error(`Semantic Scholar returned ${res.status}. Use read_paper_section on the introduction or related work instead.`);
  }
}

// No single signal is enough (see SPEC.md), so keep anything that passes one and let the model judge.
export function candidates(references, limit = 20) {
  const score = r => (r.isInfluential ? 3 : 0) + (r.intents?.includes('methodology') ? 2 : 0) +
    Math.min(r.contexts?.length || 0, 5) + ((r.citedPaper.citationCount || 0) >= 5000 ? 2 : 0);
  return references
    .filter(r => r.citedPaper?.title && (r.isInfluential || r.intents?.includes('methodology') ||
      (r.contexts?.length || 0) >= 2 || r.citedPaper.citationCount >= 5000))
    .sort((a, b) => score(b) - score(a) || (b.citedPaper.citationCount || 0) - (a.citedPaper.citationCount || 0))
    .slice(0, limit)
    .map(r => ({
      arxiv_id: r.citedPaper.externalIds?.ArXiv || null,
      title: r.citedPaper.title,
      year: r.citedPaper.year,
      citations: r.citedPaper.citationCount,
      influential: r.isInfluential,
      intents: r.intents,
      citing_sentences: (r.contexts || []).slice(0, 3).map(c => c.slice(0, 250))
    }));
}

export async function readSection(id, section, fetchFn = fetch) {
  const res = await fetchFn(`https://arxiv.org/html/${id}`);
  if (!res.ok) throw new Error(`arXiv has no HTML version of ${id}. Rely on the abstract and the citing sentences.`);
  const doc = new DOMParser().parseFromString(await res.text(), 'text/html');
  const clean = s => s.replace(/\s+/g, ' ').trim();
  const sections = [...doc.querySelectorAll('section.ltx_section, section.ltx_appendix')]
    .map(el => ({ heading: clean(el.querySelector('h2')?.textContent || ''), el })).filter(s => s.heading);
  const headings = sections.map(s => s.heading);
  if (!section) return { headings };
  const found = sections.find(s => s.heading.toLowerCase().includes(section.toLowerCase()));
  if (!found) throw new Error(`No section matches "${section}". Choose one of: ${headings.join(' | ')}`);
  return { heading: found.heading, text: clean(found.el.textContent).slice(0, 4000) };
}
