// The summary schema and prompt (S2), and the baseline task set used to compare two models.
export const SUMMARY_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string', description: 'Three plain sentences.' },
    area: { type: 'string', description: 'Short research area name.' },
    key_ideas: { type: 'array', items: { type: 'string' } },
    assumed_background: { type: 'array', items: { type: 'string' }, description: 'What a reader must already know.' }
  },
  required: ['summary', 'area', 'key_ideas', 'assumed_background']
};

export const summaryPrompt = (paper, areas = []) =>
  `Summarise this paper for a reader deciding what to study first.
${areas.length ? `Reuse one of these research areas if it fits: ${areas.join('; ')}.\n` : ''}Title: ${paper.title}
Abstract: ${paper.abstract}`;

export const BASELINE = [
  { id: '2106.09685', task: 'area is fine-tuning', pass: v => /tun|adapt/i.test(v.area) },
  { id: '1706.03762', task: 'names attention', pass: v => /attention/i.test(v.summary + v.key_ideas.join()) },
  { id: '2005.11401', task: 'background: retrieval and seq2seq', pass: v => { const b = v.assumed_background.join(); return /retriev/i.test(b) && /seq(uence)?.?(2|to).?seq|generat|transformer|encoder/i.test(b); } },
  { id: '2305.18290', task: 'background: RLHF', pass: v => /RLHF|human feedback/i.test(v.assumed_background.join()) },
  { id: '2312.00752', task: 'names state space models', pass: v => /state.?space/i.test(v.summary + v.key_ideas.join()) }
];

export const cost = (usage, price) => (usage.input * price.input + usage.output * price.output) / 1e6;

export function resultsTable(rows) {
  const pct = (n, d) => `${Math.round(100 * n / d)}%`;
  const lines = rows.map(r => `| ${r.model} | ${pct(r.success, r.total)} | ${pct(r.validFirst, r.total)} | ${(r.ms / r.total / 1000).toFixed(1)} s | ${r.price ? '$' + cost(r.usage, r.price).toFixed(4) : `${r.usage.input} in / ${r.usage.output} out tokens`} |`);
  return ['| Model | Success | Valid JSON (first try) | Mean latency | Cost, all tasks |', '|---|---|---|---|---|', ...lines].join('\n');
}
