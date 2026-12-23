import { DEFAULT_MODELS, HAIKU, keyFor, listModels, structured } from './gemini.js';
import { BASELINE, SUMMARY_SCHEMA, summaryPrompt, resultsTable } from './tasks.js';
import { fetchPaper } from './papers.js';

const $ = id => document.getElementById(id);
const DEFAULT_PRICES = [{ input: 0.75, output: 3.75 }, { input: 0.30, output: 2.50 }];
const sleep = ms => new Promise(r => setTimeout(r, ms));

const saved = await chrome.storage.local.get({ geminiKey: '', openrouterKey: '', models: DEFAULT_MODELS, prices: DEFAULT_PRICES });
$('key').value = saved.geminiKey;
$('orKey').value = saved.openrouterKey;
[$('modelA').value, $('modelB').value] = saved.models;
[[$('inA').value, $('outA').value], [$('inB').value, $('outB').value]] = saved.prices.map(p => [p.input, p.output]);

async function save() {
  const settings = {
    geminiKey: $('key').value.trim(),
    openrouterKey: $('orKey').value.trim(),
    models: [$('modelA').value.trim(), $('modelB').value.trim()],
    prices: [{ input: +$('inA').value, output: +$('outA').value }, { input: +$('inB').value, output: +$('outB').value }]
  };
  await chrome.storage.local.set(settings);
  return settings;
}

async function loadList(key) {
  const names = await listModels(key);
  $('models').replaceChildren(...[...names, HAIKU].map(n => new Option(n)));
  return names;
}

$('save').onclick = async () => {
  const { geminiKey, models } = await save();
  if (!geminiKey) { $('status').textContent = 'Saved.'; return; }
  try {
    const names = await loadList(geminiKey);
    const unknown = models.filter(m => !m.includes('/') && !names.includes(m));
    $('status').textContent = unknown.length ? `Saved. The key works, but these models are not listed: ${unknown.join(', ')}` : 'Saved. The key works.';
  } catch (err) {
    $('status').textContent = `Saved, but: ${err.message}`;
  }
};

$('run').onclick = async () => {
  $('run').disabled = true;
  $('table').textContent = '';
  const log = line => { $('progress').textContent += line + '\n'; };
  $('progress').textContent = '';
  try {
    const settings = await save();
    const { models, prices } = settings;
    const papers = [];
    log('Fetching the 5 papers from arXiv (about 15 s)…');
    for (const task of BASELINE) { papers.push(await fetchPaper(task.id)); await sleep(3000); }
    const rows = [];
    for (const [m, model] of models.entries()) {
      const row = { model, price: prices[m], total: BASELINE.length, success: 0, validFirst: 0, ms: 0, usage: { input: 0, output: 0 } };
      for (const [i, task] of BASELINE.entries()) {
        log(`${model} | ${task.id}: waiting…`);
        const start = performance.now();
        let outcome;
        try {
          const r = await structured({ model, key: keyFor(model, settings), schema: SUMMARY_SCHEMA, prompt: summaryPrompt(papers[i]), onRetry: log });
          const ok = task.pass(r.value);
          row.success += ok;
          row.validFirst += r.attempts === 1;
          row.usage.input += r.usage.input;
          row.usage.output += r.usage.output;
          outcome = `${ok ? 'pass' : 'fail'}, attempt ${r.attempts}`;
        } catch (err) {
          row.usage.input += err.usage?.input || 0;
          row.usage.output += err.usage?.output || 0;
          outcome = err.message;
        }
        const ms = performance.now() - start;
        row.ms += ms;
        log(`${model} | ${task.id} ${task.task}: ${outcome} (${(ms / 1000).toFixed(1)} s)`);
      }
      rows.push(row);
    }
    $('table').textContent = resultsTable(rows);
  } catch (err) {
    log(err.message);
  } finally {
    $('run').disabled = false;
  }
};

if (saved.geminiKey) loadList(saved.geminiKey).catch(() => {});
