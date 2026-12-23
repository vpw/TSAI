import test from 'node:test';
import assert from 'node:assert/strict';
import { parseArxivId, isSummaryPage, upsert, toMarkdown } from '../extension/papers.js';

test('reads the id from abs, pdf and html pages', () => {
  assert.equal(parseArxivId('https://arxiv.org/abs/2106.09685v2'), '2106.09685');
  assert.equal(parseArxivId('https://arxiv.org/pdf/2106.09685.pdf'), '2106.09685');
  assert.equal(parseArxivId('https://arxiv.org/html/2404.19756v5#S1'), '2404.19756');
  assert.equal(parseArxivId('https://arxiv.org/abs/hep-th/9901001'), 'hep-th/9901001');
  assert.equal(parseArxivId('https://example.com/abs/2106.09685'), null);
  assert.equal(parseArxivId('https://arxiv.org/list/cs.LG/recent'), null);
});

test('rejects the instaxiv placeholder page', () => {
  assert.equal(isSummaryPage('<title>arXiv 9999.99999 | InstaXiv</title>'), false);
  assert.equal(isSummaryPage('<title>LoRA: Low-Rank Adaptation | InstaXiv</title>'), true);
  assert.equal(isSummaryPage('<html></html>'), false);
});

test('saving twice keeps the date added and updates the status', () => {
  const paper = { id: '1', title: 'T', published: '2021-06-17', category: 'cs.CL', authors: [] };
  const first = upsert({}, paper, {}, 'a');
  const second = upsert(first, paper, { status: 'understood' }, 'b');
  assert.equal(second['1'].addedAt, 'a');
  assert.equal(second['1'].updatedAt, 'b');
  assert.equal(second['1'].area, 'Language models and NLP');
  assert.match(toMarkdown(second), /- \[x\] \[T\]/);
});
