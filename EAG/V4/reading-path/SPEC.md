# Reading Path: spec

A Chrome extension (Manifest V3, side panel) that, for an arXiv paper, works out what to read first and
keeps a personal library of those papers with a reading status and research area.

## Stages (one extension, three submissions)
| Stage | Adds | Assignment |
|---|---|---|
| S1 | Detect the arXiv paper on the tab, save it, set status and area, link to instaxiv, export | EAG V4 S1 |
| S2 | Gemini summary and area suggestion: streaming, schema-checked JSON, one retry, two-model table | S2 |
| S3 | Agent loop that builds the prerequisite reading path, with every tool call shown | S3 |

## Scope
arXiv abs, HTML and PDF pages. The paper id comes from the URL; content is fetched from arXiv, not scraped
from the open viewer. Local PDFs and other sites are out of scope for now.

## Library (chrome.storage.local)
`id, title, authors, published, category, area, status, addedAt, updatedAt`
Status: `to-read`, `reading`, `understood`. Area: free text, defaulting from the arXiv category.

## S2: model output
Gemini API, key entered by the user on the options page and kept in extension storage. Never committed.
Models chosen from the API's model list; defaults `gemini-3.8-flash` and `gemini-3.5-flash-lite`.
Schema: `{summary: string, area: string, key_ideas: string[], assumed_background: string[]}`.
Validate every reply; on failure retry once with the validation error in the prompt.

## S3: agent
Tools, each with a schema and an error message that says what to do next:
`get_paper(id)`, `get_references(id)`, `read_paper_section(id, section)`, `check_library(ids)`,
`save_to_library(id, status, area, reason)`, `find_summary(id)`.

### Path depth
Level 1: prerequisites of the open paper. Level 2: prerequisites of the level 1 papers chosen, not of every
reference. Stop at level 2, about 10 papers in total. Do not expand a paper marked `understood`.

### Choosing significant references
No single signal is enough. Measured on LoRA (2106.09685), Semantic Scholar, 2026-12-23:
- `isInfluential` includes AdamW and the WebNLG dataset, and omits "Attention Is All You Need".
- Citation count measures fame, not relevance to this paper (BERT, GPT-3 and AdamW all rank high).

So code builds a candidate list (influential, or `methodology` intent, or cited in 2+ places, or very highly
cited) and the model decides from the citing sentences (`contexts`) whether each is a prerequisite:
"can I follow this paper without reading that one?" It records a one-line reason. Citation count only breaks
ties. Datasets, benchmarks and optimizers are excluded unless the paper's method depends on them.

## Baseline task set (run on two models in S2)
| # | Paper | Task | Success |
|---|---|---|---|
| 1 | 2106.09685 LoRA | summary + area | valid JSON; area is fine-tuning or close |
| 2 | 1706.03762 Transformer | summary + area | valid JSON; names attention |
| 3 | 2005.11401 RAG | assumed background | lists retrieval and seq2seq models |
| 4 | 2305.18290 DPO | assumed background | lists RLHF |
| 5 | 2312.00752 Mamba | summary + area | valid JSON; names state space models |

Record success, valid-JSON rate, latency and cost per model.

## Later (parked, not part of the assignments)
- Sync the library with Zotero.
- Export to a PKM tool (org-roam or Obsidian), linking with the user's separate PKM work. One note per paper,
  prerequisite links between notes.
- Import into the local arXiv library.
- Non-arXiv sources and local PDFs.
