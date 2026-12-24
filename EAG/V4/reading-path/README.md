# Reading Path

A Chrome extension that works out what to read before an arXiv paper, and keeps your reading library.

## Install
1. `chrome://extensions`, turn on Developer mode, "Load unpacked", choose `extension/`.
2. Open the extension's options, paste a Gemini API key (Google AI Studio) and/or an OpenRouter key, Save.
3. Open an arXiv abstract, HTML or PDF page and click the extension icon.

## Use
- **Save to library:** status (to read, reading, understood) and research area. Export as Markdown or JSON.
- **Summarise:** streamed, schema-checked JSON, retried once with the validation error.
- **Build reading path:** an agent loop. Every tool call and result is shown. "Export agent log" saves it.

## Agent tools
| Tool | Does |
|---|---|
| `get_paper` | Title, date, area, abstract (arXiv) |
| `get_references` | Candidate prerequisites with citing sentences (Semantic Scholar) |
| `read_paper_section` | Headings or one section (arXiv HTML) |
| `check_library` | Which papers you already have, and their status |
| `save_to_library` | Adds a prerequisite with a reason and area |
| `find_summary` | instaxiv summary link |

Limits: two levels deep, 10 papers. Only papers with an arXiv id can be saved.

## Two-model comparison (S2)
Options page, "Run baseline". Tasks are in `extension/tasks.js`.

_Results: not run yet._

## Example runs (S3)
Full logs of queries, tool calls, results and the final answer, both on LoRA (2106.09685) with `anthropic/claude-haiku-5.5`.

| Log | Version | Tools used | Outcome |
|---|---|---|---|
| [two levels (shown in the video)](logs/lora-haiku-two-levels.json) | 0.4.1 | `get_paper`, `check_library`, `get_references` (3x), `save_to_library` (3x), `find_summary` (3x) | Transformer understood; saved BERT and adapter tuning, then residual adapters at level 2 |
| [empty library](logs/lora-haiku-empty-library.json) | 0.4.0 | `get_paper`, `get_references` (3x), `check_library`, `save_to_library` (2x) | Saved the Transformer and adapter tuning |
| [Transformer understood](logs/lora-haiku-transformer-understood.json) | 0.4.1 | `get_paper`, `get_references` (2x), `check_library`, `save_to_library`, `find_summary` | Skipped the Transformer, saved BERT, added nothing under it |

## Tests
`npm test`
