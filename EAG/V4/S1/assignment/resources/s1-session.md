# Session 1 - Project Kickoff, Foundations & the SDLC Baseline

Source: https://axiom.theschoolofai.in/courses/cmvq80zix089b09pnbg3vcm79/sessions/eagv4s01/lesson (read 2026-12-23). Condensed notes, not a verbatim copy.

## Course framing
Producers of agents and agentic tooling, not consumers. Transcript and video are linked at the foot of the page.
Languages/formats expected: Python, JS/TS, SQL, Bash, JSON, YAML, CSV, Markdown, HDF5, ONNX/GGUF.
Concepts: LLMs and transformers, prompting, memory (FAISS, Milvus), planning (ReACT), function calling,
REST/GraphQL, gRPC, browser automation, Docker, CI/CD, Gradio/FastAPI.

## Coding agents and Git
Use Claude Code / Antigravity / Codex in agent mode. Commit after every change. https://learngitbranching.js.org/
Create a Google AI Studio account and Gemini Flash API key (https://aistudio.google.com/).

## How models are trained
Worked example y = mx + 4, points (1,6) and (2,8), L1 loss, learning rate 0.5: m goes 0, 0.5, 1.0, 1.5, 2.0.
Universal approximation theorem (1989), backprop popularised 1986, AlexNet on two GTX 580s (2012).

## Attention is all you need
No labelled data needed, one architecture, scales with money, interpretable.
Principle: if the model or agent can decide, let it decide.
Inside the model: embeddings, position encoding, attention, multi-head, add, norm, feed forward, Nx, linear, softmax.

## The SDLC with agents
Plan, specify, build, test, review, release, maintain. Review becomes the bottleneck; agents need written specs
and a decision log; the author of code cannot be its only checker.
Course project: one customer-operations assistant (invoice/status enquiries, reconciliation, actions a person
approves). Session 1 creates its spec, repository, issue board, acceptance criteria and baseline task set.
Revisited in Sessions 16-19 with parallel coding agents.
