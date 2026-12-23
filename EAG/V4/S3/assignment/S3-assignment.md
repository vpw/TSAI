# Session 3 - Assignment QnA

Source: https://axiom.theschoolofai.in/courses/cmvq80zix089b09pnbg3vcm79/assignments/eagv4s03asg (read 2026-12-23)
Due Sat 26 Dec 2026, 7:00 AM. 1000 points. Resubmission allowed. Rubric tab lists no criteria.
Submission: YouTube link (500) and GitHub repo link (500).

## Brief (verbatim)
Make a simple **Agentic AI Chrome Plugin (or App)**. Assignment 1 made a plugin, 2 added an LLM, 3 makes it agentic.

Your plugin must handle something an LLM cannot do alone (or would hallucinate), for example:
- Calculations: Calculate the sum of the exponential values of the first 6 Fibonacci numbers.
- External tool use: Find the top OTT series this week and send them to me on Telegram or email.
- Continuous monitoring: Track the price of a stock (or the temperature) and update me as soon as it crosses X.
- Multi-step research: Find news about a stock for the last month and link each news date to the price movement on that date.

To get there you must:
- Call your LLM multiple times in a loop. Each query carries all past interaction: Query 1, LLM response, tool call, tool result, Query 2, ... final result.
- Show the agent's reasoning chain. Display each tool call and result, not only the final answer.
- Write at least 3 custom tool functions that fit your use case. Each student should have different tools.
- Give each tool a clear name, a described schema, and a helpful error message (Part 6).
- Keep things very simple.

Submit two links: a YouTube video of the agent working in your plugin, and a GitHub repository with your
code, your LLM logs (conversation, tool calls and results) and a short README saying which tools the agent
used for each example.

"Chrome Plugin" is a suggestion; something more complex is fine. Optional: share on LinkedIn or X.
Class practice code: https://axiom.theschoolofai.in/uploads/canvas-import/eag-v3/recovered/s3_code.zip
