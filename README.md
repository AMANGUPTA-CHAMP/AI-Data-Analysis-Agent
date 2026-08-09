# DataMind — AI Data Analysis Agent

An agentic AI tool that lets you upload a CSV and ask plain-English
questions about it. Unlike a single API call, this runs a real multi-step
**agent loop** — understand → plan → act → observe → answer — and shows
its reasoning at every step, not just a final number.

## Why this counts as "agentic," not just "an API call"

Most "AI data chat" demos are a single prompt: "here's my data, answer
this question" → one LLM call → done. That's not an agent, it's a wrapper.

This project instead:
1. **Tries a fast, free, rule-based planner first** — pattern-matches the
   question against known analytical operations (aggregation, top-N,
   correlation, group-by, filters) using fuzzy column-name matching. Most
   everyday questions resolve here with zero API cost and near-instant
   latency.
2. **Falls back to an LLM planner only when needed** — if the rules can't
   confidently answer, it delegates to Claude to *generate* pandas code
   for the specific question (a genuine "write and run a tool" step, not
   a canned answer).
3. **Never blindly executes AI-generated code** — every snippet (from
   either planner) runs through an AST-based safety sandbox
   (`sandbox.py`) that rejects imports, file/network access, and dunder
   attribute access before execution.
4. **Reports its own reasoning** — the UI shows each stage the agent went
   through (Understand → Plan → Act → Observe), which source resolved the
   answer (rules vs. LLM), and the exact code that ran when the LLM was
   used.

## Project structure

```
data_analysis_agent/
├── app.py              # FastAPI backend (upload, ask, sample dataset endpoints)
├── agent.py            # The agent loop: RuleBasedPlanner + LLMPlanner
├── sandbox.py           # AST-based safe code execution
├── requirements.txt
├── Procfile
├── templates/
│   └── index.html      # Full UI (landing page + agent console)
└── sample_data/
    └── sales_data.csv  # 600-row sample dataset for instant demo
```

## Setup

```bash
pip install -r requirements.txt
```

## Run locally

```bash
python app.py
```
Then open **http://127.0.0.1:8000**.

### Optional: enable full LLM-powered analysis

Without an API key, the agent still answers common questions (totals,
averages, top-N, correlations, "X by Y" breakdowns, previews) via the
rule-based planner. To let it handle *any* open-ended question, set:

```bash
export ANTHROPIC_API_KEY=your-key-here   # Windows: set ANTHROPIC_API_KEY=your-key-here
python app.py
```

## Deploy (Render)

1. Push this project to GitHub.
2. On [render.com](https://render.com) → New → Web Service → connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT`
5. (Optional) Add an environment variable `ANTHROPIC_API_KEY` under
   Settings → Environment to enable the LLM fallback on the live site.
6. Deploy — you'll get a live URL like `https://your-app.onrender.com`.

## Interview talking points

**Q: Why not just send every question straight to an LLM?**
A: Cost, latency, and reliability. Most analytical questions (sums,
averages, top-N, group-bys) follow predictable patterns that a
rule-based interpreter answers instantly and for free. Reserving the LLM
for genuinely open-ended questions is a common production pattern —
cheap deterministic paths first, expensive general-purpose fallback
second.

**Q: How do you keep LLM-generated code from doing something dangerous?**
A: The generated snippet is parsed into a Python AST and walked before
execution. Anything outside an explicit allow-list of safe node types is
rejected — no imports, no `eval`/`exec`/`open`, no dunder attribute
access (the most common sandbox-escape vector). Execution then happens
with a restricted `__builtins__` dict exposing only a small safe subset
(`len`, `sum`, `sorted`, etc.) plus `pd` and the dataframe. I'd flag
honestly that this is a demo-grade sandbox, not a production one — real
isolation needs a separate process/container with no network access and
resource limits.

**Q: What's the actual "agent" part, versus just a chatbot?**
A: The loop structure: every question goes through distinct
understand/plan/act/observe/answer stages, the agent tries multiple
strategies (rules, then LLM) rather than one fixed path, and it reports
which strategy resolved the answer and why. That's the core of what
separates "agent" from "single prompt-response."

**Q: How would you extend this for production?**
A: Persistent dataset storage (S3 + a real DB instead of an in-memory
dict), streaming responses so long LLM-generated analyses show progress,
multi-turn context (so "now break that down by month" can reference the
previous answer), and a broader rule library learned from real usage logs.
