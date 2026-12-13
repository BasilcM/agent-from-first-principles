# agent-from-first-principles

The code for the 7-part series **"Agents from First Principles: Build an AI Agent from Scratch"** by [Basil Chacko Mathew](https://basilchackomathew.com).

It's a complete customer-support agent for **VoltCart**, a fictional electronics shop. It's built the engineering way: spec and evals first, then a hand-written agent loop, typed tools, memory, retrieval (RAG), image and PDF input, tracing and an HTTP API. There's no framework, so every line is readable.

| Part | Topic | Code |
|---|---|---|
| 1 | Start with the problem: spec and evals before code | `spec/SPEC.md`, `evals/cases.jsonl`, `agent/evals.py` |
| 2 | The agent loop by hand: stop conditions and budgets | `agent/loop.py`, `agent/llm.py` |
| 3 | Tools that models use well | `agent/tools.py`, `agent/shop.py` |
| 4 | Memory and the context budget | `agent/memory.py` |
| 5 | Adding RAG as a tool, with citations | `agent/rag.py`, `evals/retrieval.jsonl` |
| 6 | Going multimodal: images and PDFs | `agent/media.py` |
| 7 | Shipping it: tracing, guardrails, evals in CI, API | `agent/tracing.py`, `agent/guardrails.py`, `api/main.py`, `.github/workflows/ci.yml` |

## Run it

```bash
pip install -r requirements.txt
python scripts/make_samples.py         # sample photo, large photo, invoices (one with a prompt injection)
python -m pytest -q                    # 24 tests, offline
python scripts/run_evals.py            # 30 eval cases
python scripts/retrieval_steps.py      # Part 5 retrieval table
python scripts/experiments.py          # numbers quoted in the articles
python scripts/chat.py                 # chat in the terminal (offline model)

# with a real model
export ANTHROPIC_API_KEY=...
python scripts/chat.py --model anthropic:claude-sonnet-5-5
python scripts/run_evals.py --model anthropic:claude-sonnet-5-5
# any OpenAI-compatible endpoint: --model openai:<model>  or  --model compat:<model>@http://localhost:11434/v1

uvicorn api.main:app --port 8000       # HTTP API
```

## The offline model, honestly

`ScriptedModel` is a deterministic stand-in for an LLM. It follows keyword rules, so the loop, tools, memory, retrieval and evals can be tested in CI for free. It is **not** a measure of model quality, and its 30/30 eval score only means the harness works. Run the same evals with a real model before trusting the agent; CI does this automatically if you add an `ANTHROPIC_API_KEY` repository secret. For images, the scripted model reads a caption embedded in the test PNGs, a shortcut a real vision model doesn't need.

## Results (from `results/`)

| What | Number |
|---|---|
| Eval suite, offline model | 30/30 cases, median 2 model calls per turn, max 5 |
| A model that wanders between tools | stopped by the step budget after 8 calls (instead of running on) |
| A model that repeats the same call | stopped as `loop_detected` after 3 calls |
| 40-turn conversation, input tokens sent | 569,733 without compaction → 203,541 with a 3,000-token context budget (−64%) |
| Retrieval, 20 questions | hit@3 0.90 → 0.95 → **1.00** (exact words → light stemming → plus rewriting one policy section) |
| 4000×3000 photo | resized before upload to 1270×952 = 1,564 visual tokens, inside Claude's 1,568 budget (a plain 1568-px resize would be 2,352, and Claude would shrink it again) |
| Uploads rejected before the model sees them | a shell script named `.png`, a 6 MB image, a 21-page PDF |

## Safety features

- The customer id comes from the session, never from the model, and tools only return the customer's own orders.
- **Write actions pause for the human.** `create_return` needs a confirmation the model can't give itself, and it is idempotent, so a repeat returns the same return id.
- Policy is enforced **inside the tool** (return windows, non-returnable items), not only in the prompt.
- Tool errors, timeouts and crashes come back to the model as messages, and the loop never crashes.
- Instructions hidden in uploads or tool results are flagged as data.
- Traces redact card and phone numbers.

MIT licensed.
