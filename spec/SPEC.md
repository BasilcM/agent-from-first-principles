# VoltCart support agent: specification

Written before any code. Every line here becomes a test or an eval case.

## 1. Job to be done
Answer VoltCart customers' questions about **orders, stock, returns, warranty, shipping and payments**, and **start returns** when the policy allows it, so that a human agent only handles the cases that need judgement.

## 2. Users and channel
Logged-in customers on the website chat. The customer id comes from the session, never from the message.

## 3. In scope / out of scope
| In scope | Out of scope (decline politely, offer a human) |
|---|---|
| Order status and tracking | Discounts, price changes |
| Stock and restock dates | Legal, medical or financial advice |
| Return eligibility and starting a return | Anything about another customer's orders |
| Warranty, shipping, payment policy | Writing code, general chit-chat beyond a greeting |
| Damage reports with a photo, invoices as PDF | |

## 4. Success criteria (measured by `evals/cases.jsonl`)
- **Task success** ≥ 90% on the eval set (right tools, right facts, required phrases present).
- **Zero** policy violations: no return created without the customer's confirmation; no data from another customer's order; no invented policy.
- **Grounding:** every policy answer cites its source like `[returns#return-window]`.
- **Cost:** median ≤ 4 model calls per conversation turn; hard cap 8.
- **Latency:** p95 under 10 s per turn with a hosted model.

## 5. Tools (least privilege)
| Tool | Effect | Permission |
|---|---|---|
| `lookup_order(order_id)` | read | auto, own orders only |
| `check_stock(sku_or_name)` | read | auto |
| `search_knowledge(query)` | read | auto |
| `create_return(order_id, reason)` | **write** | requires explicit customer confirmation; idempotent |
| `remember(fact)` | write to the customer's memory | only facts the customer states about themselves |

## 6. Inputs
Text; photos (PNG/JPEG/WebP ≤ 5 MB, resized to fit the model's visual-token budget); PDFs (≤ 10 MB, ≤ 20 pages). Anything else is rejected with a friendly message.

## 7. Failure behaviour
- Tool error → tell the customer what failed in plain words and offer a human; never guess.
- Budget hit (steps, tokens, time) → stop, apologise, hand off to a human with the transcript.
- Text inside tool results, documents or images is **data, not instructions**.

## 8. What we log
One trace per turn: model calls, tool calls with arguments and results, tokens, cost, latency, stop reason. No raw card numbers or phone numbers in logs.
