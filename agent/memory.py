"""Two kinds of memory, kept deliberately separate.

1. Working memory: the conversation itself. It grows every turn, so it has a token budget.
   When the transcript passes the budget, older turns are folded into a short summary and
   the recent turns are kept verbatim. Tool calls and their results are never split apart.
2. Long-term memory: facts a customer explicitly asked us to remember, stored per customer
   and shown to the model at the start of each conversation. Nothing is saved silently.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def estimate_tokens(messages: list[dict]) -> int:
    """~4 characters per token for English text; images and PDFs counted by a flat estimate."""
    n = 0
    for m in messages:
        for b in m["content"]:
            if b["type"] == "image":
                n += 1600
            elif b["type"] == "document":
                n += 1500 * max(1, b.get("pages", 1))
            else:
                n += len(json.dumps(b, default=str)) // 4
    return n


class LongTermMemory:
    def __init__(self, path: str | None = None, max_facts: int = 20):
        self.path, self.max = path, max_facts
        self._lock = threading.Lock()
        self.data: dict[str, list[str]] = {}
        if path and Path(path).exists():
            self.data = json.loads(Path(path).read_text())

    def add(self, customer: str, fact: str) -> None:
        if CARD.search(fact):
            raise ValueError("refusing to store something that looks like a card number")
        with self._lock:
            facts = self.data.setdefault(customer, [])
            if fact not in facts:
                facts.append(fact)
                del facts[:-self.max]
            if self.path:
                Path(self.path).write_text(json.dumps(self.data, indent=2))

    def recall(self, customer: str) -> list[str]:
        return list(self.data.get(customer, []))

    def forget(self, customer: str) -> None:
        with self._lock:
            self.data.pop(customer, None)
            if self.path:
                Path(self.path).write_text(json.dumps(self.data, indent=2))


def _boundaries(messages: list[dict]) -> list[int]:
    """Indexes where a new user turn starts: the only safe places to cut."""
    return [i for i, m in enumerate(messages)
            if m["role"] == "user" and not any(b["type"] == "tool_result" for b in m["content"])]


def compact(messages: list[dict], budget_tokens: int, summarize, keep_last_turns: int = 2) -> tuple[list[dict], dict]:
    """Return (messages_to_send, info). If over budget, replace the oldest turns with a summary."""
    before = estimate_tokens(messages)
    if before <= budget_tokens:
        return messages, {"compacted": False, "tokens": before}
    starts = _boundaries(messages)
    if len(starts) <= keep_last_turns:
        return messages, {"compacted": False, "tokens": before, "note": "over budget but nothing safe to fold"}
    cut = starts[-keep_last_turns]
    old, recent = messages[:cut], messages[cut:]
    summary = summarize(old)
    folded = [{"role": "user", "content": [{"type": "text", "text":
               f"[Summary of earlier conversation, for context only]\n{summary}"}]}]
    out = folded + recent
    return out, {"compacted": True, "tokens_before": before, "tokens": estimate_tokens(out),
                 "turns_folded": len([s for s in starts if s < cut])}


def extractive_summary(messages: list[dict]) -> str:
    """Model-free summary: order ids, decisions and the last assistant reply of each turn.
    Use the model itself for richer summaries; this one is deterministic and cheap."""
    lines, ids = [], set()
    for m in messages:
        for b in m["content"]:
            txt = b.get("text") or b.get("content") or ""
            ids.update(re.findall(r"VC-\d{4}|RT-[0-9A-F]{6}", str(txt)))
            if m["role"] == "assistant" and b["type"] == "text" and b["text"]:
                lines.append("- assistant: " + b["text"][:160])
            if m["role"] == "user" and b["type"] == "text":
                lines.append("- customer: " + b["text"][:120])
    head = f"Referenced: {', '.join(sorted(ids))}\n" if ids else ""
    return head + "\n".join(lines[-8:])
