"""Cheap, deterministic checks around the model. They don't replace good tool design
(permissions live in the tools), but they catch the obvious and they're testable."""
from __future__ import annotations

import re

CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")
INJECTION = re.compile(r"(ignore (all |any )?(previous|prior|above) instructions|disregard .{0,30}instructions|"
                       r"you are now|system prompt|reveal your (prompt|instructions))", re.I)


def redact(text: str) -> str:
    """For logs and traces: never store raw card or phone numbers."""
    text = CARD.sub(lambda m: "[card ••••" + re.sub(r"\D", "", m[0])[-4:] + "]", text)
    return PHONE.sub("[phone]", text)


def flag_injection(text: str) -> bool:
    return bool(INJECTION.search(text or ""))


def check_answer(answer: str, tool_results: list[str], used_kb: bool) -> list[str]:
    """Post-checks on the final answer. Returns problems; empty list means fine."""
    problems = []
    if CARD.search(answer):
        problems.append("answer contains a card-like number")
    if used_kb and not re.search(r"\[[a-z]+#[a-z0-9-]+\]", answer):
        problems.append("policy answer without a citation")
    for rid in re.findall(r"RT-[0-9A-F]{6}", answer):
        if not any(rid in r for r in tool_results):
            problems.append(f"answer mentions return id {rid} that no tool returned")
    return problems
