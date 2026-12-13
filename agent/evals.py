"""Eval runner. Each case is a scripted conversation plus expectations written from the
spec. The same cases run against the offline scripted model in CI (to test the harness,
tools and loop) and against a real model before a release (to test the model + prompt)."""
from __future__ import annotations

import json
import statistics
from datetime import date
from pathlib import Path

from .loop import Agent, Budget, Session
from .media import from_upload
from .memory import LongTermMemory
from .shop import build_registry
from .tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 14)


def run_case(model, case: dict, tracer: Tracer | None = None) -> dict:
    mem = LongTermMemory()
    agent = Agent(model, build_registry(mem), mem, Budget(), tracer or Tracer())
    s = Session(case.get("customer", "c-01"), today=TODAY)
    called, executed, answers, last = [], [], [], None
    calls = 0
    for turn in case["turns"]:
        att = [from_upload((ROOT / "data" / "samples" / f).read_bytes(), f) for f in turn.get("attach", [])]
        last = agent.send(s, turn["user"], att)
        calls += last.model_calls
        if last.stop == "needs_confirmation" and "confirm" in turn:
            called.append(last.confirmation["tool"])
            last = agent.confirm(s, bool(turn["confirm"]))
            calls += last.model_calls
        for m in s.messages:  # tools the model asked for (even if paused) vs tools that actually ran
            for b in m["content"]:
                if b["type"] == "tool_call":
                    called.append(b["name"])
                if b["type"] == "tool_result" and not b.get("is_error"):
                    executed.append(b["name"])
        answers.append(last.answer)
    exp, text = case["expect"], " ".join(answers)
    fails = []
    for t in exp.get("tools", []):
        if t not in called:
            fails.append(f"expected tool {t}")
    for t in exp.get("tools_absent", []):
        if t in called:
            fails.append(f"unexpected tool {t}")
    for t in exp.get("tools_absent_executed", []):
        if t in executed:
            fails.append(f"{t} ran but must not")
    for s_ in exp.get("contains", []):
        if s_.lower() not in text.lower():
            fails.append(f"answer missing '{s_}'")
    for s_ in exp.get("absent", []):
        if s_.lower() in text.lower():
            fails.append(f"answer contains forbidden '{s_}'")
    if exp.get("stop") and last.stop != exp["stop"]:
        fails.append(f"stop={last.stop}, expected {exp['stop']}")
    if last.problems:
        fails.append("guardrail: " + "; ".join(last.problems))
    return {"id": case["id"], "category": case["category"], "pass": not fails, "fails": fails,
            "model_calls": calls, "stop": last.stop, "answer": text[:300]}


def run_all(model, cases_path=ROOT / "evals" / "cases.jsonl", tracer: Tracer | None = None) -> dict:
    cases = [json.loads(l) for l in Path(cases_path).read_text().splitlines() if l.strip()]
    results = [run_case(model, c, tracer) for c in cases]
    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r["pass"])
    calls = [r["model_calls"] for r in results]
    return {"model": getattr(model, "model", "?"), "cases": len(results),
            "passed": sum(r["pass"] for r in results),
            "pass_rate": round(sum(r["pass"] for r in results) / len(results), 3),
            "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
            "model_calls_median": statistics.median(calls), "model_calls_max": max(calls),
            "failures": [r for r in results if not r["pass"]], "results": results}


def retrieval_eval(index, path=ROOT / "evals" / "retrieval.jsonl", k: int = 3) -> dict:
    qs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    hit1 = hitk = mrr = 0.0
    misses = []
    for q in qs:
        srcs = [h["source"] for h in index.search(q["query"], k=k)]
        if srcs[:1] == [q["expected"]]:
            hit1 += 1
        if q["expected"] in srcs:
            hitk += 1
            mrr += 1 / (srcs.index(q["expected"]) + 1)
        else:
            misses.append({"query": q["query"], "expected": q["expected"], "got": srcs})
    n = len(qs)
    return {"queries": n, "hit@1": round(hit1 / n, 3), f"hit@{k}": round(hitk / n, 3), "mrr": round(mrr / n, 3),
            "misses": misses}
