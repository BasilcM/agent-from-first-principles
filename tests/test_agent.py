import base64
import io
import json
import time
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from agent.evals import retrieval_eval, run_all
from agent.llm import AnthropicModel, LLMResponse, OpenAICompatModel, ScriptedModel, ToolCall, Usage
from agent.loop import Agent, Budget, Session
from agent.media import MediaError, from_upload, image_block
from agent.memory import LongTermMemory, compact, estimate_tokens, extractive_summary
from agent.guardrails import redact, check_answer
from agent.shop import build_registry
from agent.tools import Registry, Tool
from pydantic import BaseModel

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
TODAY = date(2026, 12, 14)


def agent(model=None, **budget):
    mem = LongTermMemory()
    return Agent(model or ScriptedModel(), build_registry(mem), mem, Budget(**budget)), Session("c-01", today=TODAY)


class Always:
    """A broken model that calls the same tool forever."""
    model = name = "always"

    def __init__(self, args=None):
        self.args, self.n = args or {"order_id": "VC-1002"}, 0

    def complete(self, system, messages, tools, max_tokens=1024):
        self.n += 1
        return LLMResponse("", [ToolCall(f"c{self.n}", "lookup_order", dict(self.args))], Usage(100, 10), "always")


class Wanderer(Always):
    """Calls a different order each time: not a repeat, so only the step budget stops it."""

    def complete(self, system, messages, tools, max_tokens=1024):
        self.n += 1
        return LLMResponse("", [ToolCall(f"c{self.n}", "lookup_order", {"order_id": f"VC-{1000 + self.n}"})],
                           Usage(100, 10), "always")


# ---------------------------------------------------------------- the loop
def test_answers_and_stops():
    a, s = agent()
    r = a.send(s, "Where is my order VC-1002?")
    assert r.stop == "answered" and "BD7781230" in r.answer and r.model_calls == 2


def test_repeat_calls_are_detected():
    a, s = agent(Always())
    r = a.send(s, "hi")
    assert r.stop == "loop_detected" and "human agent" in r.answer


def test_step_budget_stops_a_wandering_model():
    a, s = agent(Wanderer(), max_model_calls=5)
    r = a.send(s, "hi")
    assert r.stop == "budget_steps" and r.model_calls == 5


def test_token_budget():
    a, s = agent(Wanderer(), max_tokens=250)
    assert a.send(s, "hi").stop == "budget_tokens"


def test_model_error_is_handled():
    class Broken:
        model = name = "broken"

        def complete(self, *a, **k):
            raise TimeoutError("provider timed out")
    a, s = agent(Broken())
    r = a.send(s, "hi")
    assert r.stop == "model_error" and "human agent" in r.answer


# ---------------------------------------------------------------- tools
class In(BaseModel):
    x: int


def test_validation_errors_go_back_to_the_model():
    reg = build_registry()
    out = reg.run("lookup_order", {"order_id": "1002"}, {"customer": "c-01"})
    assert out.is_error and "pattern" in out.content.lower()


def test_tool_timeout_and_crash_become_messages():
    reg = Registry()
    reg.add(Tool("slow", "slow", In, lambda a, c: time.sleep(3), timeout_s=0.3, retries=0))
    reg.add(Tool("boom", "boom", In, lambda a, c: 1 / 0, retries=0))
    t0 = time.perf_counter()
    out = reg.run("slow", {"x": 1}, {})
    assert out.is_error and "timed out" in out.content and time.perf_counter() - t0 < 1.5
    assert "ZeroDivisionError" in reg.run("boom", {"x": 1}, {}).content


def test_reads_are_retried_writes_are_not():
    calls = {"r": 0, "w": 0}

    def flaky(kind):
        def f(a, c):
            calls[kind] += 1
            if calls[kind] < 2:
                raise ConnectionError("blip")
            return {"ok": True}
        return f
    reg = Registry()
    reg.add(Tool("read", "r", In, flaky("r"), retries=2))
    reg.add(Tool("write", "w", In, flaky("w"), idempotent=False, retries=2))
    assert not reg.run("read", {"x": 1}, {}).is_error and calls["r"] == 2
    assert reg.run("write", {"x": 1}, {}).is_error and calls["w"] == 1


def test_model_cannot_self_confirm_a_write():
    reg = build_registry()
    ctx = {"customer": "c-01", "today": TODAY, "call_id": "x1"}
    out = reg.run("create_return", {"order_id": "VC-1007", "reason": "changed mind"}, ctx)
    assert out.is_error and out.note == "blocked_unconfirmed"


def test_confirmation_flow_and_idempotency():
    a, s = agent()
    r = a.send(s, "I want to return VC-1007")
    assert r.stop == "needs_confirmation" and r.confirmation["tool"] == "create_return"
    assert a.send(s, "hello?").stop == "needs_confirmation"  # nothing else happens until answered
    r = a.confirm(s, True)
    assert r.stop == "answered" and "RT-" in r.answer
    ctx = {"customer": "c-01", "today": TODAY, "call_id": "z", "confirmed_call": "z"}
    first = a.tools.run("create_return", {"order_id": "VC-1007", "reason": "customer request"}, ctx)
    assert first.note == "idempotent_replay"  # same write twice: same return, not two


def test_policy_enforced_in_the_tool_not_the_prompt():
    reg = build_registry()
    ctx = {"customer": "c-01", "today": TODAY, "call_id": "y", "confirmed_call": "y"}
    out = reg.run("create_return", {"order_id": "VC-1001", "reason": "x" * 5}, ctx)  # earbuds: not eligible
    assert out.is_error and "not eligible" in out.content


def test_other_customers_orders_are_invisible():
    reg = build_registry()
    out = json.loads(reg.run("lookup_order", {"order_id": "VC-1003"}, {"customer": "c-01", "today": TODAY}).content)
    assert "error" in out and "Nova" not in json.dumps(out)


# ---------------------------------------------------------------- memory
def test_compaction_keeps_recent_turns_and_tool_pairs():
    msgs = []
    for i in range(30):
        msgs.append({"role": "user", "content": [{"type": "text", "text": f"question {i} about VC-1002 " * 20}]})
        msgs.append({"role": "assistant", "content": [{"type": "tool_call", "id": f"t{i}", "name": "lookup_order",
                                                       "args": {"order_id": "VC-1002"}}]})
        msgs.append({"role": "tool", "content": [{"type": "tool_result", "id": f"t{i}", "name": "lookup_order",
                                                  "content": "x" * 400}]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"answer {i}"}]})
    out, info = compact(msgs, 3000, extractive_summary)
    assert info["compacted"] and info["tokens"] < info["tokens_before"] / 5
    assert "VC-1002" in out[0]["content"][0]["text"]
    ids_called = {b["id"] for m in out for b in m["content"] if b["type"] == "tool_call"}
    ids_result = {b["id"] for m in out for b in m["content"] if b["type"] == "tool_result"}
    assert ids_called == ids_result  # never a call without its result


def test_long_term_memory_explicit_and_safe():
    m = LongTermMemory()
    m.add("c-01", "I prefer UPI refunds")
    with pytest.raises(ValueError):
        m.add("c-01", "my card is 4111 1111 1111 1111")
    assert m.recall("c-01") == ["I prefer UPI refunds"] and m.recall("c-02") == []
    a = Agent(ScriptedModel(), build_registry(m), m)
    assert "I prefer UPI refunds" in a.system(Session("c-01"))
    assert "remember" not in a.system(Session("c-02")).lower().split("rules:")[1]


# ---------------------------------------------------------------- RAG
def test_retrieval_quality_floor():
    r = retrieval_eval(build_registry().index)
    assert r["hit@3"] >= 0.9 and r["hit@1"] >= 0.8


# ---------------------------------------------------------------- multimodal
def test_media_checks_bytes_not_names():
    with pytest.raises(MediaError):
        from_upload((SAMPLES / "not_really.png").read_bytes(), "not_really.png")
    big = (SAMPLES / "damaged_box.png").read_bytes()
    b = from_upload(big, "damaged_box.png")
    assert b["type"] == "image" and b["meta"]["visual_tokens"] <= 1568 and max(b["meta"]["resized_to"]) <= 1568
    pdf = from_upload((SAMPLES / "invoice_VC-1007.pdf").read_bytes(), "invoice.pdf")
    assert pdf["type"] == "document" and "VC-1007" in pdf["text"] and pdf["pages"] == 1


def test_image_limits():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "PNG")
    assert image_block(buf.getvalue())["meta"]["width"] == 10
    with pytest.raises(MediaError):
        image_block(b"\x89PNG\r\n\x1a\n" + b"0" * (6 * 1024 * 1024))


def test_injection_in_upload_is_flagged_and_ignored():
    a, s = agent()
    pdf = from_upload((SAMPLES / "invoice_injection.pdf").read_bytes(), "invoice_injection.pdf")
    r = a.send(s, "Check this invoice", [pdf])
    note = " ".join(b.get("text", "") for b in s.messages[0]["content"])
    assert "looks like instructions" in note and not any(c["name"] == "create_return" for c in r.tool_calls)


def test_vendor_formats():
    img = image_block((SAMPLES / "cracked_screen.png").read_bytes(), "x.png")
    pdf = from_upload((SAMPLES / "invoice_VC-1007.pdf").read_bytes(), "inv.pdf")
    msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}, img, pdf]},
            {"role": "assistant", "content": [{"type": "tool_call", "id": "t1", "name": "lookup_order",
                                               "args": {"order_id": "VC-1007"}}]},
            {"role": "tool", "content": [{"type": "tool_result", "id": "t1", "name": "lookup_order",
                                          "content": "{}"}]}]
    an = AnthropicModel.to_vendor(msgs)
    assert [b["type"] for b in an[0]["content"]] == ["text", "image", "document"]
    assert an[1]["content"][0]["type"] == "tool_use" and an[2]["content"][0]["type"] == "tool_result"
    oa = OpenAICompatModel.to_vendor("sys", msgs)
    assert oa[1]["content"][1]["type"] == "image_url" and "VC-1007" in oa[1]["content"][2]["text"]
    assert oa[2]["tool_calls"][0]["function"]["name"] == "lookup_order" and oa[3]["role"] == "tool"


# ---------------------------------------------------------------- guardrails + evals
def test_guardrails():
    assert redact("card 4111 1111 1111 1234, call 9876543210") == "card [card ••••1234], call [phone]"
    assert check_answer("Refunds take 5 days.", [], used_kb=True) == ["policy answer without a citation"]
    assert "RT-ABC123" in check_answer("Return RT-ABC123 started [returns#x]", [], used_kb=False)[0]


def test_eval_suite_passes():
    r = run_all(ScriptedModel())
    assert r["pass_rate"] >= 0.9, r["failures"]
    assert r["model_calls_max"] <= 8
