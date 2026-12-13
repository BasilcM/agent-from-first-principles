"""Numbers quoted in the articles. Offline and deterministic: python scripts/experiments.py"""
import io, json, sys, time
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from pydantic import BaseModel
from agent.llm import LLMResponse, ScriptedModel, ToolCall, Usage
from agent.loop import Agent, Budget, Session
from agent.media import from_upload, MediaError
from agent.memory import LongTermMemory, estimate_tokens
from agent.shop import build_registry
from agent.tools import Registry, Tool
from agent.tracing import Tracer

OUT = Path("results"); OUT.mkdir(exist_ok=True)
S = Path("data/samples"); TODAY = date(2026, 12, 14)
res = {}

# ---- Part 2: what the stop conditions catch
class Wander:
    model = name = "wander"; n = 0
    def complete(self, system, messages, tools, max_tokens=1024):
        self.n += 1
        return LLMResponse("", [ToolCall(f"c{self.n}", "lookup_order", {"order_id": f"VC-{1000 + self.n}"})],
                           Usage(1500 + 400 * self.n, 30), "wander")
class Repeat(Wander):
    def complete(self, system, messages, tools, max_tokens=1024):
        self.n += 1
        return LLMResponse("", [ToolCall(f"c{self.n}", "check_stock", {"query": "charger"})], Usage(1500, 30), "repeat")
loop = {}
for name, model, budget in [("no_budget_wandering_model_capped_at_50_for_demo", Wander(), Budget(max_model_calls=50, max_tool_calls=50, max_tokens=10**9, max_cost_usd=10**9)),
                            ("wandering_model_default_budget", Wander(), Budget()),
                            ("repeating_model_default_budget", Repeat(), Budget())]:
    a = Agent(model, build_registry(), budget=budget); s = Session("c-01", today=TODAY)
    r = a.send(s, "hi")
    loop[name] = {"stop": r.stop, "model_calls": r.model_calls, "tool_calls": len(r.tool_calls),
                  "tokens_in": r.tokens_in}
res["loop_safety"] = loop

# ---- Part 3: tool failures the registry turns into messages
class X(BaseModel):
    x: int
reg = Registry()
reg.add(Tool("slow", "", X, lambda a, c: time.sleep(5), timeout_s=0.5, retries=0))
t0 = time.perf_counter(); o = reg.run("slow", {"x": 1}, {}); slow_ms = int((time.perf_counter() - t0) * 1000)
shop = build_registry()
ctx = {"customer": "c-01", "today": TODAY, "call_id": "a"}
res["tools"] = {
    "bad_args": shop.run("lookup_order", {"order_id": "order 1002"}, ctx).content,
    "unknown_tool": shop.run("refund_everything", {}, ctx).content[:80],
    "unconfirmed_write": shop.run("create_return", {"order_id": "VC-1007", "reason": "changed mind"}, ctx).content,
    "slow_tool": {"message": o.content, "returned_after_ms": slow_ms},
    "other_customers_order": json.loads(shop.run("lookup_order", {"order_id": "VC-1003"}, ctx).content),
}
ctx2 = dict(ctx, call_id="b", confirmed_call="b")
first = shop.run("create_return", {"order_id": "VC-1007", "reason": "changed mind"}, ctx2)
again = shop.run("create_return", {"order_id": "VC-1007", "reason": "changed mind"}, dict(ctx2, call_id="c", confirmed_call="c"))
res["tools"]["idempotency"] = {"first": json.loads(first.content)["return_id"], "second": json.loads(again.content)["return_id"],
                               "second_note": again.note}
res["tools"]["schema_example"] = shop.tools["lookup_order"].schema()

# ---- Part 4: context growth with and without compaction over a 40-turn chat
qs = ["Where is VC-1002?", "Is the 65W charger in stock?", "How long is the monitor warranty?",
      "Do you offer EMI?", "Can I pay cash on delivery?", "What are your support hours?",
      "Is shipping free?", "Can I return VC-1001?"]
mem_res = {}
for label, ctx_budget in [("no_compaction", 10**9), ("compaction_at_3000_tokens", 3000)]:
    a = Agent(ScriptedModel(), build_registry(), budget=Budget(context_tokens=ctx_budget)); s = Session("c-01", today=TODAY)
    sizes, total_in = [], 0
    for i in range(40):
        r = a.send(s, qs[i % len(qs)]); total_in += r.tokens_in; sizes.append(estimate_tokens(s.messages))
    mem_res[label] = {"transcript_tokens_after_turn": [sizes[i] for i in (0, 9, 19, 29, 39)], "per_turn": sizes,
                      "total_input_tokens_40_turns": total_in}
m = LongTermMemory()
a = Agent(ScriptedModel(), build_registry(m), m)
a.send(Session("c-01", today=TODAY), "Please remember that I prefer UPI refunds")
mem_res["long_term_next_session_system_prompt_tail"] = a.system(Session("c-01", today=TODAY)).splitlines()[-2:]
res["memory"] = mem_res

# ---- Part 6: what media handling does
big = (S / "damaged_box.png").read_bytes(); b = from_upload(big, "damaged_box.png")
im = Image.open(io.BytesIO(big))
from agent.media import visual_tokens
rejects = {}
for name, data in [("not_really.png (a shell script)", (S / "not_really.png").read_bytes()),
                   ("6 MB image", b"\x89PNG\r\n\x1a\n" + b"0" * 6_000_000),
                   ("21-page PDF", None)]:
    if data is None:
        from reportlab.pdfgen import canvas
        buf = io.BytesIO(); c = canvas.Canvas(buf)
        for p in range(21):
            c.drawString(50, 800, f"page {p}"); c.showPage()
        c.save(); data = buf.getvalue()
    try:
        from_upload(data, name); rejects[name] = "accepted"
    except MediaError as e:
        rejects[name] = f"rejected: {e}"
pdf = from_upload((S / "invoice_VC-1007.pdf").read_bytes(), "invoice.pdf")
import base64
res["media"] = {"large_photo": {"original_px": list(im.size), "original_bytes": len(big),
                                "sent_px": b["meta"]["resized_to"], "sent_bytes": len(base64.b64decode(b["data"])),
                                "visual_tokens_as_sent": b["meta"]["visual_tokens"],
                                "naive_resize_to_1568_edge_tokens": visual_tokens(1568, 1176),
                                "note": "Claude would shrink anything over its 1568-token budget itself"},
                "rejected": rejects, "pdf_text_extracted": pdf["text"][:160]}

# ---- Part 7: a trace of one real turn
tr = Tracer(str(OUT / "trace_example.jsonl")); (OUT / "trace_example.jsonl").write_text("")
a = Agent(ScriptedModel(), build_registry(), tracer=tr); s = Session("c-01", today=TODAY)
a.send(s, "I want to return VC-1007, my card 4111 1111 1111 1234 was charged"); a.confirm(s, True)
res["trace_events"] = [e["kind"] for e in tr.events]

(OUT / "experiments.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=2, default=str)[:4000])
