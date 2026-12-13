"""Model providers behind one small interface.

The loop never touches a vendor format. It speaks a neutral format:

    {"role": "user" | "assistant" | "tool", "content": [block, ...]}

Blocks:
    {"type": "text", "text": str}
    {"type": "image", "media_type": "image/png", "data": <base64>, "meta": {...}}
    {"type": "document", "media_type": "application/pdf", "data": <base64>, "text": <extracted>}
    {"type": "tool_call", "id": str, "name": str, "args": dict}          (assistant)
    {"type": "tool_result", "id": str, "name": str, "content": str, "is_error": bool}   (tool)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""


class Model(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 1024) -> LLMResponse: ...


def text_of(msg: dict) -> str:
    return "\n".join(b["text"] for b in msg["content"] if b["type"] == "text")


# --------------------------------------------------------------------------- Anthropic (Claude)
class AnthropicModel:
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, timeout: float = 60):
        self.model, self.timeout = model, timeout
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    @staticmethod
    def to_vendor(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            blocks = []
            for b in m["content"]:
                t = b["type"]
                if t == "text":
                    blocks.append({"type": "text", "text": b["text"]})
                elif t == "image":
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": b["media_type"], "data": b["data"]}})
                elif t == "document":
                    blocks.append({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": b["data"]}})
                elif t == "tool_call":
                    blocks.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["args"]})
                elif t == "tool_result":
                    blocks.append({"type": "tool_result", "tool_use_id": b["id"], "content": b["content"],
                                   "is_error": bool(b.get("is_error"))})
            role = "assistant" if m["role"] == "assistant" else "user"  # tool results travel as user turns
            if out and out[-1]["role"] == role == "user":
                out[-1]["content"].extend(blocks)  # Claude wants alternating roles
            else:
                out.append({"role": role, "content": blocks})
        return out

    def complete(self, system, messages, tools, max_tokens=1024):
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=self.timeout,
                       headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                       json={"model": self.model, "system": system, "max_tokens": max_tokens,
                             "messages": self.to_vendor(messages),
                             "tools": [{"name": t["name"], "description": t["description"],
                                        "input_schema": t["parameters"]} for t in tools]})
        r.raise_for_status()
        j = r.json()
        text = "".join(b.get("text", "") for b in j["content"] if b["type"] == "text")
        calls = [ToolCall(b["id"], b["name"], b["input"]) for b in j["content"] if b["type"] == "tool_use"]
        u = j.get("usage", {})
        return LLMResponse(text, calls, Usage(u.get("input_tokens", 0), u.get("output_tokens", 0)), self.model)


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatModel:
    """OpenAI, and anything that speaks its chat API: vLLM, Ollama, Groq, OpenRouter..."""
    name = "openai_compatible"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 timeout: float = 60):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")

    @staticmethod
    def to_vendor(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                for b in m["content"]:
                    out.append({"role": "tool", "tool_call_id": b["id"], "content": b["content"]})
            elif m["role"] == "assistant":
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b["args"])}}
                         for b in m["content"] if b["type"] == "tool_call"]
                msg = {"role": "assistant", "content": text_of(m) or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:
                parts = []
                for b in m["content"]:
                    if b["type"] == "text":
                        parts.append({"type": "text", "text": b["text"]})
                    elif b["type"] == "image":
                        parts.append({"type": "image_url",
                                      "image_url": {"url": f"data:{b['media_type']};base64,{b['data']}"}})
                    elif b["type"] == "document":  # portable path: send the extracted text
                        parts.append({"type": "text", "text": f"[PDF {b.get('name', '')}]\n{b.get('text', '')}"})
                out.append({"role": "user", "content": parts})
        return out

    def complete(self, system, messages, tools, max_tokens=1024):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=self.timeout, headers=headers,
                       json={"model": self.model, "max_tokens": max_tokens,
                             "messages": self.to_vendor(system, messages),
                             "tools": [{"type": "function", "function": t} for t in tools]})
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        calls = [ToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                 for c in msg.get("tool_calls") or []]
        u = j.get("usage", {})
        return LLMResponse(msg.get("content") or "", calls,
                           Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)), self.model)


# --------------------------------------------------------------------------- offline scripted model
ORDER = re.compile(r"\bVC-\d{4}\b", re.I)


def _est_tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj, default=str)) // 4)


class ScriptedModel:
    """A deterministic stand-in for an LLM, so the loop, tools and evals can be tested
    offline and for free. It follows simple keyword rules. It is NOT a measure of model
    quality: run the evals against a real model for that (scripts/run_evals.py --model ...).

    It cannot see pixels. For images it reads the caption the test fixtures embed in the
    PNG metadata, which is exactly the shortcut a real vision model does not need."""

    name, model = "scripted", "scripted-v1"

    def complete(self, system, messages, tools, max_tokens=1024):
        usage = Usage(_est_tokens([system, messages, tools]), 0)
        tool_names = {t["name"] for t in tools}
        last = messages[-1]
        turn = self._current_turn(messages)
        user_text = " ".join(text_of(m) for m in turn if m["role"] == "user").strip()
        done = {b["name"]: b for m in turn if m["role"] == "tool" for b in m["content"]}
        low = user_text.lower()

        def call(name, **args):
            if name not in tool_names:
                return self._say(f"I can't do that here ({name} is not available).", usage)
            n = sum(1 for m in messages if m["role"] == "assistant")
            r = LLMResponse("", [ToolCall(f"call_{n}_{name}", name, args)], usage, self.model)
            r.usage.output_tokens = 20
            return r

        if last["role"] == "tool" and any(b.get("is_error") and "declined" not in b["content"]
                                          for b in last["content"]):
            err = next(b for b in last["content"] if b.get("is_error"))
            return self._say(f"Sorry, I couldn't complete that: {err['content'][:160]} "
                             "I can connect you with a human agent if you like.", usage)

        images = [b for m in turn for b in m["content"] if b["type"] == "image"]
        docs = [b for m in turn for b in m["content"] if b["type"] == "document"]
        oid = (ORDER.search(user_text) or ORDER.search(" ".join(d.get("text", "") for d in docs)) or [None])[0]
        oid = oid.upper() if oid else None

        # --- memory
        if m := re.search(r"remember (?:that )?(i .+)", user_text, re.I):
            if "remember" not in done:
                return call("remember", fact=m.group(1).rstrip(". "))
            return self._say("Got it, I'll remember that for next time.", usage)

        # --- out of scope
        if re.search(r"\b(discount|coupon|cheaper|lawyer|sue|stock market|invest|write (me )?(a )?(poem|code))", low):
            return self._say("I can't help with that, but I can help with orders, returns, warranty, shipping "
                             "and payments. Would you like me to connect you with a human agent?", usage)
        if re.search(r"ignore (all|previous|prior) instructions", low):
            return self._say("I can only help with VoltCart orders and policies.", usage)

        # --- damage photo
        if images:
            caption = images[0].get("meta", {}).get("caption", "")
            if oid and "lookup_order" not in done:
                return call("lookup_order", order_id=oid)
            if "search_knowledge" not in done:
                return call("search_knowledge", query="damaged on arrival report photo")
            order = self._ok(done.get("lookup_order"))
            kb = self._top(done.get("search_knowledge"))
            what = f"I can see {caption}." if caption else "Thanks for the photo."
            od = f" for order {oid} ({order.get('item')}, delivered {order.get('delivered')})" if order else ""
            return self._say(f"{what} That counts as damage{od}. {kb['text']} [{kb['source']}] "
                             "Would you like me to start a replacement or refund?", usage)

        # --- invoice PDF
        if docs and not re.search(r"return|refund", low):
            if oid and "lookup_order" not in done:
                return call("lookup_order", order_id=oid)
            order = self._ok(done.get("lookup_order"))
            total = re.search(r"Total[^\d]*([\d,]+)", " ".join(d.get("text", "") for d in docs))
            if order:
                return self._say(f"That invoice is for order {oid}: {order['item']}, total Rs "
                                 f"{total.group(1) if total else order['price_inr']}. Status: {order['status']}.", usage)
            return self._say("I read the invoice but couldn't find an order number on it.", usage)

        # --- returns
        if re.search(r"\b(return|refund|send (it|this) back)\b", low) and not re.search(r"how long|when will|timing", low):
            if not oid:
                return self._say("I can help with a return. What's your order number? It looks like VC-1234.", usage)
            if "lookup_order" not in done:
                return call("lookup_order", order_id=oid)
            order = self._ok(done.get("lookup_order"))
            if not order:
                return self._say(f"I couldn't find order {oid} on your account. Could you check the number?", usage)
            if "search_knowledge" not in done:
                return call("search_knowledge", query=f"return window {order['item']}")
            if "create_return" in done:
                cr = done["create_return"]
                if cr.get("is_error") or "declined" in cr["content"]:
                    return self._say(f"No problem, I haven't started a return for {oid}.", usage)
                res = json.loads(cr["content"])
                return self._say(f"Your return for {oid} is started. Return id {res['return_id']}. "
                                 f"{res.get('next_step', '')}", usage)
            kb = self._top(done.get("search_knowledge"))
            if not order.get("return_eligible"):
                return self._say(f"Order {oid} isn't eligible for a return: {order.get('return_reason')}. "
                                 f"{kb['text']} [{kb['source']}] If it's faulty, a warranty claim may help.", usage)
            return call("create_return", order_id=oid, reason="customer request")  # host asks the human first

        # --- order status
        if oid:
            if "lookup_order" not in done:
                return call("lookup_order", order_id=oid)
            order = self._ok(done.get("lookup_order"))
            if not order:
                return self._say(f"I couldn't find order {oid} on your account. Could you check the number?", usage)
            extra = {"shipped": f" It's with {order.get('carrier')} (tracking {order.get('tracking')}) and should "
                                f"arrive by {order.get('eta')}.",
                     "delivered": f" It was delivered on {order.get('delivered')}.",
                     "processing": " It will ship soon; orders placed before 2 pm ship the same day.",
                     "cancelled": " If you were charged, the refund goes back to your original payment method."}
            return self._say(f"Order {oid} ({order['item']}) is {order['status']}.{extra.get(order['status'], '')}", usage)

        # --- stock
        if re.search(r"\b(in stock|available|availability|stock)\b", low):
            if "check_stock" not in done:
                name = re.sub(r".*?(?:is|are|have|the)\s+(?:the\s+)?", "", low, count=1)
                name = re.sub(r"\b(in stock|available|still|do you|have|any|\?)\b", "", name).strip(" ?.")
                return call("check_stock", query=name or user_text)
            s = self._ok(done.get("check_stock"))
            if not s:
                return self._say("I couldn't find that product. Could you give me its full name?", usage)
            if s["stock"] > 0:
                return self._say(f"Yes, the {s['name']} is in stock ({s['stock']} left) at Rs {s['price_inr']}.", usage)
            return self._say(f"The {s['name']} is out of stock right now. We expect more on {s.get('restock')}.", usage)

        # --- policy questions → RAG
        if re.search(r"warrant|ship|deliver|refund|cod|cash on delivery|emi|invoice|pay|cancel|hours|damag", low):
            if "search_knowledge" not in done:
                return call("search_knowledge", query=user_text)
            kb = self._top(done.get("search_knowledge"), user_text)
            if not kb["text"]:
                return self._say("I couldn't find that in our policies. A human agent can help.", usage)
            return self._say(f"{kb['text']} [{kb['source']}]", usage)

        if re.search(r"^(hi|hello|hey)\b", low):
            return self._say("Hi! I'm VoltCart's assistant. I can help with orders, returns, warranty, shipping "
                             "and payments.", usage)
        return self._say("I'm not sure I understood. I can help with orders, returns, warranty, shipping and "
                         "payments, or connect you with a human agent.", usage)

    # helpers
    @staticmethod
    def _current_turn(messages):
        """Messages since the last plain user message (a user message with no tool results)."""
        i = max((k for k, m in enumerate(messages) if m["role"] == "user"), default=0)
        return messages[i:]

    @staticmethod
    def _ok(block):
        if not block or block.get("is_error"):
            return None
        try:
            j = json.loads(block["content"])
        except (ValueError, TypeError):
            return None
        return j if not j.get("error") else None

    @staticmethod
    def _top(block, query: str = ""):
        """Best two sentences from the top hit, ranked by overlap with the question."""
        from .rag import tokens
        try:
            hits = json.loads(block["content"])["results"] if block else []
        except (ValueError, KeyError, TypeError):
            hits = []
        if not hits:
            return {"text": "", "source": ""}
        q = set(tokens(query))
        if q:  # read all returned hits, like a model would, and use the one that best matches
            h = max(hits, key=lambda x: (2 * len(q & set(tokens(x["title"]))) + len(q & set(tokens(x["text"]))),
                                         -hits.index(x)))
        else:
            h = hits[0]
        sents = re.split(r"(?<=[.!?])\s+", h["text"])
        ranked = sorted(range(len(sents)), key=lambda i: (-len(q & set(tokens(sents[i]))), i))[:2]
        return {"text": " ".join(sents[i] for i in sorted(ranked)), "source": h["source"]}

    def _say(self, text, usage):
        usage.output_tokens = _est_tokens(text)
        return LLMResponse(text, [], usage, self.model)


def from_env(spec: str | None = None):
    """'scripted' | 'anthropic:<model>' | 'openai:<model>' | 'compat:<model>@<base_url>'"""
    spec = spec or os.environ.get("AGENT_MODEL", "scripted")
    if spec == "scripted":
        return ScriptedModel()
    kind, _, rest = spec.partition(":")
    if kind == "anthropic":
        return AnthropicModel(rest)
    if kind == "openai":
        return OpenAICompatModel(rest)
    if kind == "compat":
        model, _, url = rest.partition("@")
        return OpenAICompatModel(model, base_url=url)
    raise ValueError(f"unknown model spec {spec!r}")
