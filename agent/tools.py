"""Typed tools: the schema the model sees is generated from the same Pydantic model that
validates the call, so the two can never drift apart.

Each tool declares:
  * an input model (types, enums, lengths, patterns -> JSON Schema for the model),
  * a permission: "auto" (just run), "confirm" (needs the user's yes), "deny",
  * whether it is idempotent (safe to retry) and its timeout.

Errors never crash the loop. They come back to the model as a tool_result with
is_error=True and a message written for the model to act on.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

Permission = Literal["auto", "confirm", "deny"]


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[..., Any]
    permission: Permission = "auto"
    idempotent: bool = True
    timeout_s: float = 10.0
    retries: int = 1

    def schema(self) -> dict:
        s = self.input_model.model_json_schema()
        s.pop("title", None)
        for p in s.get("properties", {}).values():
            p.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": s}


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    ms: int = 0
    attempts: int = 1
    note: str = ""


@dataclass
class Registry:
    tools: dict[str, Tool] = field(default_factory=dict)
    _done: dict[str, str] = field(default_factory=dict)  # idempotency cache for write tools

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values() if t.permission != "deny"]

    def run(self, name: str, args: dict, ctx: dict) -> ToolOutcome:
        t0 = time.perf_counter()
        tool = self.tools.get(name)
        if tool is None or tool.permission == "deny":
            return ToolOutcome(f"Unknown tool '{name}'. Available: {', '.join(self.tools)}.", True)
        try:
            parsed = tool.input_model.model_validate(args)
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'input'}: {x['msg']}" for x in e.errors()[:4])
            return ToolOutcome(f"Validation error, fix the arguments and try again: {msgs}", True)

        # Defence in depth: the loop pauses for the human before a "confirm" tool runs, and only
        # marks that exact call id as confirmed. The model can't confirm its own action.
        if tool.permission == "confirm" and ctx.get("confirmed_call") != ctx.get("call_id"):
            return ToolOutcome("Not allowed yet: this action needs the customer's explicit confirmation. "
                               "Ask them to confirm first.", True, note="blocked_unconfirmed")

        key = None
        if not tool.idempotent:  # the same write twice returns the first result instead of doing it again
            key = hashlib.sha256(f"{ctx.get('customer')}|{name}|{json.dumps(parsed.model_dump(), sort_keys=True)}"
                                 .encode()).hexdigest()
            if key in self._done:
                return ToolOutcome(self._done[key], note="idempotent_replay")

        attempts = 1 + (tool.retries if tool.idempotent else 0)  # never auto-retry a write
        last_err = ""
        for a in range(1, attempts + 1):
            ex = cf.ThreadPoolExecutor(1)
            fut = ex.submit(tool.fn, parsed, ctx)
            try:
                result = fut.result(timeout=tool.timeout_s)
                content = result if isinstance(result, str) else json.dumps(result, default=str)
                if key:
                    self._done[key] = content
                return ToolOutcome(content, ms=int((time.perf_counter() - t0) * 1000), attempts=a)
            except cf.TimeoutError:
                last_err = f"timed out after {tool.timeout_s:g}s"
            except Exception as e:  # tool bugs become messages, not crashes
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
            finally:
                ex.shutdown(wait=False, cancel_futures=True)  # don't block the loop on a stuck tool
            time.sleep(min(0.2 * a, 1))
        return ToolOutcome(f"Tool '{name}' failed ({last_err}). Don't guess the result; tell the customer and "
                           "offer a human agent.", True, int((time.perf_counter() - t0) * 1000), attempts)
