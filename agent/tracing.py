"""One JSON line per event, one trace id per turn. Enough to answer 'what did the agent do,
what did it cost, and why did it stop?' without any vendor tooling. Ship the file to
whatever you use (Langfuse, Phoenix, OpenTelemetry, a database)."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

from .guardrails import redact

# USD per 1M tokens. Placeholders: set your own from your provider's price page.
PRICES = {"scripted-v1": (0.0, 0.0)}


def cost_usd(model: str, inp: int, out: int) -> float:
    pin, pout = PRICES.get(model, (float(os.environ.get("PRICE_IN", 0)), float(os.environ.get("PRICE_OUT", 0))))
    return (inp * pin + out * pout) / 1_000_000


class Tracer:
    def __init__(self, path: str | None = None):
        self.path = path
        self._lock = threading.Lock()
        self.events: list[dict] = []

    def start(self) -> str:
        return uuid.uuid4().hex[:12]

    def log(self, trace_id: str, kind: str, **data) -> None:
        e = {"ts": round(time.time(), 3), "trace": trace_id, "kind": kind,
             **{k: (redact(v) if isinstance(v, str) else v) for k, v in data.items()}}
        with self._lock:
            self.events.append(e)
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(e, default=str) + "\n")
