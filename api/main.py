"""HTTP API for the agent.

    POST /v1/sessions                       -> {"session_id"}
    POST /v1/sessions/{id}/messages         text + optional files (multipart)
    POST /v1/sessions/{id}/confirm          {"approve": true|false}
    GET  /v1/sessions/{id}/trace            this session's trace events

The customer id comes from your auth layer (here: the X-Customer header, for the demo).
Sessions live in memory; for several replicas, keep them in Redis (see the
"AI Agents, From Vibe Code to Production" series)."""
from __future__ import annotations

import os
import secrets
from datetime import date

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from agent.llm import from_env
from agent.loop import Agent, Budget, Session
from agent.media import MediaError, from_upload
from agent.memory import LongTermMemory
from agent.shop import build_registry
from agent.tracing import Tracer

app = FastAPI(title="VoltCart agent")
memory = LongTermMemory(os.environ.get("MEMORY_PATH"))
tracer = Tracer(os.environ.get("TRACE_PATH", "traces.jsonl"))
agent = Agent(from_env(), build_registry(memory), memory, Budget(), tracer)
sessions: dict[str, Session] = {}
session_traces: dict[str, list[str]] = {}  # trace ids that belong to each session
MAX_FILES = 3


def _session(sid: str, customer: str) -> Session:
    s = sessions.get(sid)
    if not s or s.customer != customer:  # a session belongs to one customer
        raise HTTPException(404, "session not found")
    return s


def _out(r):
    return {"stop": r.stop, "answer": r.answer, "confirmation": r.confirmation, "trace_id": r.trace_id,
            "model_calls": r.model_calls, "tools": [c["name"] for c in r.tool_calls],
            "cost_usd": round(r.cost_usd, 6), "seconds": r.seconds}


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": agent.model.model}


@app.post("/v1/sessions")
def new_session(x_customer: str = Header(...)):
    sid = secrets.token_urlsafe(12)
    today = date.fromisoformat(os.environ["AGENT_TODAY"]) if os.environ.get("AGENT_TODAY") else None
    sessions[sid] = Session(x_customer, today=today)
    session_traces[sid] = []
    return {"session_id": sid}


@app.post("/v1/sessions/{sid}/messages")
async def message(sid: str, text: str = Form(""), files: list[UploadFile] = File(default=[]),
                  x_customer: str = Header(...)):
    s = _session(sid, x_customer)
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"at most {MAX_FILES} files per message")
    try:
        att = [from_upload(await f.read(), f.filename or "") for f in files]
    except MediaError as e:
        raise HTTPException(400, str(e))
    if not text and not att:
        raise HTTPException(400, "send some text or a file")
    r = agent.send(s, text[:4000], att)
    session_traces[sid].append(r.trace_id)
    return _out(r)


class Confirm(BaseModel):
    approve: bool


@app.post("/v1/sessions/{sid}/confirm")
def confirm(sid: str, c: Confirm, x_customer: str = Header(...)):
    r = agent.confirm(_session(sid, x_customer), c.approve)
    session_traces[sid].append(r.trace_id)
    return _out(r)


@app.get("/v1/sessions/{sid}/trace")
def trace(sid: str, x_customer: str = Header(...)):
    _session(sid, x_customer)
    mine = set(session_traces.get(sid, []))  # only this session's turns, never another customer's
    return [e for e in tracer.events if e.get("trace") in mine][-200:]
