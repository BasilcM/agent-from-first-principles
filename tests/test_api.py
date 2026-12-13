from pathlib import Path

from fastapi.testclient import TestClient

S = Path(__file__).resolve().parent.parent / "data" / "samples"


def client(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_TODAY", "2026-12-14")
    monkeypatch.setenv("TRACE_PATH", str(tmp_path / "t.jsonl"))
    import importlib, api.main as m
    importlib.reload(m)
    return TestClient(m.app)


def test_full_flow(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    h = {"X-Customer": "c-01"}
    sid = c.post("/v1/sessions", headers=h).json()["session_id"]
    r = c.post(f"/v1/sessions/{sid}/messages", headers=h, data={"text": "I want to return VC-1007"}).json()
    assert r["stop"] == "needs_confirmation" and r["confirmation"]["tool"] == "create_return"
    r = c.post(f"/v1/sessions/{sid}/confirm", headers=h, json={"approve": True}).json()
    assert r["stop"] == "answered" and "RT-" in r["answer"]
    # another customer can't use this session
    assert c.post(f"/v1/sessions/{sid}/messages", headers={"X-Customer": "c-02"}, data={"text": "hi"}).status_code == 404


def test_uploads(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    h = {"X-Customer": "c-01"}
    sid = c.post("/v1/sessions", headers=h).json()["session_id"]
    r = c.post(f"/v1/sessions/{sid}/messages", headers=h, data={"text": "What is this invoice for?"},
               files=[("files", ("inv.pdf", (S / "invoice_VC-1007.pdf").read_bytes(), "application/pdf"))]).json()
    assert "VC-1007" in r["answer"]
    bad = c.post(f"/v1/sessions/{sid}/messages", headers=h, data={"text": "look"},
                 files=[("files", ("x.png", (S / "not_really.png").read_bytes(), "image/png"))])
    assert bad.status_code == 400 and "only images" in bad.json()["detail"]


def test_trace_shows_only_this_sessions_turns(monkeypatch, tmp_path):
    c = client(monkeypatch, tmp_path)
    a, b = {"X-Customer": "c-01"}, {"X-Customer": "c-02"}
    sa = c.post("/v1/sessions", headers=a).json()["session_id"]
    sb = c.post("/v1/sessions", headers=b).json()["session_id"]
    c.post(f"/v1/sessions/{sa}/messages", headers=a, data={"text": "Where is VC-1002?"})
    c.post(f"/v1/sessions/{sb}/messages", headers=b, data={"text": "Where is VC-1003?"})
    tb = c.get(f"/v1/sessions/{sb}/trace", headers=b).json()
    assert tb and "VC-1002" not in str(tb) and "VC-1003" in str(tb)
