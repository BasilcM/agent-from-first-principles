"""Chat with the agent in the terminal.  python scripts/chat.py [--model anthropic:<model-id>]
Attach a file with:  /attach data/samples/cracked_screen.png  then type your message."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.llm import from_env
from agent.loop import Agent, Session
from agent.media import from_upload
from agent.memory import LongTermMemory
from agent.shop import build_registry

ap = argparse.ArgumentParser(); ap.add_argument("--model", default=None); ap.add_argument("--customer", default="c-01")
a = ap.parse_args()
mem = LongTermMemory("memory.json")
agent, s, pending = Agent(from_env(a.model), build_registry(mem), mem), Session(a.customer), []
print("VoltCart assistant. Ctrl-C to quit. Try: Where is VC-1002?")
while True:
    q = input("\nyou> ").strip()
    if q.startswith("/attach "):
        p = Path(q.split(" ", 1)[1]); pending.append(from_upload(p.read_bytes(), p.name)); print(f"  attached {p.name}"); continue
    r = agent.send(s, q, pending); pending = []
    while r.stop == "needs_confirmation":
        ok = input(f"  {r.confirmation['question']} [y/N] ").strip().lower() == "y"
        r = agent.confirm(s, ok)
    print(f"bot> {r.answer}\n  ({r.stop}, {r.model_calls} model calls, tools: {[c['name'] for c in r.tool_calls]})")
