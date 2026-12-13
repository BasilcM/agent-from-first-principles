"""Reproduce the Part 5 retrieval table: exact words -> light stemming -> rewritten policy section."""
import json, re, shutil, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import agent.rag as rag
from agent.evals import retrieval_eval

OLD_SECTION = "## Who we are\nVoltCart is an online electronics store based in Bengaluru. Support is available every day from 9 am to 9 pm."
NEW_SECTION = ("## Who we are\nVoltCart is an online electronics store based in Bengaluru.\n\n## Support hours\n"
               "Support is open every day from 9 am to 9 pm, including weekends and public holidays.")
exact = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in rag.STOP]
stemmed = rag.tokens
old = Path(tempfile.mkdtemp())
for f in (ROOT / "data" / "policies").glob("*.md"):
    shutil.copy(f, old)
(old / "support.md").write_text((old / "support.md").read_text().replace(NEW_SECTION, OLD_SECTION))
qs = [json.loads(l) for l in (ROOT / "evals" / "retrieval.jsonl").read_text().splitlines() if l.strip()]
(old / "q.jsonl").write_text("\n".join(json.dumps(dict(q, expected="support#who-we-are") if q["expected"] == "support#support-hours" else q) for q in qs))
out = {}
for label, tok, docs, qp in [("1. exact words, original policies", exact, old, old / "q.jsonl"),
                             ("2. light stemming, original policies", stemmed, old, old / "q.jsonl"),
                             ("3. light stemming, support hours section rewritten", stemmed, ROOT / "data" / "policies", ROOT / "evals" / "retrieval.jsonl")]:
    rag.tokens = tok
    r = retrieval_eval(rag.Index(rag.load_chunks(docs)), qp)
    out[label] = {k: r[k] for k in ("hit@1", "hit@3", "mrr")} | {"misses": [m["query"] for m in r["misses"]]}
rag.tokens = stemmed
(ROOT / "results" / "retrieval_steps.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
