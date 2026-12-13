"""Run the eval suite.  python scripts/run_evals.py [--model scripted|anthropic:<id>|openai:<id>|compat:<id>@<url>]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.evals import run_all
from agent.llm import from_env
from agent.tracing import Tracer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="scripted")
ap.add_argument("--min-pass", type=float, default=0.9)
a = ap.parse_args()
Path("results").mkdir(exist_ok=True)
tag = a.model.replace(":", "_").replace("/", "_").split("@")[0]
r = run_all(from_env(a.model), tracer=Tracer(f"results/traces_{tag}.jsonl"))
Path(f"results/evals_{tag}.json").write_text(json.dumps(r, indent=2))
print(json.dumps({k: r[k] for k in ("model", "cases", "passed", "pass_rate", "by_category",
                                     "model_calls_median", "model_calls_max")}, indent=2))
for f in r["failures"]:
    print("FAIL", f["id"], f["fails"])
sys.exit(0 if r["pass_rate"] >= a.min_pass else 1)
