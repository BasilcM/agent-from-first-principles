"""Knowledge search as a tool: the model decides when to look something up, and every
result carries a citation like [returns#return-window] that the answer must repeat.

BM25 keyword search is enough for a few pages of policy; swap in embeddings or hybrid
search when the corpus grows (see the RAG series). Retrieval quality is measured on its
own in evals/retrieval.jsonl, separately from the agent."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

STOP = set("a an the and or of to in on for is are was be it this that with as at by from do does can i my "
           "you your we our what which who how when where why if".split())


def stem(w: str) -> str:
    """Tiny stemmer: strip a common suffix, then keep 6 characters, so 'refund'/'refunds' and
    'cancel'/'cancellations' match. Measured in results/retrieval_variants.json."""
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf) and not w.endswith("ss"):
            w = w[:-len(suf)]
            break
    return w[:6]


def tokens(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_chunks(folder: str | Path) -> list[dict]:
    """One chunk per '## section', with the page title kept as context."""
    chunks = []
    for f in sorted(Path(folder).glob("*.md")):
        doc, title = f.stem, ""
        for block in re.split(r"(?m)^(?=#{1,2} )", f.read_text()):
            head, _, body = block.partition("\n")
            if head.startswith("# "):
                title = head[2:].strip()
            elif head.startswith("## ") and body.strip():
                sec = head[3:].strip()
                chunks.append({"source": f"{doc}#{slug(sec)}", "title": f"{title}: {sec}",
                               "text": " ".join(body.split())})
    return chunks


class Index:
    def __init__(self, chunks: list[dict], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.toks = [tokens(c["title"] + " " + c["text"]) for c in chunks]
        self.tf = [Counter(t) for t in self.toks]
        n = len(chunks)
        df = Counter(t for d in self.toks for t in set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.avg = sum(map(len, self.toks)) / max(1, n)
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokens(query)
        scored = []
        for i, tf in enumerate(self.tf):
            dl = len(self.toks[i])
            s = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avg)) for t in q if t in tf)
            if s > 0:
                scored.append((s, i))
        return [{**self.chunks[i], "score": round(s, 2)} for s, i in sorted(scored, reverse=True)[:k]]
