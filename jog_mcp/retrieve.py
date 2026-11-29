"""What the tools return: fused ranked search, and literal phrase search.

`lawlib.search` ranks articles by WORDS. Two things it cannot do, and one
function here for each:

* It cannot find an article that shares no word with the question — which is
  most questions asked in Hungarian. `search` fuses the keyword ranking with a
  meaning ranking (`vectors.py`) when a Voyage key is configured.
* It cannot see a number or a fixed legal phrase ("15%", "30 de zile",
  "art. 41 alin. (10)"). `find_exact` scans every article for the phrase
  itself, with case and diacritics ignored.
"""
from __future__ import annotations

import re
import sys

from . import search as search_mod
from . import vectors
from .lawlib import focus

EXACT_CONTEXT = 700      # chars either side of an exact match
FUSE_POOL = 50           # keyword results considered before fusion
NO_BUDGET = 10 ** 9      # the caller trims text; ranking must see the pool


def search(law, query: str, limit: int = 5, act: str = "") -> list:
    """The ranked articles for a question — what `search_law` returns.

    Keywords find the exact term; meaning finds the article that says it in
    other words, or in another language. The two rankings are fused by rank
    (`vectors.rrf`), never by score: a keyword score and a cosine similarity
    are not the same kind of number.

    Without a meaning index this is exactly `law.search`. If the embedding
    service fails the result is keywords alone — worse, not absent — and
    stderr carries the service's whole reply."""
    vec = getattr(law, "vectors", None)
    if vec is None:
        return law.search(query, limit=limit, act=act)
    words = law.search(query, limit=max(limit, FUSE_POOL), act=act,
                       char_budget=NO_BUDGET)
    want = law.resolve_act(act) if act else None
    try:
        close = vec.rows(query, act_id=want.act_id if want else "")
    except vectors.EmbedError as e:
        print(f"[jog-mcp] meaning search unavailable, keywords only: {e}",
              file=sys.stderr)
        return words[:limit]
    # One excerpt per PIECE, not per article: a section too long to index
    # whole is several chunks, and keyed on the article alone they collapsed
    # into whichever ranked first — for a fee question, a page of footnotes
    # from the annex instead of the table. Each key is still unique within a
    # ranking, so no article votes twice in the fusion.
    key = lambda r: (r["act_id"], r["article"], r.get("part", 0))  # noqa: E731
    by_key = {}
    for r in words:
        by_key.setdefault(key(r), r)
    for r in close:
        if key(r) not in by_key:
            by_key[key(r)] = dict(r, text=focus(r["text"], query))
    order = vectors.rrf([list(dict.fromkeys(key(r) for r in words)),
                         list(dict.fromkeys(key(r) for r in close))],
                        weights=[1.0, vectors.VECTOR_WEIGHT])
    return [by_key[k] for k in order[:limit]]


def find_exact(law, phrase: str, act: str = "", limit: int = 20) -> list:
    """Every article containing `phrase` literally (case and diacritics
    ignored) — "15%", "servitute de trecere", "art. 41 alin. (10)".

    Ranked search scores WORDS; a number or a fixed legal phrase is the one
    thing it cannot see. "15%" is how art. 98 of the Regulament was found by
    hand after the ranked search missed it twice: the token "15" is in
    hundreds of articles, the string "15%" in four."""
    law.refresh()
    words = search_mod.fold(phrase).split()
    if not words:
        return []
    # Whitespace-tolerant, on the folded text: fold() only strips combining
    # marks, so offsets in it line up with the original text.
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    want = law.resolve_act(act) if act else None
    rows, seen = [], set()
    for chunk in law.index.chunks:
        if not chunk.get("heading"):
            continue
        row = law._decorate({"path": chunk["path"], "heading": chunk["heading"],
                             "text": chunk["text"], "score": 0})
        m = pattern.search(search_mod.fold(row["text"]))
        if not m:
            continue
        if want is not None and row["act_id"] != want.act_id:
            continue
        key = (row["act_id"], row["article"])
        if key in seen:
            continue
        seen.add(key)
        text = row["text"]
        lo = max(0, m.start() - EXACT_CONTEXT)
        hi = m.end() + EXACT_CONTEXT
        row["text"] = (("… " if lo else "") + text[lo:hi].strip()
                       + (" …" if hi < len(text) else ""))
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows
