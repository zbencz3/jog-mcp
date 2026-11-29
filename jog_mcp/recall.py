"""Does search FIND the articles a correct answer needs? No model involved.

    python -m jog_mcp.recall [--golden eval/golden.yaml] [--glossary FILE] [--k 1,5,10]

A retrieval system fails in two places: the search never surfaced the
article, or the model was shown it and misused it. This measures the first
alone, which is cheap enough to run on every change: for every fact a golden
question needs, the rank at which its first acceptable article appears.

Columns:

  keywords  `LawLibrary.search` — the keyword index on its own
  meaning   Voyage embeddings on their own   (only with VOYAGE_API_KEY)
  fused     `retrieve.search`, what the `search_law` tool returns
            (only with VOYAGE_API_KEY; without it the tool IS `keywords`)
"""
from __future__ import annotations

import argparse
import os

import yaml

from . import retrieve, search
from .server import REPO, load_corpus

GOLDEN = os.path.join(REPO, "eval", "golden.yaml")
KS = (1, 5, 10)


def norm_art(a: str) -> str:
    """'Articolul 98' / '98' -> '98'; 'Anexa nr. 3' -> 'anexa 3'."""
    a = search.fold(str(a)).replace("articolul", "").replace("nr.", "")
    return " ".join(a.split())


def pairs(group: dict) -> set:
    """A fact group's acceptable (act, article) pairs."""
    out = set()
    for a in group["articles"]:
        act, _, art = str(a).rpartition(":")
        out.add((act or group["act_id"], norm_art(art)))
    return out


def ranks(item: dict, rows: list) -> list:
    """For each needed group, the 1-based rank of its first acceptable
    article among `rows`, or None. An article returned twice counts once."""
    order = list(dict.fromkeys((r["act_id"], norm_art(r["article"])) for r in rows))
    return [next((i for i, key in enumerate(order, 1) if key in pairs(g)), None)
            for g in item.get("needed") or []]


def summarise(all_ranks: dict, ks=KS) -> dict:
    """{k: (facts found, facts, questions fully covered, questions)}."""
    out = {}
    for k in ks:
        found = sum(1 for rs in all_ranks.values() for r in rs if r and r <= k)
        total = sum(len(rs) for rs in all_ranks.values())
        full = sum(1 for rs in all_ranks.values() if rs and all(r and r <= k for r in rs))
        out[k] = (found, total, full, len(all_ranks))
    return out


def retrievers(law, depth: int) -> dict:
    out = {"keywords": lambda q: law.search(q, limit=depth, char_budget=10 ** 9)}
    if law.vectors is not None:
        out["meaning"] = lambda q: law.vectors.rows(q, limit=depth)
        out["fused"] = lambda q: retrieve.search(law, q, limit=depth)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jog_mcp.recall")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--glossary", default="")
    ap.add_argument("--k", default=",".join(map(str, KS)))
    args = ap.parse_args(argv)
    ks = tuple(int(k) for k in args.k.split(","))

    with open(args.golden, encoding="utf-8") as f:
        items = yaml.safe_load(f)
    law = load_corpus(glossary_path=args.glossary)
    if law.vectors is not None:
        n = law.vectors.sync()
        if n:
            print(f"embedded {n} new chunks with {law.vectors.model}")
    else:
        print("VOYAGE_API_KEY is not set: keyword search only")

    table = {name: {i["id"]: ranks(i, fn(i["question"])) for i in items}
             for name, fn in retrievers(law, max(ks)).items()}

    def cell(rs):
        return " ".join("-" if r is None else str(r) for r in rs)

    print(f"rank of each needed fact (- = not in top {max(ks)})")
    print(f"{'id':6}" + "".join(f"{n:>14}" for n in table))
    for i in items:
        print(f"{i['id']:6}" + "".join(f"{cell(table[n][i['id']]):>14}" for n in table))
    for name, all_ranks in table.items():
        print(f"\n{name}")
        for k, (found, total, full, n) in summarise(all_ranks, ks).items():
            print(f"  recall@{k:<3} {found}/{total} facts ({found / total:.0%})"
                  f" · {full}/{n} questions fully covered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
