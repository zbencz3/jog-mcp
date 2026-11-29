"""Answers in which every statement about the law points at the passage it came from.

    python -m jog_mcp.cited "QUESTION" [--model ID] [--glossary FILE] [--limit N] [--quotes]

A model answering from `search_law` results WRITES its citations: "[Legea
7/1996, art. 28]" is text it typed, and nothing checks that the sentence in
front of the bracket is what that article says, or that the article was ever
in the results rather than remembered.

This command uses the Claude API's citations feature instead. Each retrieved
article is sent as its own document; the reply comes back in pieces, and each
piece that rests on an article carries the exact characters it quoted and
which document they are in. The quote is extracted by the API from the
document, so it cannot be a paraphrase or an article the model remembered,
and a piece with no citation is visibly a statement no article backed.

It is NOT part of the MCP server, which still never calls a model. It needs
the optional Anthropic SDK (`pip install 'jog-mcp[cited]'`) and an
ANTHROPIC_API_KEY, and every run is billed. Retrieval is one call to
`retrieve.search`, the ranking behind `search_law`; the request has no tools,
so the model cannot search again.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import retrieve
from .server import MAX_RESULTS, load_corpus

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000          # far more than a short answer needs; a cut-off is an error
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side refusal fallback: on a safety decline the
# API re-runs the request on another model inside the same call.
FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")
# Where an answer with no citation at all is asked again (see `answer`).
RETRY_MODEL = "claude-sonnet-5-5"
INSTALL_HINT = ("the cited command needs the Anthropic SDK: "
                "pip install 'jog-mcp[cited]'")

SYSTEM = """\
You answer questions about Romanian surveying, cadastre and land-registry law.
The articles that may answer the question are attached as documents, one
article each. A document's title names the act and the article; its context
line gives the act id, a repeal warning when there is one, the chapter, the
version and the source.

- Answer only from the attached documents. Never state an article number, a
  deadline or a fee from memory.
- Answer in the language of the question. The law is Romanian and is quoted in
  Romanian; explain it around the quotation in the question's language.
- Write each statement once, in the words of the document. Do not give your
  own version of a sentence and then the quotation; the quotation is the
  sentence.
- Do NOT type law citations yourself: no "[Legea 7/1996, art. 24]" brackets
  and no list of sources. Both are added from the documents you quote, with
  the version and the link. You may name the act and article of a document
  in a sentence where it helps the reader.
- If a document's context line says it is repealed (a warning starting with
  ⚠️ that says HATÁLYON KÍVÜL, Hungarian for "repealed"), say so first, and
  answer from the replacement when it is attached.
- If the documents do not cover part of the question, say which part.
- Plain text, no markdown. Lead with the answer. Keep it short.
"""


class CitedError(RuntimeError):
    """The cited answer could not be produced. Carries the API's own words."""


def _sdk():
    """The Anthropic SDK, imported only here: the server and its tests must
    not need it."""
    try:
        import anthropic
    except ImportError:
        raise CitedError(INSTALL_HINT) from None
    return anthropic


def act_label(row: dict, law=None) -> str:
    """How a reader names the act: the friendly name from acts.yaml when there
    is one, else the official title."""
    act = law.act(row["act_id"]) if law is not None else None
    return getattr(act, "name", "") or row.get("act_title") or row["act_id"]


def documents(rows: list, law=None) -> list:
    """One citable document per retrieved article (or piece of a long one)."""
    docs = []
    for r in rows:
        context = [f"act id: {r['act_id']}"]
        if r.get("repealed"):
            context.append(r["repealed"])
        if r.get("chapter"):
            context.append(r["chapter"])
        if r.get("publicat"):
            context.append(f"version: {r['publicat']}")
        if r.get("fetched"):
            context.append(f"fetched: {r['fetched'][:10]}")
        if r.get("source"):
            context.append(r["source"])
        docs.append({
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain",
                       "data": r["text"]},
            "title": f"{act_label(r, law)} · {r['article']}",
            "context": " — ".join(context),
            "citations": {"enabled": True},
        })
    return docs


def request(question: str, rows: list, model: str = MODEL, law=None) -> dict:
    """The Messages API request for one question, minus the client. The
    retrieved text goes in as documents, never into the instructions."""
    note = ("The articles retrieved for it are attached as documents."
            if rows else "No article in the corpus matched it.")
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": documents(rows, law) + [
            {"type": "text", "text": f"Question: {question}\n\n{note}"}]}],
    }


def _create(client, req: dict):
    """One API call. Opus 5.5 and Sonnet 5.5 get the server-side refusal
    fallback, so a safety decline is retried on another model in the same
    call instead of reaching the reader as an empty answer."""
    if req["model"] in FALLBACK_MODELS:
        return client.beta.messages.create(betas=[FALLBACK_BETA],
                                           fallbacks="default", **req)
    return client.messages.create(**req)


def parse(msg, rows: list) -> list:
    """The reply as ordered segments: {"text", "cites": [{"row", "quote"}]}.
    `row` indexes `rows`; a citation pointing anywhere else is dropped.
    Non-text blocks (thinking) are skipped."""
    segments = []
    for block in msg.content:
        if getattr(block, "type", "") != "text":
            continue
        cites = []
        for c in getattr(block, "citations", None) or []:
            i = getattr(c, "document_index", None)
            if i is None or not 0 <= i < len(rows):
                continue
            cites.append({"row": i, "quote": (c.cited_text or "").strip()})
        segments.append({"text": block.text, "cites": cites})
    return segments


def render(segments: list, rows: list, law=None, quotes: bool = False) -> str:
    """The answer with [n] after each cited piece, then a Sources list built
    from the citations themselves: act, article, repeal warning, version,
    link. One number per ARTICLE, even when the quotes came from two pieces
    of a long one (the fee annex is six pieces of one article).

    `quotes=True` also prints the exact words the API extracted under each
    source: the evidence that the sentence above is what the article says."""
    order, quoted, first = [], {}, {}
    body = []
    for seg in segments:
        body.append(seg["text"])
        marks = []
        for c in seg["cites"]:
            src = (rows[c["row"]]["act_id"], rows[c["row"]]["article"])
            if src not in order:
                order.append(src)
                first[src] = c["row"]
            n = order.index(src) + 1
            if c["quote"] and c["quote"] not in quoted.setdefault(src, []):
                quoted[src].append(c["quote"])
            if n not in marks:
                marks.append(n)
        if marks:
            body.append(" " + "".join(f"[{n}]" for n in marks))
    out = "".join(body).strip()
    if not order:
        return out
    lines = ["", "", "Sources:"]
    for n, src in enumerate(order, 1):
        r = rows[first[src]]
        line = f"[{n}] {act_label(r, law)}, {r['article'].replace('Articolul ', 'art. ')}"
        if r.get("repealed"):
            line += f" — {r['repealed']}"
        if r.get("publicat"):
            line += f" — version: {r['publicat']}"
        if r.get("source"):
            line += f" — {r['source']}"
        if r.get("fetched"):
            line += f" (fetched {r['fetched'][:10]})"
        lines.append(line)
        for q in (quoted.get(src, []) if quotes else []):
            lines.append(f"    „{' '.join(q.split())}”")
    return out + "\n".join(lines)


def _ask(client, req: dict):
    """One request, with every way it can fail turned into a CitedError that
    carries the API's own words, whole."""
    anthropic = _sdk()
    try:
        msg = _create(client, req)
    except anthropic.APIStatusError as e:
        raise CitedError(f"Claude API HTTP {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise CitedError(f"Claude API unreachable: {type(e).__name__}: {e}") from e
    except TypeError as e:
        # With no credentials the SDK builds a client happily and fails here,
        # at request time, with a TypeError — a traceback for the commonest
        # first-run mistake. Only that one message is turned into ours.
        if "authentication" not in str(e):
            raise
        raise CitedError("no Anthropic credentials: set ANTHROPIC_API_KEY "
                         f"(the SDK said: {e})") from e
    if msg.stop_reason == "refusal":
        d = getattr(msg, "stop_details", None)
        raise CitedError("the model declined to answer (stop_reason refusal"
                         f", category {getattr(d, 'category', None)}): "
                         f"{getattr(d, 'explanation', None)}")
    if msg.stop_reason == "max_tokens":
        raise CitedError(f"the answer was cut off at max_tokens={req['max_tokens']}"
                         f" (output_tokens={msg.usage.output_tokens})")
    return msg


def answer(question: str, rows: list, model: str = MODEL, law=None,
           client=None, retry_model: str = RETRY_MODEL,
           quotes: bool = False) -> dict:
    """The cited reply to one question over the retrieved `rows`.

    An answer that carries NO citation although articles were attached is
    asked again, once, on `retry_model`. A smaller model did exactly that on
    one test question in twenty, twice running: a correct list of required
    documents, typed out, with nothing attached, which is the one thing this
    command exists to prevent. A second answer without citations is accepted:
    from the stronger model it usually means the articles do not cover the
    question, and it says so.

    Returns {"text", "cites": {(act_id, article heading)}, "segments",
    "usage" (both attempts), "model", "retried_from"}."""
    req = request(question, rows, model, law)
    client = client or _sdk().Anthropic()     # the SDK finds ANTHROPIC_API_KEY
    msg = _ask(client, req)
    segments = parse(msg, rows)
    usage = {"input": msg.usage.input_tokens, "output": msg.usage.output_tokens}
    retried_from = None
    if rows and retry_model and retry_model != model and not any(s["cites"] for s in segments):
        retried_from = model
        msg = _ask(client, dict(req, model=retry_model))
        segments = parse(msg, rows)
        usage = {"input": usage["input"] + msg.usage.input_tokens,
                 "output": usage["output"] + msg.usage.output_tokens}
    return {
        "text": render(segments, rows, law, quotes=quotes),
        "cites": {(rows[c["row"]]["act_id"], rows[c["row"]]["article"])
                  for s in segments for c in s["cites"]},
        "segments": segments,
        "usage": usage,
        "model": msg.model,
        "retried_from": retried_from,
    }


def main(argv=None, client=None) -> int:
    ap = argparse.ArgumentParser(prog="jog_mcp.cited")
    ap.add_argument("question")
    ap.add_argument("--model", default=os.environ.get("JOG_MCP_CITED_MODEL") or MODEL)
    ap.add_argument("--glossary", default="", help="HU→RO glossary (markdown table)")
    ap.add_argument("--limit", type=int, default=MAX_RESULTS,
                    help=f"articles to retrieve (default {MAX_RESULTS})")
    ap.add_argument("--quotes", action="store_true",
                    help="print the quoted words under each source")
    args = ap.parse_args(argv)
    try:
        if client is None:
            _sdk()          # fail before loading the corpus, not after
        law = load_corpus(glossary_path=args.glossary)
        rows = retrieve.search(law, args.question, limit=max(1, args.limit))
        if not rows:
            # Nothing to cite, so a model call could only say "not covered"
            # and bill for it.
            print(f"No article matches {args.question!r}.", file=sys.stderr)
            return 1
        res = answer(args.question, rows, args.model, law=law, client=client,
                     quotes=args.quotes)
    except CitedError as e:
        print(f"jog_mcp.cited: {e}", file=sys.stderr)
        return 1
    print(res["text"])
    note = f" (no citation from {res['retried_from']}, asked again)" if res["retried_from"] else ""
    print(f"\n[{res['model']}{note} · {len(rows)} articles · "
          f"{res['usage']['input']} in / {res['usage']['output']} out tokens]",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
