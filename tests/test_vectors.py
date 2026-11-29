"""Meaning search: the cache, the fusion, the floor, and the tool's fallback.
No network — `embed` is replaced, or the whole index is."""
import io
import json
import urllib.error

import pytest

from jog_mcp import recall, retrieve, vectors
from jog_mcp.server import build, load_corpus


def chunk(heading, text):
    return {"path": "act.md", "title": "Act", "heading": heading, "text": text}


@pytest.fixture
def fake_embed(monkeypatch):
    """Two-number 'embeddings': how much a text is about servitudes, how much
    about fees. Records every call."""
    calls = []

    def embed(texts, key, model=vectors.MODEL, input_type="document"):
        calls.append((input_type, list(texts)))
        out = []
        for t in texts:
            a, b = t.lower().count("servitut"), t.lower().count("tarif")
            n = ((a * a + b * b) ** 0.5) or 1.0
            out.append([a / n, b / n])
        return out

    monkeypatch.setattr(vectors, "embed", embed)
    return calls


def index(tmp_path, chunks, model=vectors.MODEL):
    return vectors.VectorIndex(chunks, vectors.Store(str(tmp_path / "v.sqlite")),
                               "key", model)


# --- the cache ----------------------------------------------------------------

def test_only_chunks_without_a_vector_are_embedded(tmp_path, fake_embed):
    chunks = [chunk("Articolul 1", "servitute de trecere"),
              chunk("Articolul 2", "tarif de urgență")]
    assert index(tmp_path, chunks).sync() == 2
    assert index(tmp_path, chunks).sync() == 0          # same corpus: nothing sent
    chunks[1] = chunk("Articolul 2", "tarif de urgență, majorat")
    assert index(tmp_path, chunks).sync() == 1          # one article amended
    sent = [t for _, texts in fake_embed for t in texts]
    assert len(sent) == 3 and "majorat" in sent[-1]


def test_another_model_never_reuses_these_vectors(tmp_path, fake_embed):
    chunks = [chunk("Articolul 1", "servitute")]
    assert index(tmp_path, chunks, "voyage-4").sync() == 1
    assert index(tmp_path, chunks, "voyage-4-large").sync() == 1


def test_the_question_is_embedded_as_a_query_and_only_once(tmp_path, fake_embed):
    idx = index(tmp_path, [chunk("Articolul 1", "tarif tarif"),
                           chunk("Articolul 2", "servitute de trecere")])
    idx.sync()
    assert [i for i, _ in idx.search("dreptul de servitute")] == [1, 0]
    assert fake_embed[-1] == ("query", ["dreptul de servitute"])
    idx.search("dreptul de servitute")
    assert sum(1 for kind, _ in fake_embed if kind == "query") == 1


def test_the_article_heading_travels_with_the_chunk(tmp_path, fake_embed):
    index(tmp_path, [chunk("Articolul 41", "(7) Termenul prevăzut la alin. (5)…")]).sync()
    assert "Articolul 41" in fake_embed[0][1][0]


# --- fusion -------------------------------------------------------------------

def test_rrf_worked_example():
    # k=1: one list ranks 2, 7, 6; the other 6, 2, 7.
    # 2: 1/2 + 1/3 = 0.83 · 6: 1/4 + 1/2 = 0.75 · 7: 1/3 + 1/4 = 0.58
    assert vectors.rrf([[2, 7, 6], [6, 2, 7]], k=1) == [2, 6, 7]


def test_rrf_weights_one_list_over_the_other():
    assert vectors.rrf([["a"], ["b"]], weights=[1.0, 2.0])[0] == "b"


def test_rrf_keeps_an_item_only_one_list_found():
    assert set(vectors.rrf([["a", "b"], ["c"]])) == {"a", "b", "c"}


# --- the service's errors -----------------------------------------------------

def test_a_voyage_refusal_carries_the_status_and_the_whole_body(monkeypatch):
    body = ('{"detail":"You have not yet added your payment method in the billing page '
            'and will have reduced rate limits of 3 RPM and 10K TPM."}')

    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                     io.BytesIO(body.encode()))

    monkeypatch.setattr(vectors.urllib.request, "urlopen", refuse)
    with pytest.raises(vectors.EmbedError) as e:
        vectors.embed(["x"], "bad")
    assert "401" in str(e.value) and body in str(e.value)


def test_embeddings_come_back_in_the_order_they_were_asked(monkeypatch):
    class Reply(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    payload = {"data": [{"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]}]}
    monkeypatch.setattr(vectors.urllib.request, "urlopen",
                        lambda req, timeout=0: Reply(json.dumps(payload).encode()))
    assert vectors.embed(["a", "b"], "key") == [[1.0, 0.0], [0.0, 1.0]]


# --- the tool: retrieve.search against the real corpus ------------------------

class FakeVectors:
    """Stands in for LawVectors: fixed articles, or a failure."""
    model = "fake"

    def __init__(self, law, articles=(), error=None):
        self.law, self.articles, self.error, self.asked = law, articles, error, []

    def rows(self, text, limit=100, act_id=""):
        self.asked.append((text, act_id))
        if self.error:
            raise self.error
        return [dict(self.law.article(act, art), matched_by="meaning")
                for act, art in self.articles]


@pytest.fixture
def law():
    return load_corpus()


def _keys(rows):
    return [(r["act_id"], recall.norm_art(r["article"])) for r in rows]


USUFRUCT = ("codul-civil-bunuri", "703")       # "Noțiune": the definition


def test_without_a_key_search_is_exactly_the_keyword_search(law):
    assert law.vectors is None
    q = "Ce este uzufructul?"
    assert _keys(retrieve.search(law, q)) == _keys(law.search(q, limit=5))


def test_an_article_only_meaning_found_is_returned(law):
    q = "Ce este uzufructul?"
    assert USUFRUCT not in _keys(law.search(q, limit=5))    # keywords miss it
    law.vectors = FakeVectors(law, [USUFRUCT])
    assert _keys(retrieve.search(law, q))[0] == USUFRUCT


def test_when_voyage_fails_the_tool_answers_on_keywords_and_stderr_says_why(law, capsys):
    q = "Ce este uzufructul?"
    detail = 'Voyage HTTP 500: {"detail":"upstream model unavailable in region eu-west"}'
    law.vectors = FakeVectors(law, error=vectors.EmbedError(detail))
    assert _keys(retrieve.search(law, q)) == _keys(law.search(q, limit=5))
    captured = capsys.readouterr()
    assert detail in captured.err                # whole, not shortened
    assert captured.out == ""                    # stdout is the MCP channel


def test_an_act_filter_reaches_the_meaning_index(law):
    law.vectors = FakeVectors(law)
    retrieve.search(law, "uzufruct", act="codul-civil-bunuri")
    assert law.vectors.asked == [("uzufruct", "codul-civil-bunuri")]


def test_the_search_law_tool_uses_the_fused_search(law):
    import asyncio
    law.vectors = FakeVectors(law, [USUFRUCT])
    out = asyncio.run(build(law).call_tool("search_law",
                                           {"query": "Ce este uzufructul?"}))
    text = out if isinstance(out, str) else str(out)
    assert "Articolul 703" in text


def test_nothing_scores_above_the_floor_for_nonsense(tmp_path, fake_embed):
    """Every query has a nearest article; the floor is what keeps a nonsense
    query from returning one."""
    law = load_corpus()
    law.vectors = vectors.LawVectors(law, "key", str(tmp_path / "v.sqlite"))
    assert law.vectors.rows("xkcd flurble zork") == []     # similarity 0 to all
    assert retrieve.search(law, "xkcd flurble zork") == []


# --- the yardstick ------------------------------------------------------------

def test_rank_is_per_fact_and_another_acts_same_number_is_not_a_hit():
    item = {"needed": [{"act_id": "regulament-600-2023", "articles": ["72", "67"]},
                       {"act_id": "regulament-600-2023", "articles": ["55", "legea-7-1996:35"]},
                       {"act_id": "codul-civil-bunuri", "articles": ["612"]}]}
    rows = [{"act_id": "regulament-700-2014", "article": "Articolul 72"},
            {"act_id": "regulament-600-2023", "article": "Articolul 67"},
            {"act_id": "regulament-600-2023", "article": "Articolul 67"},
            {"act_id": "legea-7-1996", "article": "Articolul 35"}]
    assert recall.ranks(item, rows) == [2, 3, None]


def test_every_golden_article_exists_in_the_corpus(law):
    """A typo in the golden set would score as a retrieval miss for ever."""
    import yaml
    with open(recall.GOLDEN, encoding="utf-8") as f:
        items = yaml.safe_load(f)
    have = {(r["act_id"], recall.norm_art(r["article"]))
            for r in (law._decorate({**c, "score": 0}) for c in law.index.chunks)
            if r["article"]}
    for item in items:
        for group in item["needed"]:
            for pair in recall.pairs(group):
                assert pair in have, (item["id"], pair)


# --- the pieces of a long section ---------------------------------------------

def _anexa_parts(rows):
    return [r["part"] for r in rows
            if r["act_id"] == "ordin-16-2019" and r["article"] == "Anexă"]


def test_each_piece_of_a_long_section_is_its_own_result(law):
    """The fee annex is six chunks. Keyed on the article alone they collapsed
    into whichever ranked first, and here that is a page of footnotes: the
    table with the 2.3.2 row (intabulare, persoane fizice) was never shown."""
    q = "tarif intabulare drept de proprietate persoana fizica"
    first = _anexa_parts(law.search(q, limit=10))
    assert first[0] != 0, "precondition: a footnote piece outranks the table"
    law.vectors = FakeVectors(law)                 # meaning finds nothing
    rows = retrieve.search(law, q, limit=10)
    keys = [(r["act_id"], r["article"], r["part"]) for r in rows]
    assert len(keys) == len(set(keys))             # each piece once
    assert 0 in _anexa_parts(rows)
    table = next(r for r in rows
                 if r["act_id"] == "ordin-16-2019" and r["article"] == "Anexă"
                 and r["part"] == 0)
    assert "| 2.3.2. |" in table["text"]


def test_the_meaning_index_returns_every_close_piece(tmp_path, fake_embed):
    """One row per piece, not per article: otherwise the fusion above could
    only ever see the annex piece meaning ranked first."""
    law = load_corpus()
    law.vectors = vectors.LawVectors(law, "key", str(tmp_path / "v.sqlite"))
    parts = _anexa_parts(law.vectors.rows("tarif", act_id="ordin-16-2019"))
    assert len(parts) > 1 and len(parts) == len(set(parts))
