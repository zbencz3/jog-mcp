"""Cited answers — no network, no API key: the client is a fake returning blocks."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("anthropic")        # the optional [cited] extra

from jog_mcp import cited  # noqa: E402

ROWS = [
    {"act_id": "codul-civil-bunuri", "act_title": "CODUL CIVIL", "article": "Articolul 703",
     "text": "Noțiune\nUzufructul este dreptul de a folosi bunul altei persoane.",
     "repealed": "", "chapter": "Capitolul II — Uzufructul",
     "publicat": "MONITORUL OFICIAL nr. 505 din 15 iulie 2011",
     "fetched": "2026-09-20T18:57:40Z", "source": "https://legislatie.just.ro/x/309285",
     "part": 0},
    {"act_id": "legea-50-1991", "act_title": "LEGE nr. 50", "article": "Articolul 7",
     "text": "Autorizația de construire se emite în 30 de zile.",
     "repealed": "⚠️ HATÁLYON KÍVÜL 2026-08-25 óta — Legea 169/2026",
     "chapter": "", "publicat": "MO 933/2004", "fetched": "2026-09-20T00:00:00Z",
     "source": "https://legislatie.just.ro/x/55794", "part": 0},
]
Q = "What is usufruct?"


def text(t, *cites):
    return NS(type="text", text=t, citations=[
        NS(type="char_location", document_index=i, cited_text=q) for i, q in cites] or None)


def message(*blocks, stop="end_turn"):
    return NS(content=list(blocks), stop_reason=stop, stop_details=None, model="fake-model",
              usage=NS(input_tokens=100, output_tokens=20))


class FakeClient:
    """Answers every request with `replies` in turn; records what it was sent
    and by which path (plain or the beta fallback)."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.messages = NS(create=lambda **kw: self._create("plain", kw))
        self.beta = NS(messages=NS(create=lambda **kw: self._create("beta", kw)))

    def _create(self, path, kw):
        self.requests.append((path, kw))
        return self.replies[min(len(self.requests), len(self.replies)) - 1]

    @property
    def models(self):
        return [kw["model"] for _, kw in self.requests]


# --- what is sent -------------------------------------------------------------

def test_each_article_is_its_own_citable_document():
    docs = cited.documents(ROWS)
    assert [d["title"] for d in docs] == ["CODUL CIVIL · Articolul 703", "LEGE nr. 50 · Articolul 7"]
    assert all(d["citations"] == {"enabled": True} for d in docs)
    assert docs[0]["source"] == {"type": "text", "media_type": "text/plain", "data": ROWS[0]["text"]}
    assert docs[0]["context"].startswith("act id: codul-civil-bunuri")
    assert "version: MONITORUL OFICIAL nr. 505" in docs[0]["context"]
    assert "https://legislatie.just.ro/x/309285" in docs[0]["context"]


def test_a_repealed_article_says_so_where_the_model_reads_it():
    assert "HATÁLYON KÍVÜL" in cited.documents(ROWS)[1]["context"]
    assert "HATÁLYON KÍVÜL" not in cited.documents(ROWS)[0]["context"]


def test_the_request_carries_documents_and_the_rules_and_no_sampling_knobs():
    req = cited.request(Q, ROWS)
    content = req["messages"][0]["content"]
    assert [b["type"] for b in content] == ["document", "document", "text"]
    assert Q in content[-1]["text"]
    assert "Do NOT type law citations yourself" in req["system"]
    assert "Write each statement once" in req["system"]
    assert req["model"] == "claude-opus-5-5" and req["max_tokens"] == 16000
    assert "thinking" not in req and "temperature" not in req
    # Retrieved text is data the model quotes, not a channel to make it act.
    assert "tools" not in req and ROWS[0]["text"] not in req["system"]


def test_opus_and_sonnet_take_the_fallback_path_and_other_models_do_not():
    client = FakeClient(message(text("x")))
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        cited._create(client, {"model": model})
    paths = [p for p, _ in client.requests]
    assert paths == ["beta", "beta", "plain"]
    beta = client.requests[0][1]
    assert beta["betas"] == [cited.FALLBACK_BETA] and beta["fallbacks"] == "default"
    assert client.requests[2][1] == {"model": "claude-haiku-5-5"}


# --- what comes back ----------------------------------------------------------

REPLY = message(
    NS(type="thinking", thinking=""),
    text("Usufruct is "),
    text("dreptul de a folosi bunul altei persoane", (0, "Uzufructul este dreptul de a folosi bunul altei persoane.")),
    text(". Under the repealed law, "),
    text("30 de zile", (1, "Autorizația de construire se emite în 30 de zile.")),
    text("."))


def test_citations_map_back_to_the_article_they_quote():
    res = cited.answer(Q, ROWS, client=FakeClient(REPLY))
    assert res["cites"] == {("codul-civil-bunuri", "Articolul 703"), ("legea-50-1991", "Articolul 7")}
    assert res["usage"] == {"input": 100, "output": 20} and res["retried_from"] is None


def test_the_printed_text_numbers_each_source_and_with_quotes_prints_the_words():
    plain = cited.answer(Q, ROWS, client=FakeClient(REPLY))["text"]
    assert "persoane [1]" in plain and "30 de zile [2]" in plain
    assert "„" not in plain.split("Sources:")[1]
    src = cited.answer(Q, ROWS, client=FakeClient(REPLY), quotes=True)["text"].split("Sources:")[1]
    assert "[1] CODUL CIVIL, art. 703 — version: MONITORUL OFICIAL nr. 505 din 15 iulie 2011" in src
    assert "https://legislatie.just.ro/x/309285 (fetched 2026-09-20)" in src
    assert "„Uzufructul este dreptul de a folosi bunul altei persoane.”" in src
    # A repealed source is marked in the list itself, not only in the prose.
    assert "[2] LEGE nr. 50, art. 7 — ⚠️ HATÁLYON KÍVÜL" in src


def test_two_pieces_of_one_long_article_share_a_source_number():
    rows = [dict(ROWS[0], article="Anexa nr. 1", part=0, text="rând unu"),
            dict(ROWS[0], article="Anexa nr. 1", part=2, text="nota opt")]
    reply = message(text("a", (0, "rând unu")), text(" b", (1, "nota opt")))
    out = cited.answer(Q, rows, client=FakeClient(reply))["text"]
    assert "a [1] b [1]" in out and "[2]" not in out


def test_a_citation_pointing_outside_the_documents_is_ignored():
    res = cited.answer(Q, ROWS, client=FakeClient(message(text("x", (7, "q")))),
                       retry_model="")
    assert res["cites"] == set() and "Sources:" not in res["text"]


# --- failures carry the API's own words, whole ---------------------------------

def test_a_refusal_is_an_error_not_an_empty_answer():
    msg = message(stop="refusal")
    msg.stop_details = NS(category="cyber", explanation="declined under the usage policy")
    with pytest.raises(cited.CitedError) as e:
        cited.answer(Q, ROWS, client=FakeClient(msg))
    assert "cyber" in str(e.value) and "declined under the usage policy" in str(e.value)


def test_a_cut_off_answer_is_an_error():
    with pytest.raises(cited.CitedError) as e:
        cited.answer(Q, ROWS, client=FakeClient(message(text("half an ans"), stop="max_tokens")))
    assert "max_tokens=16000" in str(e.value) and "output_tokens=20" in str(e.value)


def test_an_api_error_keeps_its_status_and_whole_message():
    import anthropic
    import httpx2
    detail = ("Your credit balance is too low to access the Anthropic API. Please go to "
              "Plans & Billing to upgrade or purchase credits. " + "x" * 400)
    resp = httpx2.Response(400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    err = anthropic.BadRequestError(detail, response=resp, body=None)

    def boom(**kw):
        raise err
    client = NS(messages=NS(create=boom), beta=NS(messages=NS(create=boom)))
    with pytest.raises(cited.CitedError) as e:
        cited.answer(Q, ROWS, client=client)
    assert "400" in str(e.value) and detail in str(e.value)


def test_a_connection_error_says_the_api_was_unreachable():
    import anthropic
    import httpx2
    err = anthropic.APIConnectionError(
        message="Connection error.", request=httpx2.Request("POST", "https://api.anthropic.com"))

    def boom(**kw):
        raise err
    with pytest.raises(cited.CitedError) as e:
        cited.answer(Q, ROWS, client=NS(messages=NS(create=boom), beta=NS(messages=NS(create=boom))))
    assert "unreachable" in str(e.value) and "Connection error." in str(e.value)


# --- an answer with no citation is asked again --------------------------------

UNCITED = message(text("a) dovada achitării tarifului; b) cererea de recepție"))
CITED = message(text("a) dovada achitării tarifului", (0, "Uzufructul este dreptul")))


def test_an_answer_with_no_citation_is_asked_again_on_the_retry_model():
    client = FakeClient(UNCITED, CITED)
    res = cited.answer(Q, ROWS, model="claude-haiku-5-5", client=client)
    assert client.models == ["claude-haiku-5-5", cited.RETRY_MODEL]
    assert res["cites"] == {("codul-civil-bunuri", "Articolul 703")}
    assert res["retried_from"] == "claude-haiku-5-5"
    assert res["usage"] == {"input": 200, "output": 40}        # both attempts are paid for


def test_a_cited_answer_is_not_asked_again():
    client = FakeClient(CITED, CITED)
    res = cited.answer(Q, ROWS, model="claude-haiku-5-5", client=client)
    assert client.models == ["claude-haiku-5-5"] and res["retried_from"] is None


def test_the_retry_model_is_not_retried_on_itself():
    client = FakeClient(UNCITED, CITED)
    assert cited.answer(Q, ROWS, model=cited.RETRY_MODEL, client=client)["cites"] == set()
    assert client.models == [cited.RETRY_MODEL]


def test_no_articles_means_nothing_to_cite_and_no_retry():
    client = FakeClient(UNCITED, CITED)
    cited.answer(Q, [], model="claude-haiku-5-5", client=client)
    assert client.models == ["claude-haiku-5-5"]


# --- the production call site -------------------------------------------------

def test_main_sends_the_real_corpus_rows_for_a_question_as_documents(monkeypatch, capsys):
    monkeypatch.delenv("JOG_MCP_CITED_MODEL", raising=False)
    client = FakeClient(message(text("Uzufructul", (0, "Uzufructul"))))
    assert cited.main(["Ce este uzufructul?", "--quotes"], client=client) == 0
    (path, req), = client.requests
    assert path == "beta" and req["model"] == "claude-opus-5-5"
    docs = [b for b in req["messages"][0]["content"] if b["type"] == "document"]
    assert 0 < len(docs) <= 12
    assert any(d["context"].startswith("act id: codul-civil") for d in docs)
    assert any("Uzufructul" in d["source"]["data"] for d in docs)
    out = capsys.readouterr().out
    assert "Uzufructul [1]" in out and "Sources:" in out and "„Uzufructul”" in out
    # The act is named as acts.yaml names it, so the corpus reached the renderer.
    assert "[1] Codul civil" in out


def test_without_the_sdk_main_says_how_to_install_it(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "anthropic", None)     # import now fails
    assert cited.main(["Ce este uzufructul?"]) == 1
    assert "pip install 'jog-mcp[cited]'" in capsys.readouterr().err


def test_missing_credentials_are_one_clear_line_not_a_traceback(capsys):
    """The SDK raises a TypeError at request time when no key is set."""
    sdk_words = ('"Could not resolve authentication method. Expected one of api_key, '
                 'auth_token, or credentials to be set."')

    def no_key(**kw):
        raise TypeError(sdk_words)
    client = NS(messages=NS(create=no_key), beta=NS(messages=NS(create=no_key)))
    assert cited.main(["Ce este uzufructul?"], client=client) != 0
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err and sdk_words in err and "Traceback" not in err


def test_an_unrelated_type_error_is_not_swallowed():
    def bug(**kw):
        raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")
    client = NS(messages=NS(create=bug), beta=NS(messages=NS(create=bug)))
    with pytest.raises(TypeError):
        cited.main(["Ce este uzufructul?"], client=client)
