# jog-mcp

An MCP server that gives Claude, or any MCP client, the full text of Romanian
surveying and cadastre law: the cadastre and land-registry law, the ANCPI
registration regulation, the new urbanism code, the land-fund law, ANCPI fees
and the relevant books of the Civil and Fiscal codes. It has 18 acts and about
2,400 articles, taken verbatim from [legislatie.just.ro](https://legislatie.just.ro).

Python 3.10+, read-only, no API key needed. **166 tests, pytest**, all passing.
An optional Voyage key adds meaning-based search on top of keywords, and
`python -m jog_mcp.recall` measures what it buys.

*Jog* is Hungarian for "law". The server is built for people who ask questions
in Hungarian or Romanian and must quote Romanian law at a land-registry
counter, so its rules are strict:

- **It cites everything.** Every result names its act and article, links the
  official source, and gives the Monitorul Oficial consolidation and the date
  it was fetched.
- **It never presents repealed law as current.** A repealed act, or one
  repealed article of an act that is otherwise in force, is flagged on every
  result together with what replaced it. Example: Legea 10/1995 lost
  art. 1–9, 11–40 and 42–44 on 2026-08-25, while art. 10, 41 and 45 onward
  remain in force.
- **It says when the corpus doesn't cover a question.** The server
  instructions and prompts tell the model to say so rather than answer from
  memory. For nonsense queries, search returns nothing rather than
  plausible-looking hits.

## Tools, prompts, resource

| Tool | What it does |
|---|---|
| `search_law` | Ranked keyword search across every act, or within one act. Romanian or Hungarian; diacritics optional. |
| `get_article` | One article by number: `art. 24`, `Articolul 24`, `24^1`. Exact lookup, so a citation never depends on ranking. |
| `find_exact` | Every article that contains a phrase literally: `15%`, `30 de zile`, `servitute de trecere`. Catches the numbers and fixed wording that ranked search can't see. |
| `outline` | The article headings of one act, chapter by chapter, so a 584-article code can be navigated without loading it into context. |
| `list_acts` | What the corpus holds: each act, its consolidation, its fetch date and its repeal status. |

Every tool is annotated read-only and non-destructive.

**Prompts:** `jogi_kerdes` (a legal question, answered with a citation) and
`dosszie_lista` (the documents a cadastral procedure needs, each traced to its
article). Both are in Hungarian.

**Resource:** `acts://list`, the same act list as `list_acts`, as JSON.

## Example

> **Q:** Care este termenul de valabilitate al certificatului de urbanism?

`search_law` returns the Codul urbanismului article first:

```
Articolul 257 — CODUL AMENAJĂRII TERITORIULUI, URBANISMULUI ȘI CONSTRUCȚIILOR din 5 august 2026
…
(15) Emitentul certificatului de urbanism stabilește termenul de valabilitate
pentru un interval de timp cuprins între 12 și 36 de luni de la data emiterii, …

Forrás / sursa: https://legislatie.just.ro/Public/DetaliiDocumentAfis/313329
verzió: MONITORUL OFICIAL nr. 661 din 10 august 2026
korpuszba került: 2026-10-16
```

Results from the old law say so before anything else:

```
Articolul 7 — LEGE nr. 50 din 29 iulie 1991 (**republicată**)
!! ⚠️ HATÁLYON KÍVÜL 2026-08-25 óta — Legea 169/2026 (Codul urbanismului), art. 576 alin. (3); helyette: codul-urbanism-169-2026
```

An answer that follows the server's citation rules reads like this (written by hand from the excerpt above, not model output): *"A certificate of urbanism is
valid for 12 to 36 months from issue, as set by the issuer (Codul
urbanismului, Legea 169/2026, art. 257 alin. (15))."* Legea 50/1991, which
used to govern this, has been repealed since 2026-08-25.

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/zbencz3/jog-mcp && cd jog-mcp
uv venv && uv pip install -e .        # or: python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/jog-mcp --stats             # what the corpus holds
```

### Claude Code

```bash
claude mcp add jog -- "$PWD/.venv/bin/jog-mcp" --glossary "$PWD/glossary.sample.md"
```

### Claude Desktop

In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "jog": {
      "command": "/path/to/jog-mcp/.venv/bin/jog-mcp",
      "args": ["--glossary", "/path/to/jog-mcp/glossary.sample.md"]
    }
  }
}
```

### Over HTTP

```bash
JOG_MCP_TOKEN=$(openssl rand -hex 32) .venv/bin/jog-mcp --http --host 127.0.0.1 --port 8787
```

HTTP mode won't start without a token, and it checks the token as a bearer
token on every request. Read [SECURITY.md](SECURITY.md) before exposing it
beyond localhost.

## Hungarian queries and the glossary

The corpus is Romanian and stays Romanian, because a translation can't be
cited. Hungarian questions reach it through a glossary, which **expands** the
query: "telekkönyv" is searched as "telekkönyv carte funciară". Each
translation counts for less than a word the user actually typed.

The glossary is a two-column markdown table, passed with `--glossary`. The
repository ships `glossary.sample.md`, five generic rows that show the format.
Supply your own for real use. Without a glossary, Romanian questions work
unchanged; purely Hungarian ones reach less. The test suite measures both
cases. A test also checks every Romanian term in the glossary against the
corpus, because the statute is the authority on its own vocabulary.

## How search works

By default it's pure Python with no embeddings, no vector database and no
API key. [Meaning search](#meaning-search-optional) is an optional second
ranking, fused with this one.
`search.py` is a BM25-style keyword index with diacritic folding and a
5-character prefix stem. The stem handles Hungarian agglutination and the
dropped diacritics of fast typing. The ranking also does the following:

- **Length normalisation.** Without it, a 25k-character fee annex outranked
  the short article that actually answered the question.
- **Long-section splitting.** Long sections are split at paragraph breaks
  when indexed, never in the stored text, so `get_article` still returns the
  whole article.
- **Focused excerpts.** A long table returns its header row plus the matching
  rows. A price without its column headings can't be quoted.
- **Friendly act names.** `acts.yaml` gives each act a friendly name that
  queries can match. The official title "ORDIN nr. 16 din 7 ianuarie 2019"
  contains none of the words people search for.
- **N-gram fallback.** A character-n-gram similarity search tops up thin
  results. Its score floor was measured on this corpus: useful matches score
  0.20–0.35 and noise scores 0.06–0.12.

## Meaning search (optional)

Keyword search can't find an article that shares no word with the question,
and for a Hungarian question about Romanian law that is the usual case. With a
[Voyage AI](https://www.voyageai.com) key set, `search_law` also ranks every
article by meaning and fuses the two rankings:

```bash
export VOYAGE_API_KEY=...        # optional; without it nothing changes
.venv/bin/jog-mcp --stats        # last line says whether meaning search is on
```

- **Embeddings.** Each article is embedded once with `voyage-4-large`, with
  its act name and article heading in front of the text. Chunks are embedded
  as documents and questions as queries, because Voyage encodes the two
  differently.
- **Cache.** Vectors live in `~/.cache/jog-mcp/vectors.sqlite`, keyed by a
  hash of model and text. A corpus refresh re-embeds only the articles whose
  text changed, and vectors from two models are never compared.
- **Fusion.** Reciprocal rank fusion merges the keyword and meaning rankings
  by rank, not by score: a keyword score and a cosine similarity are not the
  same kind of number.
- **Floor.** Every query has a nearest article, so meaning hits below a
  measured similarity floor are dropped. Off-topic and gibberish queries
  scored 0.09–0.24 on this corpus and real hits 0.31 or more. A nonsense
  query still returns nothing.
- **Failure.** If Voyage can't be reached, `search_law` answers from keywords
  alone and writes Voyage's full reply to stderr.

What is sent to Voyage: the statute text, which is public, and each search
query. See [SECURITY.md](SECURITY.md) before enabling it on a server that
handles anything private.

### Measured

`eval/golden.yaml` holds 12 questions, 8 of them Hungarian, and the articles a
correct answer needs: 18 facts in all. `python -m jog_mcp.recall` checks where
each needed article ranks, with no model involved:

```bash
.venv/bin/python -m jog_mcp.recall --glossary glossary.sample.md
```

| Facts found (of 18) | top 1 | top 5 | top 10 |
|---|---|---|---|
| Keywords only | 2 | 3 | 6 |
| Meaning only | 5 | 12 | 15 |
| Fused, what `search_law` returns | 5 | 12 | 15 |

Read it with two cautions. Twelve questions is a small set: one fact is five
points, so it shows large effects and can't rank similar setups. And keywords
look weak here partly because the shipped glossary is a five-row sample; with
a full glossary the keyword ranking does better and fusion adds to it. The
questions that still fail need three or four different articles at once,
which one search can't return. A model calling the tool several times can.

## Cited answers (optional)

A model answering from `search_law` results types its own citations, and
nothing checks that the sentence before "[Legea 7/1996, art. 28]" is what
that article says. `jog_mcp.cited` uses the Claude API's citations feature
instead: it retrieves the articles for a question, sends each one as its own
document, and prints the answer with `[n]` after every cited piece and a
source list built from the citations the API attached.

```bash
uv pip install -e '.[cited]'
export ANTHROPIC_API_KEY=...     # needed; every run is billed by Anthropic
.venv/bin/python -m jog_mcp.cited "Ce este uzufructul?" --quotes
```

- **The quotes are extracted, not written.** The API copies each quoted
  passage out of the document, so it cannot be a paraphrase or an article the
  model remembered. `--quotes` prints those exact words under each source.
- **An uncited answer is asked again.** If articles were attached and the
  reply cites none of them, the question goes once more to
  `claude-sonnet-5-5`.
- **Options.** `--model` (default `claude-opus-5-5`, or `JOG_MCP_CITED_MODEL`),
  `--limit` (articles to retrieve, default 12) and `--glossary`, as for the
  server.

It answers from what one search returns, so it is only as good as that
search. Set `VOYAGE_API_KEY` as well: asked "Cât costă un extras de carte
funciară pentru informare?" with keyword search alone, it did not retrieve
the fee table and said it could not see the amount; with meaning search on,
it quoted the row (20 lei).

The limit: it retrieves once and the model cannot search again. A question
whose answer is spread over articles that one search does not return gets a
partial answer, which says what it couldn't cover. A model calling the MCP
tools can search as many times as it needs.

## Refreshing the corpus

```bash
uv pip install -e '.[fetch]'
.venv/bin/jog-mcp-fetch --check --deep   # is each doc_id the right document, and is there a newer consolidation?
.venv/bin/jog-mcp-fetch                  # fetch, rewrite only the acts whose text changed
git diff --stat acts/                    # every amendment is a reviewable diff
```

The fetcher handles two quirks of the portal, both of which fail silently:

- **An order is not the regulation it approves.** Ordin 700/2014 is three
  articles; the regulation itself is a separate document. `--check` flags an
  act that parses to suspiciously few articles.
- **Every consolidation gets a new document ID.** The portal has no link from
  the old ID to the new one. `--check --deep` compares the configured
  `alt_ids`.

A running server picks up re-fetched files on the next query, with no restart.

## Development

```bash
uv pip install -e '.[dev]'
.venv/bin/pytest
```

The 166 tests cover the parser against real portal markup, exact citation,
act-reference resolution, every repeal case (whole act, partial, agreement
with the portal's own "Abrogat." stamps) and the security properties. They
also run a question benchmark against the real corpus that checks each
question lands in the right act.

## Licence

The code is MIT; see [LICENSE](LICENSE). The texts in `acts/` are Romanian
legislation as published on the Portal Legislativ of the Ministry of Justice,
included for convenience. Check the official source before relying on any of
them.
