"""Meaning-based retrieval for the law corpus: Voyage embeddings, cached.

Optional. Without `VOYAGE_API_KEY` the server is what it always was: keyword
search, no network, no key. With it, `search_law` fuses the keyword ranking
with a meaning ranking (see `retrieve.search`).

Why it exists: on a set of real questions, most of the articles a correct
answer needs ranked far below the top results in the keyword index — a
Hungarian question and the Romanian article that answers it share no words,
and no re-ranking repairs that. An embedding compares what the two texts are
ABOUT. `python -m jog_mcp.recall` measures the difference.

What is sent to Voyage: the statute chunks (public law) and the text of each
search query. Nothing else leaves the machine.

How it stays current: every vector is stored under a hash of (model, input
type, text). `sync()` embeds only the chunks that have no vector yet, so a
refresh that changes 75 articles costs 75 embeddings, and a different model
is simply a different set of hashes — vectors from two models are never
compared. Queries are cached the same way, so re-running an eval costs
nothing and gives the same ranking.

Standard library only: urllib and sqlite3.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import json
import threading
import time
import urllib.error
import urllib.request
from array import array
from operator import mul

URL = "https://api.voyageai.com/v1/embeddings"
# voyage-4-large found clearly more of the needed articles than voyage-4 once
# past the first five results; see the README for the measured numbers.
MODEL = "voyage-4-large"
BATCH_CHARS = 200_000     # per request; a chunk is at most ~5k characters
BATCH_ITEMS = 100
# Fusion settings. 60 is the conventional k; on the evaluation questions a
# smaller k (rank 1 counts for more) and vectors weighted 2:1 over keywords
# scored a few facts better. A set that small cannot tell 2:1 from 3:1 — do
# not tune these further until the question set has grown.
RRF_K = 10
VECTOR_WEIGHT = 2.0
POOL = 100                # how deep the vector list goes before fusion
# Every query has a nearest article, including "pizza recipe". The floor is
# what keeps the promise that a nonsense query returns nothing: measured with
# voyage-4-large on this corpus, the best hit for off-topic and gibberish
# queries scored 0.09-0.24, and every needed article that real questions
# found scored 0.31 or more.
MIN_SIM = 0.27


class EmbedError(RuntimeError):
    """Voyage refused or could not be reached. Carries status and body."""


def _hash(model: str, input_type: str, text: str) -> str:
    return hashlib.sha256(f"{model}\0{input_type}\0{text}".encode()).hexdigest()


def embed(texts: list, key: str, model: str = MODEL,
          input_type: str = "document") -> list:
    """One request. `input_type` matters: Voyage encodes a short question and
    a long passage differently, and embedding the corpus as queries works but
    quietly costs quality."""
    body = json.dumps({"input": texts, "model": model,
                       "input_type": input_type}).encode()
    for attempt in range(6):
        req = urllib.request.Request(URL, data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())["data"]
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            detail = e.read().decode("utf-8", "replace")
            raise EmbedError(f"Voyage HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            raise EmbedError(f"Voyage unreachable: {type(e).__name__}: {e}") from e
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
    raise EmbedError("Voyage rate limit: still 429 after 6 attempts")


class Store:
    """hash -> vector, in one sqlite file in the cache directory."""

    def __init__(self, path: str):
        # An HTTP server answers on worker threads; LawVectors serialises access.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vec "
                        "(hash TEXT PRIMARY KEY, model TEXT, v BLOB)")

    def get(self, h: str):
        row = self.db.execute("SELECT v FROM vec WHERE hash = ?", (h,)).fetchone()
        if row is None:
            return None
        v = array("f")
        v.frombytes(row[0])
        return v

    def put(self, h: str, model: str, vec: list) -> None:
        self.db.execute("INSERT OR REPLACE INTO vec VALUES (?, ?, ?)",
                        (h, model, array("f", vec).tobytes()))

    def commit(self) -> None:
        self.db.commit()


def chunk_text(chunk: dict, act_name: str = "") -> str:
    """What is embedded for one chunk: the act's name and the article heading
    in front of the text. A later piece of a long article otherwise says
    "(7) Termenul prevăzut la alin. (5)…" with nothing to say which law or
    which article it belongs to."""
    head = " — ".join(x for x in (act_name, chunk.get("title"), chunk.get("heading")) if x)
    return f"{head}\n{chunk['text']}"


class VectorIndex:
    def __init__(self, chunks: list, store: Store, key: str, model: str = MODEL,
                 names: dict | None = None):
        """`chunks` are search.Index chunks; `names` maps a chunk path to the
        act's friendly name."""
        self.store, self.key, self.model = store, key, model
        self.texts = [chunk_text(c, (names or {}).get(c["path"], "")) for c in chunks]
        self.hashes = [_hash(model, "document", t) for t in self.texts]
        self.vecs: list = [None] * len(chunks)

    def sync(self, progress=None) -> int:
        """Load every stored vector; embed the chunks that have none.
        Returns how many were embedded."""
        missing = []
        for i, h in enumerate(self.hashes):
            self.vecs[i] = self.store.get(h)
            if self.vecs[i] is None:
                missing.append(i)
        done = 0
        while done < len(missing):
            batch, size = [], 0
            for i in missing[done:]:
                if batch and (size + len(self.texts[i]) > BATCH_CHARS
                              or len(batch) >= BATCH_ITEMS):
                    break
                batch.append(i)
                size += len(self.texts[i])
            vecs = embed([self.texts[i] for i in batch], self.key, self.model)
            for i, v in zip(batch, vecs):
                self.store.put(self.hashes[i], self.model, v)
                self.vecs[i] = array("f", v)
            self.store.commit()
            done += len(batch)
            if progress:
                progress(done, len(missing))
        return len(missing)

    def query_vec(self, query: str):
        h = _hash(self.model, "query", query)
        v = self.store.get(h)
        if v is None:
            v = array("f", embed([query], self.key, self.model, "query")[0])
            self.store.put(h, self.model, list(v))
            self.store.commit()
        return v

    def search(self, query: str, limit: int = 50) -> list:
        """[(chunk index, cosine similarity)], best first. Voyage vectors are
        unit length, so the dot product IS the cosine."""
        q = self.query_vec(query)
        scored = [(sum(map(mul, q, v)), i)
                  for i, v in enumerate(self.vecs) if v is not None]
        scored.sort(reverse=True)
        return [(i, s) for s, i in scored[:limit]]


def rrf(rankings: list, weights: list | None = None, k: int = RRF_K) -> list:
    """Reciprocal rank fusion: each list votes weight/(k + rank) for its items.

    Only ranks are used, never scores — a cosine similarity and a keyword
    score are not the same kind of number and cannot be compared. An item
    that ranks well in several lists rises above one that tops a single list."""
    weights = weights or [1.0] * len(rankings)
    score: dict = {}
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking, 1):
            score[item] = score.get(item, 0.0) + w / (k + rank)
    return sorted(score, key=lambda item: -score[item])


class LawVectors:
    """Meaning search over a LawLibrary's articles, kept in step with it.

    When acts/ changes the library reloads its chunks; the next search here
    notices, and embeds whichever chunks have no stored vector."""

    def __init__(self, law, key: str, path: str, model: str = MODEL):
        self.law, self.key, self.path, self.model = law, key, path, model
        self._index = None
        self._sig = None
        self._lock = threading.Lock()

    def sync(self) -> int:
        """Bring the vectors up to date with the corpus. Returns how many
        chunks had to be embedded."""
        with self._lock:
            return self._sync()

    def _sync(self) -> int:
        self.law.refresh()
        sig = self.law.index._sig
        if self._index is not None and sig == self._sig:
            return 0
        names = {a.path: a.name for a in self.law.acts() if a.name}
        index = VectorIndex(self.law.index.chunks, Store(self.path), self.key,
                            self.model, names)
        n = index.sync()
        self._index, self._sig = index, sig
        return n

    def rows(self, query: str, limit: int = POOL, act_id: str = "") -> list:
        """The articles closest in meaning to `query`, as lawlib rows, best
        first, one row per piece of an article (search.split_long); only
        those above MIN_SIM, and only from `act_id` when given. Raises
        EmbedError if Voyage fails."""
        with self._lock:
            self._sync()
            found = self._index.search(query, limit=len(self._index.vecs))
        rows, seen = [], set()
        for i, sim in found:
            if sim < MIN_SIM or len(rows) >= limit:
                break
            c = self.law.index.chunks[i]
            if not c.get("heading"):
                continue                # the act's H1 blob is not citable
            row = self.law._decorate({**c, "score": round(sim, 3)})
            if act_id and row["act_id"] != act_id:
                continue
            key = (row["act_id"], row["article"], row["part"])
            if key not in seen:
                seen.add(key)
                row["matched_by"] = "meaning"
                rows.append(row)
        return rows


def cache_dir() -> str:
    """Where vectors are kept: $JOG_MCP_CACHE, else ~/.cache/jog-mcp. Never
    inside the corpus — the server still needs no write access to acts/."""
    return os.path.expanduser(os.environ.get("JOG_MCP_CACHE") or "~/.cache/jog-mcp")


def attach(law, key: str | None = None, model: str | None = None,
           path: str | None = None):
    """Give `law` a meaning index when a Voyage key is available
    (`VOYAGE_API_KEY`). Without one, `law.vectors` stays None and search is
    keywords only."""
    key = key or os.environ.get("VOYAGE_API_KEY", "").strip()
    if not key:
        law.vectors = None
        return law
    if path is None:
        os.makedirs(cache_dir(), exist_ok=True)
        path = os.path.join(cache_dir(), "vectors.sqlite")
    law.vectors = LawVectors(law, key, path,
                             model or os.environ.get("JOG_MCP_VOYAGE_MODEL") or MODEL)
    return law
