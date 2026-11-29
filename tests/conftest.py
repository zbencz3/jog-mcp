import pytest


@pytest.fixture(autouse=True)
def no_voyage_key(monkeypatch):
    """Tests never reach the embedding service: a key in the developer's
    shell must not switch meaning search on behind a test's back."""
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
