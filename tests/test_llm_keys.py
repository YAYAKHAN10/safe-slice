"""GroqLLM falls back to the next API key when the active one is rate-limited or invalid."""
from types import SimpleNamespace

import pytest

from safeslice import agent
from safeslice.agent import GroqLLM, groq_keys

RATE_LIMIT = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model on tokens per day (TPD): "
              "Limit 200000, Used 199401, Requested 900. Please try again in 1h7m12.5s.', 'code': 'rate_limit_exceeded'}}")


class FakeClient:
    def __init__(self, error: str | None = None):
        self.error, self.calls = error, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        if self.error:
            raise Exception(self.error)
        msg = SimpleNamespace(content='{"ok": 1}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=10))


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(agent.time, "sleep", lambda s: slept.append(s))
    return slept


def make(monkeypatch, clients):
    monkeypatch.setenv("GROQ_API_KEY", "k1")
    for i in range(2, len(clients) + 1):
        monkeypatch.setenv(f"GROQ_API_KEY_{i}", f"k{i}")
    llm = GroqLLM("test-model", min_interval=0)
    assert len(llm.clients) == len(clients)
    llm.clients = clients
    return llm


def test_key_order(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "a")
    monkeypatch.setenv("GROQ_API_KEY_2", "b")
    monkeypatch.setenv("GROQ_API_KEY_3", "c")
    assert groq_keys() == ["a", "b", "c"]


def test_switches_to_second_key_on_rate_limit(monkeypatch, no_sleep):
    first, second = FakeClient(RATE_LIMIT), FakeClient()
    llm = make(monkeypatch, [first, second])
    out, _, cached = llm("sys", "user", "k")
    assert out == {"ok": 1} and not cached
    assert (first.calls, second.calls, llm.active) == (1, 1, 1)
    assert not no_sleep                       # no waiting: the second key was free
    assert llm.ready_at[0] > agent.time.time() + 3600   # parsed "1h7m12.5s"


def test_skips_invalid_key(monkeypatch, no_sleep):
    bad, good = FakeClient("Error code: 401 - {'error': {'code': 'invalid_api_key'}}"), FakeClient()
    llm = make(monkeypatch, [bad, good])
    assert llm("sys", "user", "k")[0] == {"ok": 1}
    assert llm.active == 1 and llm.ready_at[0] == float("inf")
