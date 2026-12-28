"""LLM client: backends, retries and response parsing."""

import json

import pytest

import config
from core import llm as llm_module
from core.backends import OllamaBackend, VLLMBackend
from core.llm import LLM, LLMSetupError
from core.schemas import FinalSynthesis
from rag.embeddings.ollama_embedder import OllamaEmbedder

GOOD = {"final_summary": "s", "accepted_findings": ["f"], "rejected_findings": [],
        "unresolved_points": [], "recommended_next_steps": []}


def test_vllm_works_without_key_and_never_uses_the_openai_key(monkeypatch):
    monkeypatch.setattr(config, "VLLM_API_KEY", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    VLLMBackend()
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    assert VLLMBackend()._client.api_key != "private-key"


def test_ollama_context_window_is_requested(monkeypatch):
    backend, seen = OllamaBackend(), {}

    def chat(**kw):
        seen.update(kw)
        return {"message": {"content": "ok"}}

    monkeypatch.setattr(backend._client, "chat", chat)
    backend.chat([], 0.1, 100)
    assert seen["options"]["num_ctx"] == config.LLM_NUM_CTX


def test_embedder_uses_configured_host(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://gpu-box:11434")
    assert "gpu-box" in str(OllamaEmbedder()._client._client.base_url)


class Scripted:
    model = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, **_):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def make_llm(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)

    def make(*replies):
        client = LLM()
        client._backend = Scripted(*replies)
        return client
    return make


class HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("status", [401, 403, 404])
def test_setup_errors_stop_immediately(make_llm, status):
    client = make_llm(HTTPError(status), "never reached")
    with pytest.raises(LLMSetupError):
        client.generate("p")
    assert client._backend.calls == 1


def test_transient_errors_are_retried(make_llm):
    assert make_llm(HTTPError(503), OSError("reset"), "ok").generate("p") == "ok"


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "```json {} ```", "Here you go: {} Done."])
def test_json_is_found(wrap):
    raw = wrap.replace("{}", json.dumps(GOOD))
    assert LLM._parse_response(raw, FinalSynthesis).final_summary == "s"


def test_echoed_example_is_not_an_answer():
    echo = json.dumps(LLM._build_example(FinalSynthesis))
    with pytest.raises(ValueError):
        LLM._parse_response(echo, FinalSynthesis)
    # a real answer next to the echo still wins, in either order
    for raw in (echo + json.dumps(GOOD), json.dumps(GOOD) + echo):
        assert LLM._parse_response(raw, FinalSynthesis).final_summary == "s"
