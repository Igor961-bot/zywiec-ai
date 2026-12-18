"""Klienci modeli przeciw atrapie transportu HTTP (bez sieci): kontrakt zapytań i odporność na awarie serwera."""
import json
import uuid

import httpx
import numpy as np
import pytest

from app.embeddings import Embedder
from app.llm_client import LLMClient, LLMError

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def llm_with(handler) -> tuple[LLMClient, list[dict]]:
    seen: list[dict] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return handler(body)

    c = LLMClient(base_url="http://llm.test/v1", model="m")
    c._http = httpx.Client(transport=httpx.MockTransport(wrapped))
    return c, seen


def ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


def msgs() -> list[dict]:
    return [{"role": "user", "content": f"test {uuid.uuid4()}"}]  # unikalny prompt: cache na dysku nie miesza testów


def test_schema_is_sent_as_response_format_json_schema_not_guided_json():
    llm, seen = llm_with(lambda b: ok('{"a": "x"}'))
    assert llm.chat_json(msgs(), SCHEMA) == {"a": "x"}
    rf = seen[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == SCHEMA and "guided_json" not in seen[0]


def test_falls_back_to_json_object_when_server_rejects_json_schema():
    def handler(b):
        return httpx.Response(400, text="unsupported") if b["response_format"]["type"] == "json_schema" else ok('{"a": "x"}')

    llm, seen = llm_with(handler)
    assert llm.chat_json(msgs(), SCHEMA) == {"a": "x"}
    assert [s["response_format"]["type"] for s in seen] == ["json_schema", "json_object"]


def test_invalid_json_is_not_cached_and_is_retried_once():
    replies = iter(['{"a": "zły "cudzysłów" tu"}', '{"a": "dobry"}'])
    llm, seen = llm_with(lambda b: ok(next(replies)))
    messages = msgs()
    assert llm.chat_json(messages, SCHEMA, cache=True) == {"a": "dobry"}
    assert seen[1]["temperature"] > 0                       # ponowna próba nie jest deterministyczna kopią błędu
    llm2, seen2 = llm_with(lambda b: ok('{"a": "z serwera"}'))
    assert llm2.chat_json(messages, SCHEMA, cache=True) == {"a": "z serwera"}  # zła odpowiedź nie zalegała w cache
    assert len(seen2) == 1


def test_valid_json_is_cached_and_not_requested_twice():
    llm, seen = llm_with(lambda b: ok('{"a": "x"}'))
    messages = msgs()
    llm.chat_json(messages, SCHEMA, cache=True)
    llm.chat_json(messages, SCHEMA, cache=True)
    assert len(seen) == 1 and llm.snapshot()["cache_hits"] == 1


def test_persistently_invalid_json_raises_clear_error():
    llm, _ = llm_with(lambda b: ok("to nie jest json"))
    with pytest.raises(LLMError, match="poprawnego JSON"):
        llm.chat_json(msgs(), SCHEMA)


def embedder_with(handler) -> tuple[Embedder, list[list[str]]]:
    batches: list[list[str]] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        inp = json.loads(request.content)["input"]
        batches.append(inp)
        return handler(inp)

    e = Embedder(base_url="http://emb.test/v1", model=f"e5-{uuid.uuid4()}")  # unikalny model = osobny klucz cache
    e._http = httpx.Client(transport=httpx.MockTransport(wrapped))
    return e, batches


def vectors(inp: list[str]) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(inp))]})


def test_batches_are_small_and_vectors_are_normalized():
    e, batches = embedder_with(vectors)
    out = e.embed_passages([f"tekst {i}" for i in range(20)])
    assert max(map(len, batches)) <= 8 and out.shape == (20, 2)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_progress_is_cached_per_batch_so_a_crashed_run_resumes():
    state = {"n": 0}

    def flaky(inp):
        state["n"] += 1
        return vectors(inp) if state["n"] <= 2 else httpx.Response(400, json={"error": {"message": "EngineCore encountered an issue."}})

    e, batches = embedder_with(flaky)
    texts = [f"akapit {i}" for i in range(24)]
    with pytest.raises(LLMError, match="awarię silnika"):
        e.embed_passages(texts)
    assert len(batches) == 3                                 # po awarii silnika nie ma lawiny pojedynczych zapytań
    healthy, batches2 = embedder_with(vectors)
    healthy.model = e.model                                  # ten sam model => ten sam cache
    healthy.embed_passages(texts)
    assert sum(map(len, batches2)) == 8                      # dwie ukończone partie (16 tekstów) nie są liczone drugi raz


def test_overlong_text_is_truncated_and_retried():
    calls = []

    def handler(inp):
        calls.append(inp)
        if len(inp) > 1:
            return httpx.Response(400, json={"error": {"message": "maximum context length is 512 tokens"}})
        return httpx.Response(400, json={"error": {"message": "maximum context length is 512 tokens"}}) if len(inp[0]) > 100 else vectors(inp)

    e, _ = embedder_with(handler)
    out = e.embed_passages(["a" * 400, "b" * 50])
    assert out.shape == (2, 2) and e.stats["truncated"] >= 1
