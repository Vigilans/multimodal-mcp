"""Decision requests and answers across six wire dialects served behind the same gateway."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from multimodal_mcp.endpoints import connect, openai

pytestmark = pytest.mark.anyio
Q = {"guard": {"type": "noul", "instructions": "Is it present?"}}
TEXT = ("/reference.txt", "text", "text/plain", "shared résumé")
IMAGE = ("/item.png", "image", "image/png", "aQ==")
TEXT_ITEM = {"file": TEXT[0], "text": TEXT[3]}
GATEWAY = "https://gateway.invalid"


@pytest.fixture
def wire(monkeypatch):
    async def call(endpoint, model, *, questions=Q, state=None, files=(), prefix=0, options=None, answers=None):
        requests = []

        async def handle(transport, request):
            body = json.loads(request.content)
            requests.append((request, body))
            native = answers(body) if callable(answers) else answers
            if native is None:
                native = [] if endpoint in ("openai", "vllm/openai") else {}
            result = {"answers": native, "usage": {"input_tokens": 7}}
            if endpoint != "gemini":
                result["model"] = model
            return httpx.Response(200, json=result)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
        monkeypatch.setattr(
            openai, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(http_client=httpx.AsyncClient(), **kwargs)
        )
        adapter = connect(endpoint, GATEWAY, "fixture")
        try:
            result = await adapter.decide(model, questions, state, files, prefix, options)
        finally:
            if endpoint in ("openai", "vllm/openai"):
                await adapter.client.close()
            elif endpoint == "ark":
                await adapter.media.aclose()
            else:
                await adapter.http.aclose()
        request, body = requests.pop()
        assert request.url.host == "gateway.invalid"
        assert request.method == "POST"
        if endpoint == "gemini":
            assert request.url.path == "/v1beta/decisions"
            assert request.headers["x-goog-api-key"] == "fixture"
        elif endpoint in ("ark", "ark/systemone"):
            assert request.url.path == "/api/v1/systemone"
            assert request.headers["authorization"] == "Bearer fixture"
            assert request.headers["ark-beta-systemone-api"] == "true"
        else:
            assert request.url.path == ("/v1/systemone" if endpoint in ("systemone", "vllm/systemone") else "/v1/decisions")
            assert request.headers["authorization"] == "Bearer fixture"
        assert body["model"] == model
        return body, request.headers, result

    return call


async def test_openai_questions_and_named_answers(wire):
    questions = {
        "guard": Q["guard"] | {"criteria": {"true": "visible", "false": "absent"}},
        "route": {"type": "choice", "instructions": "Where?", "criteria": {"L": "left", "R": "right"}},
        "size": {"type": "score", "instructions": "How large?", "criteria": ["small", "large"]},
        "sensitive": Q["guard"],
    }
    answers = [
        {"type": "refusal", "name": "sensitive"},
        {"type": "predicate", "name": "guard", "probability": 0.2},
        {
            "type": "choice",
            "name": "route",
            "choice": "L",
            "confidence": 0.75,
            "probabilities": [{"value": "L", "probability": 0.75}, {"value": "R", "probability": 0.25}],
        },
        {
            "type": "score",
            "name": "size",
            "score": 0.75,
            "confidence": 0.75,
            "probabilities": [
                {"value": 0, "label": "0", "probability": 0.25},
                {"value": 1, "label": "1", "probability": 0.75},
            ],
        },
    ]
    body, _, result = await wire(
        "openai",
        "org/gpt-5.6-luna-2026-11-01",
        state="an observation",
        questions=questions,
        options={"prompt_cache_key": "job"},
        answers=answers,
    )
    assert body["input"] == "an observation" and body["prompt_cache_key"] == "job"
    guard, route, size, _ = body["questions"]
    assert guard["name"] == "guard" and guard["type"] == "predicate"
    assert all(text in guard["instructions"] for text in ("Is it present?", "True: visible", "False: absent"))
    assert route["choices"] == [{"value": "L", "description": "left"}, {"value": "R", "description": "right"}]
    assert size["levels"] == [{"label": "0", "description": "small"}, {"label": "1", "description": "large"}]
    assert result["usage"] == {"input_tokens": 7}
    assert result["answers"] == {
        "guard": {"type": "noul", "noul": 0.2},
        "sensitive": {"type": "refusal"},
        "route": {"type": "choice", "choice": "L", "confidence": 0.75, "probabilities": {"L": 0.75, "R": 0.25}},
        "size": {
            "type": "score",
            "score": 0.75,
            "confidence": 0.75,
            "legend": {"0": "small", "1": "large"},
            "probabilities": {"0": 0.25, "1": 0.75},
        },
    }


async def test_native_openai_json_bounds(wire):
    async def part(state, files=()):
        body, _, _ = await wire("openai", "gpt-6-luna", state=state, files=files)
        return body["input"][0]["content"][0]

    within = {"s": "é" * ((256 * 1024 - 8) // 2)}
    beyond = {"s": within["s"] + "x"}
    assert await part(within) == {"type": "input_json", "data": within}
    text = await part(beyond)
    assert text["type"] == "input_text" and json.loads(text["text"]) == beyond
    scalar_list = [1, 2, 3]
    assert json.loads((await part(scalar_list))["text"]) == scalar_list
    file_part = await part(None, [(*TEXT[:3], "x" * (256 * 1024))])
    assert file_part["type"] == "input_text" and json.loads(file_part["text"])["file"] == TEXT[0]


@pytest.mark.parametrize(
    ("endpoint", "model", "block", "image_first"),
    [
        ("openai", "openai/gpt-luna-preview", "input_json", False),
        ("openai", "openai/gpt-oss-20b", "input_text", False),
        ("openai", "Qwen/Qwen3", "input_text", False),
        ("openai", "LiquidAI/d1-3B", "input_text", True),
        ("openai", "Cloudflare/clef-flash", "input_text", True),
        ("openai", "vllm-sr/d3-2026-11-01", "input_text", True),
        ("vllm/openai", "gateway/gpt-luna-preview", "input_text", False),
        ("vllm/openai", "Cloudflare/clef-omni", "input_text", True),
    ],
)
async def test_openai_gateway_dialect_and_prefix(wire, endpoint, model, block, image_first):
    body, _, _ = await wire(endpoint, model, state={"id": 2}, files=[TEXT, IMAGE], prefix=1)
    parts = body["input"][0]["content"]
    assert [p["type"] for p in parts] == (
        ["input_image", block, block] if image_first else [block, block, "input_image"]
    )
    image = parts[0] if image_first else parts[-1]
    assert image == {"type": "input_image", "image_url": "data:image/png;base64,aQ=="}
    items = [p["data"] if block == "input_json" else json.loads(p["text"]) for p in parts if p["type"] == block]
    assert items == [TEXT_ITEM, {"state": {"id": 2}}]


async def test_gemini_aliases_media_and_adjacent_text(wire):
    invalid = "large key / " * 8
    questions = {invalid: Q["guard"] | {"criteria": {"true": "visible", "false": "absent"}}, "q0": Q["guard"]}

    def answers(body):
        return {key: {"type": "noul", "noul": 0.1 * i, "confidence": 0.9} for i, key in enumerate(body["questions"], 1)}

    files = [
        TEXT,
        IMAGE,
        ("/a.wav", "audio", "audio/wav", "YQ=="),
        ("/v.mp4", "video", "video/mp4", "dg=="),
        ("/d.pdf", "pdf", "application/pdf", "ZA=="),
        TEXT,
    ]
    body, _, result = await wire(
        "gemini", "gemini-decision-1", questions=questions, state=[2], files=files, prefix=1, answers=answers
    )
    alias, valid = body["questions"]
    assert valid == "q0" and alias != valid and invalid not in body["questions"]
    assert body["questions"][alias]["criteria"] == {"true_description": "visible", "false_description": "absent"}
    assert result["answers"] == {
        invalid: {"type": "noul", "noul": 0.1, "confidence": 0.9},
        "q0": {"type": "noul", "noul": 0.2, "confidence": 0.9},
    }
    first, second, *media, last = body["input"]
    assert not second["text"].endswith("\n") and not last["text"].endswith("\n")
    assert first["type"] == second["type"] == "text" and first["text"].endswith("\n")
    assert [json.loads(part["text"]) for part in (first, second)] == [TEXT_ITEM, {"state": [2]}]
    assert media == [
        {"type": kind, "mime_type": mime, "data": data}
        for kind, (_, _, mime, data) in zip(("image", "audio", "video", "document"), files[1:])
    ]
    body, _, _ = await wire("gemini", "gemini-decision-1", state={"name": "résumé"})
    assert json.loads(body["input"]) == {"name": "résumé"}


@pytest.mark.parametrize("endpoint, model, assets", [
    ("systemone", "typesafe/jev-1.14.0", True),
    ("systemone", "Cloudflare/clef-omni", False),
    ("vllm/systemone", "typesafe/jev-1.14.0", False),
])
async def test_systemone_state_assets_and_native_media_slots(wire, endpoint, model, assets):
    state = [{"item": 2}]
    body, headers, _ = await wire(endpoint, model, state=state)
    assert body == {"model": model, "state": state, "questions": Q}
    assert "TypeSafe-Danger-Zone-Images" not in headers
    body, headers, _ = await wire(endpoint, model, state=state, files=[TEXT, IMAGE], prefix=1)
    assert body["state"][:2] == [TEXT_ITEM, {"state": state}]
    if assets:
        image = body["state"][2]
        assert image["file"] == IMAGE[0]
        assert body["assets"] == {image["image"]: {"type": "image", "format": "png", "data_base64": "aQ=="}}
        assert headers["TypeSafe-Danger-Zone-Images"] == "true" and "images" not in body
    else:
        assert "assets" not in body and body["state"] == [TEXT_ITEM, {"state": state}]
        assert body["images"] == ["data:image/png;base64,aQ=="]
        files = [IMAGE, ("/a.wav", "audio", "audio/wav", "YQ=="), ("/v.mp4", "video", "video/mp4", "dg==")]
        body, _, _ = await wire(endpoint, model, state=state, files=files)
        assert body["state"] == state and body["audio"] == ["data:audio/wav;base64,YQ=="]
        assert body["videos"] == ["data:video/mp4;base64,dg=="]
        body, _, _ = await wire(endpoint, model, files=[IMAGE])
        assert body["state"] == ""


@pytest.mark.parametrize("endpoint, model", [
    ("gemini", "gemini-decision-1"),
    ("ark", "doubao-seed-2-1-lite-260915"),
    ("ark/systemone", "doubao-seed-2-1-lite-260915"),
    ("systemone", "jev-preview"),
    ("vllm/systemone", "clef-omni"),
])
async def test_empty_noul_criteria_are_omitted(wire, endpoint, model):
    body, _, _ = await wire(endpoint, model, questions={"guard": Q["guard"] | {"criteria": {}}}, state="x")
    assert body["questions"] == Q


@pytest.mark.parametrize("endpoint", ["ark", "ark/systemone", "systemone"])
async def test_ark_systemone_state_arrays_and_inline_multimodal_parts(wire, endpoint):
    model = "doubao-seed-2-1-lite-260915"
    for state, expected in [
        ("note", "note"),
        ({"ticket": 1}, {"ticket": 1}),
        (["a", "b"], ["a", "b"]),
        ([1, 2], {"state": [1, 2]}),
        ([{"item": 1}], {"state": [{"item": 1}]}),
    ]:
        body, headers, _ = await wire(endpoint, model, state=state)
        assert body["state"] == expected and headers["ark-beta-systemone-api"] == "true"

    files = [
        TEXT,
        IMAGE,
        ("/a.wav", "audio", "audio/wav", "YQ=="),
        ("/v.mp4", "video", "video/mp4", "dg=="),
    ]
    body, _, _ = await wire(endpoint, model, state=[1, 2], files=files, prefix=1)
    assert body["state"] == [
        {"type": "text", "text": TEXT_ITEM},
        {"type": "text", "text": {"state": [1, 2]}},
        {"type": "image", "image_url": "data:image/png;base64,aQ=="},
        {"type": "audio", "audio_url": "data:audio/wav;base64,YQ=="},
        {"type": "video", "video_url": "data:video/mp4;base64,dg=="},
    ]


async def test_missing_choice_and_score_probabilities(wire):
    questions = {
        "route": {"type": "choice", "instructions": "Where?", "criteria": {"L": "left", "R": "right"}},
        "size": {"type": "score", "instructions": "How large?", "criteria": ["small", "large"]},
    }
    answers = [{"name": "route", "type": "choice", "choice": "L"},
               {"name": "size", "type": "score", "score": 1, "probabilities": None}]
    _, _, result = await wire("openai", "gpt-luna-preview", questions=questions, state="x", answers=answers)
    assert result["answers"] == {
        "route": {"type": "choice", "choice": "L"},
        "size": {"type": "score", "score": 1, "legend": {"0": "small", "1": "large"}, "probabilities": None},
    }
