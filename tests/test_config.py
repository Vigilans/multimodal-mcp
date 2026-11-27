"""A model's endpoint defaults to its provider's, and capabilities, omni validation and connections follow it."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import multimodal_mcp.server as server_module
from multimodal_mcp.catalog import api_notes, prompt_guides
from multimodal_mcp.config import Config
from multimodal_mcp.endpoints import api_root, ark, connect, openai, systemone, vllm


def gateway(models: dict) -> Config:
    return Config.model_validate(
        {
            "providers": {"gateway": {"endpoint": "openai", "api_key": "fixture", "base_url": "http://127.0.0.1:9"}},
            "models": models,
        }
    )


def test_model_endpoint_defaults_to_provider_and_override_selects_its_capabilities():
    config = gateway(
        {
            "image": [
                {"provider": "gateway", "model": "gpt-image-2.5-flare"},
                {"provider": "gateway", "endpoint": "ark", "model": "doubao-seedream-5-0-pro"},
            ]
        }
    )
    flare, seedream = config.models["image"]
    assert flare.endpoint == "openai"
    assert "mask" in flare.capabilities
    assert seedream.endpoint == "ark"
    assert seedream.capabilities == ["generate", "edit", "reference"]


def test_omni_models_take_chat_completions_capabilities_on_any_endpoint():
    config = Config.model_validate(
        {
            "providers": {
                "ark": {"endpoint": "ark", "api_key": "fixture"},
                "gemini": {"endpoint": "gemini", "api_key": "fixture"},
            },
            "models": {
                "omni": [
                    {"provider": "ark", "model": "doubao-seed-2.1-lite"},
                    {"provider": "ark", "model": "doubao-seed-2-1-pro-260915"},
                    {"provider": "gemini", "model": "gemini-3.8-flash"},
                    {"provider": "gemini", "model": "gemini-4-carbon"},
                    {"provider": "gemini", "model": "gemini-4-neon"},
                    {"provider": "gemini", "model": "gemini-4-hydrogen"},
                    {"provider": "gemini", "model": "gemini-4-xenon"},
                ],
                "decision": [
                    {"provider": "ark", "model": "doubao-seed-2.1-lite"},
                    {"provider": "ark", "endpoint": "ark/systemone", "model": "doubao-seed-2-1-lite-260915"},
                ],
            },
        }
    )
    assert [model.capabilities for model in config.models["omni"]] == [
        ["image", "audio"],
        ["image"],
        ["image", "audio"],
        ["image", "audio"],
        ["image", "audio"],
        ["image", "audio"],
        ["image", "audio"],
    ]
    assert "flash" in config.models["omni"][2].description.lower()
    assert "flash" in config.models["omni"][5].description.lower()
    assert config.models["omni"][3].description == ""
    assert [model.capabilities for model in config.models["decision"]] == [["image", "audio", "video"]] * 2


def test_model_names_are_qualified_only_within_a_category():
    providers = {"openai": {"endpoint": "openai", "api_key": "fixture"}, "gateway": {"endpoint": "openai", "api_key": "fixture"}}
    clef = {"provider": "openai", "model": "Cloudflare/clef-omni"}
    config = Config.model_validate(
        {"providers": providers, "models": {"omni": [clef, clef | {"provider": "gateway"}], "decision": [clef]}}
    )
    named = config.named()
    assert list(named["omni"]) == ["openai/Cloudflare/clef-omni", "gateway/Cloudflare/clef-omni"]
    assert list(named["decision"]) == ["Cloudflare/clef-omni"]
    with pytest.raises(ValueError, match="name one of Cloudflare/clef-omni"):
        Config.model_validate(
            {"providers": providers, "models": {"decision": [clef]}, "defaults": {"decision": "openai/Cloudflare/clef-omni"}}
        )


def test_server_connects_once_per_provider_and_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(server_module, "connect", lambda endpoint, base_url, key: calls.append((endpoint, base_url)))
    config = gateway(
        {
            "image": [
                {"provider": "gateway", "model": "gpt-image-2.5-flare"},
                {"provider": "gateway", "model": "gpt-image-2.5-sunburst"},
                {"provider": "gateway", "endpoint": "ark", "model": "doubao-seedream-5-0-pro"},
            ]
        }
    )
    server_module.build(config)
    assert sorted(calls) == [("ark", "http://127.0.0.1:9"), ("openai", "http://127.0.0.1:9")]


def router(models: dict) -> Config:
    endpoints = {"openai": "http://127.0.0.1:9/openai/v1", "ark": "http://127.0.0.1:9/ark/api/v3"}
    return Config.model_validate(
        {"providers": {"router": {"endpoints": endpoints, "api_key": "fixture"}}, "models": models}
    )


def test_server_connects_each_endpoint_at_its_base_url(monkeypatch):
    calls = []
    monkeypatch.setattr(server_module, "connect", lambda endpoint, base_url, key: calls.append((endpoint, base_url)))
    config = router(
        {
            "image": [
                {"provider": "router", "endpoint": "openai", "model": "gpt-image-2.5-flare"},
                {"provider": "router", "endpoint": "ark", "model": "doubao-seedream-5-0-pro"},
            ]
        }
    )
    server_module.build(config)
    assert sorted(calls) == [("ark", "http://127.0.0.1:9/ark/api/v3"), ("openai", "http://127.0.0.1:9/openai/v1")]


@pytest.mark.parametrize("endpoint", [None, "minimax"])
def test_model_of_an_endpoints_provider_names_one_of_its_endpoints(endpoint):
    with pytest.raises(ValueError, match=r"models\.image\[0\]\.endpoint: name one of provider 'router'"):
        router({"image": [{"provider": "router", "endpoint": endpoint, "model": "fixture", "capabilities": []}]})


@pytest.mark.parametrize(
    ("provider", "error"),
    [
        ({"api_key": "fixture"}, "exactly one of endpoint or endpoints"),
        ({"endpoint": "openai", "endpoints": {"ark": "http://127.0.0.1:9"}, "api_key": "fixture"}, "exactly one"),
        ({"endpoints": {"ark": "http://127.0.0.1:9"}, "base_url": "http://127.0.0.1:9", "api_key": "fixture"}, "drop"),
    ],
)
def test_provider_sets_endpoint_or_endpoints(provider, error):
    with pytest.raises(ValueError, match=error):
        Config.model_validate({"providers": {"router": provider}})


@pytest.mark.parametrize(
    ("endpoint", "base_url", "root"),
    [
        ("openai", "https://gateway.example.com", "https://gateway.example.com/v1"),
        ("gemini", "https://gateway.example.com/", "https://gateway.example.com/v1beta"),
        ("ark", "https://gateway.example.com", "https://gateway.example.com/api/v3"),
        ("minimax", "https://gateway.example.com", "https://gateway.example.com"),
        ("ark", "https://gateway.example.com/api/v3/plan", "https://gateway.example.com/api/v3/plan"),
        ("openai", None, None),
        ("vllm/openai", None, None),
        ("systemone", None, None),
        ("systemone", "https://gateway.example.com", "https://gateway.example.com/v1"),
        ("vllm/systemone", None, None),
        ("ark/systemone", "https://gateway.example.com", "https://gateway.example.com/api/v1"),
        ("vllm/openai", "https://gateway.example.com/custom", "https://gateway.example.com/custom"),
    ],
)
def test_api_root_completes_only_a_url_without_a_path(endpoint, base_url, root):
    assert api_root(endpoint, base_url) == root


@pytest.mark.parametrize("endpoint", ["systemone", "vllm/systemone", "ark/systemone"])
def test_systemone_only_serves_decision_models(endpoint):
    with pytest.raises(ValueError, match="serves only decision models"):
        gateway({"image": [{"provider": "gateway", "endpoint": endpoint, "model": "test", "capabilities": []}]})
    with pytest.raises(ValueError, match="serves only decision models"):
        gateway({"omni": [{"provider": "gateway", "endpoint": endpoint, "model": "test", "capabilities": []}]})


@pytest.mark.anyio
@pytest.mark.parametrize("protocol, owner, adapter, attr, official", [
    ("openai", openai.Endpoint, vllm.OpenAIEndpoint, "client", "gpt-luna-preview"),
    ("systemone", systemone.Endpoint, vllm.SystemOneEndpoint, "http", "jev-preview"),
])
async def test_direct_gateway_reuses_client_and_explicit_vllm_defaults_to_localhost(monkeypatch, protocol, owner, adapter, attr, official):
    gateway = owner("https://gateway.invalid/v1", "fixture")
    local = connect(f"vllm/{protocol}", None, "fixture")
    gateway_client = getattr(gateway, attr)
    local_client = getattr(local, attr)
    response = {"answers": []} if protocol == "openai" else httpx.Response(200, json={"answers": {}})
    monkeypatch.setattr(gateway_client, "post", AsyncMock(return_value=response))
    args = ({"q": {"type": "noul", "instructions": "Is it present?"}}, {"id": 1}, [], 0, None)

    def vllm_view():
        return gateway.vllm if protocol == "openai" else gateway.dialects.get("vllm/systemone")

    try:
        await gateway.decide(official, *args)
        assert vllm_view() is None
        await gateway.decide("Cloudflare/clef-omni", *args)
        view = vllm_view()
        assert isinstance(view, adapter) and getattr(view, attr) is gateway_client
        await gateway.decide("LiquidAI/d1-3B", *args)
        assert vllm_view() is view
        assert isinstance(local, adapter) and str(local_client.base_url).rstrip("/") == "http://localhost:8000/v1"
    finally:
        if protocol == "openai":
            await gateway_client.close()
            await local_client.close()
        else:
            await gateway_client.aclose()
            await local_client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("endpoint, attr", [("systemone", "http"), ("ark", "media")])
async def test_gateway_sends_doubao_decisions_through_an_ark_view_of_its_client(monkeypatch, endpoint, attr):
    gateway = connect(endpoint, "https://gateway.invalid", "fixture")
    client = getattr(gateway, attr)
    monkeypatch.setattr(client, "post", AsyncMock(return_value=httpx.Response(200, json={"answers": {}})))
    try:
        await gateway.decide("doubao-seed-2-1-lite-260915", {"q": {"type": "noul", "instructions": "Is it present?"}}, "x", [], 0, None)
        view = gateway.dialects["ark/systemone"] if endpoint == "systemone" else gateway.systemone
        assert isinstance(view, ark.SystemOneEndpoint) and view.http is client
    finally:
        await client.aclose()


@pytest.mark.anyio
async def test_shared_gateway_video_adds_frame_indices_only_for_vllm(tmp_path, monkeypatch):
    image = tmp_path / "frame.png"
    image.write_bytes(b"frame")
    gateway = connect("openai", "https://gateway.invalid", "fixture")
    post = AsyncMock(return_value={"id": "job"})
    monkeypatch.setattr(gateway.client, "post", post)
    try:
        for model in ("gateway/gpt-video", "gateway/veo-preview", "MiniMaxAI/MiniMax-H3"):
            await gateway.generate_video(model, "prompt", first_frame=str(image), last_frame=None, images=None,
                                         videos=None, audios=None, aspect_ratio=None, size=None, resolution=None,
                                         seconds=None, options=None)
        native, cloud, local = post.await_args_list
        assert "extra_params" not in native.kwargs["body"]
        assert "extra_params" not in cloud.kwargs["body"]
        assert json.loads(local.kwargs["body"]["extra_params"]) == {"task": "fl2va", "frame_indices": [0]}
        assert native.kwargs["files"] == local.kwargs["files"]
    finally:
        await gateway.client.close()


@pytest.mark.parametrize("endpoint, model, limit", [
    ("vllm/openai", "gateway/gpt-luna-preview", "1-64 questions"),
    ("vllm/systemone", "typesafe/jev-1.14.0", "64 questions"),
])
def test_explicit_dialect_inherits_only_official_capabilities(endpoint, model, limit):
    config = gateway({"decision": [{"provider": "gateway", "endpoint": endpoint, "model": model}]})
    assert config.models["decision"][0].capabilities == ["image"]
    *tables, entry = api_notes.scopes(endpoint, model, "decision")
    assert entry == {"capabilities": ["image"]}
    assert limit in " ".join(tables[-1]["decision"])


def test_uncatalogued_media_model_uses_shared_gateway_notes():
    assert api_notes.scopes("openai", "local/unknown", "asr") == (api_notes.API_NOTES["openai"], {})


@pytest.mark.anyio
async def test_gateway_audio_aliases_forward_hotwords_and_reference_audio(tmp_path, monkeypatch):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")
    gateway = connect("openai", "https://gateway.invalid", "fixture")
    transcribe = AsyncMock(return_value=SimpleNamespace(text='{"text":"ok"}'))
    synthesize = AsyncMock(return_value=SimpleNamespace(content=b"audio"))
    monkeypatch.setattr(gateway.client.audio.transcriptions.with_raw_response, "create", transcribe)
    monkeypatch.setattr(gateway.client.audio.speech.with_raw_response, "create", synthesize)
    try:
        await gateway.transcribe("whisper-1", str(audio), timestamps=None, speakers=False, language=None,
                                 prompt=None, hotwords=["Ada", "Eve"], options=None)
        await gateway.synthesize("tts-1", "Hello", voice=None, reference_audio=str(audio), instructions=None,
                                 response_format=None, speed=None, timestamps=False, options=None)
        assert transcribe.await_args.kwargs["extra_body"] == {"hotwords": "Ada,Eve"}
        assert synthesize.await_args.kwargs["extra_body"] == {"ref_audio": "data:audio/wav;base64,YXVkaW8="}
    finally:
        await gateway.client.close()


@pytest.mark.parametrize("model", ["doubao-seedream-5-5-261028", "doubao-seedream-5.5", "dola-seedream-5-5-261028"])
def test_seedream_5_5_resolves_ark_capabilities_notes_and_prompt_guide(model):
    config = gateway({"image": [{"provider": "gateway", "endpoint": "ark", "model": model}]})
    assert config.models["image"][0].capabilities == ["generate", "edit", "reference"]
    rules = " ".join(api_notes.scopes("ark", model, "image")[-1]["image"])
    assert "background" in rules and "png" in rules
    assert prompt_guides.family("image", model) == "seedream"


def test_default_description_fills_from_api_notes_and_respects_user_override():
    config = gateway(
        {
            "image": [
                {"provider": "gateway", "model": "gpt-image-2.6-sunburst"},
                {"provider": "gateway", "model": "gpt-image-2.6-flare"},
                {"provider": "gateway", "model": "gpt-image-2.5-sunburst"},
                {"provider": "gateway", "model": "gpt-image-2.5-flare", "description": "Custom override"},
                {"provider": "gateway", "endpoint": "ark", "model": "doubao-seedream-5.0-flash"},
            ],
            "video": [
                {"provider": "gateway", "endpoint": "ark", "model": "doubao-seedance-2-5-flash"},
                {"provider": "gateway", "endpoint": "ark", "model": "doubao-seedance-2-0-mini"},
            ],
            "asr": [{"provider": "gateway", "model": "whisper-1"}],
        }
    )
    sunburst26, flare26, sunburst, flare, seedream_flash = config.models["image"]
    assert "gpt-image-2.6" in sunburst26.description.lower() and "svg" in sunburst26.description.lower()
    assert "faster" in flare26.description.lower() and "gpt-image-2.6" in flare26.description.lower()
    assert "complexity" in " ".join(api_notes.scopes("openai", "gpt-image-2.6-sunburst", "image")[-1]["image"])
    assert prompt_guides.family("image", "gpt-image-2.6-flare") == "gpt-image"
    assert "precision" in sunburst.description.lower()
    assert flare.description == "Custom override"
    assert "faster" in seedream_flash.description.lower()
    assert "faster" in config.models["video"][0].description.lower()
    assert "lower-cost" in config.models["video"][1].description.lower()
    assert config.models["asr"][0].description == ""


@pytest.mark.parametrize(
    ("model", "family", "expected"),
    [
        ("doubao-seedance-2-0-260128", "seedance-2-0", "1080p or 4k"),
        ("doubao-seedance-2.0-fast", "seedance-2-0", "1080p and 4k are unsupported"),
        ("doubao-seedance-2-0-mini-260615", "seedance-2-0", "1080p and 4k are unsupported"),
        ("doubao-seedance-2.5", "seedance-2-5", "Draft mode"),
        ("doubao-seedance-2-5-flash-261115", "seedance-2-5", "1080p, 4k and draft mode are unsupported"),
        ("doubao-seedance-2.5-flash", "seedance-2-5", "up to 10 images"),
    ],
)
def test_seedance_models_resolve_ark_capabilities_notes_and_prompt_guide(model, family, expected):
    config = gateway({"video": [{"provider": "gateway", "endpoint": "ark", "model": model}]})
    assert config.models["video"][0].capabilities == ["text", "frames", "reference"]
    tables = api_notes.scopes("ark", model, "video")
    assert "return_last_frame" in " ".join(tables[0]["generate_video"])
    assert expected in " ".join(tables[-1]["generate_video"])
    assert prompt_guides.family("video", model) == family


@pytest.mark.anyio
async def test_ark_get_video_returns_output_format_suffix(monkeypatch):
    import multimodal_mcp.endpoints.ark as ark_module

    ark = connect("ark", "https://gateway.invalid", "fixture")
    monkeypatch.setattr(ark_module, "download", AsyncMock(return_value=b"movdata"))
    monkeypatch.setattr(
        ark.media,
        "get",
        AsyncMock(
            side_effect=[
                httpx.Response(
                    200,
                    json={"status": "succeeded", "output_format": "mov", "content": {"video_url": "https://cdn.invalid/a.mov"}},
                ),
                httpx.Response(
                    200,
                    json={"status": "succeeded", "content": {"video_url": "https://cdn.invalid/a.mp4"}},
                ),
            ]
        ),
    )
    try:
        _, status1, data1, suffix1 = await ark.get_video("doubao-seedance-2-5-260628", "task-1")
        _, status2, data2, suffix2 = await ark.get_video("doubao-seedance-2-5-260628", "task-2")
        assert (status1, data1, suffix1) == ("completed", b"movdata", "mov")
        assert (status2, data2, suffix2) == ("completed", b"movdata", "mp4")
    finally:
        await ark.media.aclose()


@pytest.mark.anyio
async def test_ark_image_infers_png_suffix_when_output_format_is_omitted(monkeypatch):
    ark = connect("ark", "https://gateway.invalid", "fixture")
    png = b"\x89PNG\r\n\x1a\nrest"
    jpeg = b"\xff\xd8\xffrest"
    response = httpx.Response(
        200,
        json={"data": [{"b64_json": base64.b64encode(png).decode()}, {"b64_json": base64.b64encode(jpeg).decode()}]},
    )
    monkeypatch.setattr(ark.media, "post", AsyncMock(return_value=response))
    try:
        outputs = await ark.generate_image(
            "doubao-seedream-5-5-261028", "a sticker", images=None, mask=None, size=None, quality=None, options=None
        )
        assert outputs == [(png, "png"), (jpeg, "jpeg")]
    finally:
        await ark.media.aclose()


@pytest.mark.parametrize(
    ("endpoint", "model", "expected"),
    [
        ("openai", "qwen3.8-27b", ["image"]),
        ("openai", "qwen3.8-27b-8bit", ["image"]),
        ("openai", "nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2", ["image"]),
        ("openai", "Qwen/Qwen3.6-35B-A3B-FP8", ["image"]),
        ("openai", "Qwen/Qwen3.5-27B-GPTQ-Int4", ["image"]),
        ("openai", "google/gemma-4-26B-A4B-it-FP8", ["image"]),
        ("openai", "Qwen/Qwen3.8-2.4T-A95B-FP8", []),
        ("systemone", "qwen3.8-27b-8bit", ["image"]),
        ("systemone", "Qwen/Qwen3.8-2.4T-A95B", []),
        ("systemone", "LiquidAI/d1-3B-FP8", ["image"]),
        ("systemone", "Cloudflare/clef-omni-AWQ", ["image", "audio", "video"]),
        ("systemone", "Cloudflare/clef-flash-8bit", ["image", "video"]),
    ],
)
def test_vllm_entries_match_quantized_and_finetuned_derivatives(endpoint, model, expected):
    config = Config.model_validate(
        {
            "providers": {"gateway": {"endpoint": endpoint, "api_key": "fixture", "base_url": "http://127.0.0.1:9"}},
            "models": {"decision": [{"provider": "gateway", "model": model}]},
        }
    )
    assert config.models["decision"][0].capabilities == expected


def test_vllm_prefix_match_respects_boundaries_and_does_not_apply_to_cloud_endpoints():
    assert api_notes.scopes("openai", "IndexTeam/IndexTTS-2.5-FP8", "tts")[-1]["description"].startswith("IndexTTS-2.5")
    assert api_notes.scopes("openai", "IndexTeam/IndexTTS-2-FP8", "tts")[-1]["description"].startswith("IndexTTS-2 ")
    assert api_notes.scopes("openai", "Qwen/Qwen-Image-2.1-FP8", "image")[-1]["capabilities"] == ["generate", "edit", "reference"]
    assert api_notes.scopes("ark", "doubao-seedance-2-5-unknown", "video")[-1] == {}


@pytest.mark.anyio
async def test_openai_image_falls_back_to_requested_output_format(monkeypatch):
    endpoint = connect("openai", "https://gateway.invalid", "fixture")
    svg = b"<svg/>"
    response = SimpleNamespace(output_format=None, data=[SimpleNamespace(b64_json=base64.b64encode(svg).decode(), url=None)])
    monkeypatch.setattr(endpoint.client.images, "generate", AsyncMock(return_value=response))
    try:
        outputs = await endpoint.generate_image(
            "gpt-image-2.6-sunburst", "an icon", images=None, mask=None, size=None, quality=None, options={"output_format": "svg"}
        )
        assert outputs == [(svg, "svg")]
    finally:
        await endpoint.client.close()
