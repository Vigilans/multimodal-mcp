"""A model's endpoint defaults to its provider's, and capabilities, omni validation and connections follow it."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import multimodal_mcp.server as server_module
from multimodal_mcp.catalog import api_notes
from multimodal_mcp.config import Config
from multimodal_mcp.endpoints import api_root, connect, vllm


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


def test_omni_model_needs_openai_endpoint():
    with pytest.raises(ValueError, match=r"models\.omni\[0\]\.endpoint"):
        gateway({"omni": [{"provider": "gateway", "endpoint": "ark", "model": "fixture-omni", "capabilities": []}]})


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
        ("vllm/openai", "https://gateway.example.com/custom", "https://gateway.example.com/custom"),
    ],
)
def test_api_root_completes_only_a_url_without_a_path(endpoint, base_url, root):
    assert api_root(endpoint, base_url) == root


@pytest.mark.anyio
async def test_shared_gateway_video_adds_frame_indices_only_for_vllm(tmp_path, monkeypatch):
    image = tmp_path / "frame.png"
    image.write_bytes(b"frame")
    gateway = connect("openai", "https://gateway.invalid", "fixture")
    local = connect("vllm/openai", None, "fixture")
    post = AsyncMock(return_value={"id": "job"})
    monkeypatch.setattr(gateway.client, "post", post)
    try:
        for model in ("gateway/gpt-video", "gateway/veo-preview", "MiniMaxAI/MiniMax-H3"):
            await gateway.generate_video(model, "prompt", first_frame=str(image), last_frame=None, images=None,
                                         videos=None, audios=None, aspect_ratio=None, size=None, resolution=None,
                                         seconds=None, options=None)
        native, cloud, hosted = post.await_args_list
        assert "extra_params" not in native.kwargs["body"]
        assert "extra_params" not in cloud.kwargs["body"]
        assert json.loads(hosted.kwargs["body"]["extra_params"]) == {"task": "fl2va", "frame_indices": [0]}
        assert native.kwargs["files"] == hosted.kwargs["files"]
        assert isinstance(gateway.vllm, vllm.OpenAIEndpoint) and gateway.vllm.client is gateway.client
        assert isinstance(local, vllm.OpenAIEndpoint) and str(local.client.base_url).rstrip("/") == "http://localhost:8000/v1"
    finally:
        await gateway.client.close()
        await local.client.close()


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
