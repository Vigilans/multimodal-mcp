"""Every registered tool advertises a structured output schema and returns payloads that conform to it."""

import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastmcp import Client

import multimodal_mcp.server as server_module
from multimodal_mcp.config import Config

pytestmark = pytest.mark.anyio

ALL_TOOLS = {
    "list_models",
    "get_model_guide",
    "generate_image",
    "edit_image",
    "transcribe_audio",
    "transcribe_audio_with_timestamps",
    "recognize_text",
    "recognize_text_with_layout",
    "generate_speech",
    "voice_design",
    "generate_video",
    "get_video_job",
    "start_omni_agent",
    "continue_omni_agent",
    "get_omni_agent",
    "wait_omni_agents",
    "stop_omni_agent",
    "decide",
    "decide_batch",
}


def full_config() -> Config:
    return Config.model_validate(
        {
            "providers": {
                "openai": {"endpoint": "openai", "api_key": "fixture"},
                "minimax": {"endpoint": "minimax", "api_key": "fixture"},
                "deepseek": {"endpoint": "deepseek", "api_key": "fixture"},
                "systemone": {"endpoint": "systemone", "api_key": "fixture"},
            },
            "models": {
                "image": [{"provider": "openai", "model": "gpt-image-2.5-flare"}],
                "asr": [{"provider": "openai", "model": "whisper-1", "capabilities": ["text", "segment", "word", "speaker", "hotwords"]}],
                "ocr": [{"provider": "deepseek", "model": "deepseek-ocr"}],
                "tts": [{"provider": "minimax", "model": "speech-2.8-hd"}],
                "video": [{"provider": "openai", "model": "sora-2", "capabilities": ["text", "frames", "reference"]}],
                "omni": [{"provider": "openai", "model": "gpt-5", "capabilities": ["image", "audio"]}],
                "decision": [{"provider": "systemone", "model": "jev-preview"}],
            },
        }
    )


async def test_every_tool_advertises_named_output_properties():
    async with Client(server_module.build(full_config())) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        assert tools.keys() == ALL_TOOLS
        for name, tool in tools.items():
            schema = tool.output_schema
            assert schema is not None, name
            assert schema.get("type") == "object" and schema.get("properties"), name
            assert schema.get("required"), name
        assert tools["generate_video"].output_schema.get("additionalProperties") is True
        assert tools["decide"].output_schema.get("additionalProperties") is True
        answers = tools["decide"].output_schema["properties"]["answers"]["additionalProperties"]["oneOf"]
        assert {branch["properties"]["type"]["const"] for branch in answers} == {"noul", "choice", "score", "refusal"}
        assert all(branch.get("additionalProperties") is True for branch in answers)


async def test_tool_calls_validate_against_output_schema_and_preserve_provider_extras(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "CACHE_DIR", tmp_path / "cache")
    sample = tmp_path / "input.bin"
    sample.write_bytes(b"fixture")

    adapter = SimpleNamespace(
        generate_image=AsyncMock(return_value=[(b"png", "png")]),
        transcribe=AsyncMock(
            return_value=(
                '{"text":"hello"}',
                {"text": "hello", "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}], "words": []},
            )
        ),
        recognize=AsyncMock(
            side_effect=[
                ('{"page_count":1}', {"page_count": 1, "pages": [{"page": 1, "complete": True, "text": "hi"}]}),
                (
                    '{"page_count":1}',
                    {
                        "page_count": 1,
                        "pages": [{"page": 1, "complete": False, "blocks": [{"label": "title", "box": [0, 0, 10, 10], "text": "hi"}]}],
                    },
                ),
            ]
        ),
        synthesize=AsyncMock(return_value=(b"mp3", "mp3", {"segments": [], "words": []})),
        design_voice=AsyncMock(return_value=("voice_1", b"mp3", "mp3")),
        generate_video=AsyncMock(return_value={"id": "vid_1", "status": "queued", "provider_meta": {"tier": "pro"}}),
        get_video=AsyncMock(return_value=({"id": "vid_1", "status": "completed", "extra": 1}, "completed", b"mp4", "mp4")),
        decide=AsyncMock(
            return_value={
                "id": "dec_1",
                "usage": {"input_tokens": 5},
                "answers": {
                    "ok": {"type": "noul", "noul": 1, "confidence": 1, "calibrated": True},
                    "pick": {"type": "choice", "choice": "A", "probabilities": {"A": 1, "B": 0}, "confidence": 1},
                    "grade": {"type": "score", "score": 0, "legend": {"0": "low", "1": "high"}, "probabilities": None},
                    "skip": {"type": "refusal", "reason": "policy"},
                },
            }
        ),
    )
    monkeypatch.setattr(server_module, "connect", lambda *args: adapter)

    async with Client(server_module.build(full_config())) as client:
        async def call(name: str, args: dict) -> dict:
            return (await client.call_tool(name, args)).structured_content

        listed = await call("list_models", {})
        assert len(listed["models"]) == 7 and listed["defaults"] == {}
        for payload in (
            await call("generate_image", {"prompt": "a cat"}),
            await call("edit_image", {"prompt": "recolor", "images": [str(sample)]}),
            await call("transcribe_audio", {"file": str(sample)}),
            await call("transcribe_audio_with_timestamps", {"file": str(sample)}),
            await call("recognize_text", {"file": str(sample)}),
            layout := await call("recognize_text_with_layout", {"file": str(sample)}),
            speech := await call("generate_speech", {"input": "hi", "voice": "v1", "timestamps": True}),
            await call("voice_design", {"description": "warm alto"}),
        ):
            assert isinstance(payload["elapsed_ms"], int) and payload["elapsed_ms"] >= 0
        assert layout["blocks"] == 1 and layout["incomplete_pages"] == [1]
        assert "timestamps_path" in speech

        video = await call("generate_video", {"prompt": "a wave"})
        assert video == {"id": "vid_1", "model": "sora-2", "status": "queued", "provider_meta": {"tier": "pro"}}
        job = await call("get_video_job", {"model": "sora-2", "video_id": "vid_1"})
        assert job["status"] == "completed" and job["job"]["extra"] == 1 and "path" in job

        questions = {
            "ok": {"type": "noul", "instructions": "Ok?"},
            "pick": {"type": "choice", "instructions": "Which?", "criteria": {"A": "a", "B": "b"}},
            "grade": {"type": "score", "instructions": "Rate?", "criteria": ["low", "high"]},
            "skip": {"type": "noul", "instructions": "Skip?"},
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            decision = await call("decide", {"questions": questions, "state": "note"})
            batch = await call("decide_batch", {"questions": questions, "records": [{"state": "note"}, {}]})
        assert not caught
        assert decision["id"] == "dec_1"
        assert isinstance(decision["elapsed_ms"], int) and decision["elapsed_ms"] >= 0
        assert decision["answers"]["ok"]["calibrated"] is True
        assert decision["answers"]["skip"]["reason"] == "policy"

        ok_entry, err_entry = batch["results"]
        assert isinstance(batch["elapsed_ms"], int) and batch["elapsed_ms"] >= 0
        assert ok_entry["id"] == "dec_1" and isinstance(ok_entry["elapsed_ms"], int) and ok_entry["elapsed_ms"] >= 0
        assert "error" in err_entry and "elapsed_ms" not in err_entry
