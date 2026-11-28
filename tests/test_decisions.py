"""The public decision tools, with the System One HTTP route served in-process."""

import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from multimodal_mcp import server
from multimodal_mcp.config import Config
from multimodal_mcp.endpoints import systemone

Q = {"eligible": {"type": "noul", "instructions": "Is it eligible?"}}


def config(*models):
    return Config.model_validate(
        {
            "providers": {"local": {"endpoint": "systemone", "api_key": "fixture"}},
            "models": {"decision": [{"provider": "local", **model} for model in models]},
        }
    )


@pytest.mark.parametrize(
    "model, message",
    [
        ({"endpoint": "deepseek", "capabilities": []}, "models.decision"),
        ({"capabilities": ["box"]}, "unknown"),
    ],
)
def test_invalid_decision_config(model, message):
    with pytest.raises(ValueError, match=message):
        config({"model": "judge", **model})


@pytest.mark.parametrize("suffix, kind", [("png", "image"), ("wav", "audio"), ("mp4", "video"), ("pdf", "pdf")])
def test_media_files_are_base64_encoded(tmp_path, suffix, kind):
    path = tmp_path / f"fixture.{suffix}"
    path.write_bytes(b"\x00\xff")
    _, modality, _, data = systemone.load_file(str(path))
    assert (modality, data) == (kind, "AP8=")


def test_typescript_when_the_platform_maps_ts_to_video(monkeypatch, tmp_path):
    path = tmp_path / "model.ts"
    monkeypatch.setattr(systemone.mimetypes, "guess_type", lambda name: ("video/mp2t", None))
    path.write_text("export const score = 1", encoding="utf-8")
    assert systemone.load_file(str(path))[1:] == ("text", "text/plain", "export const score = 1")


@pytest.fixture
async def judge(monkeypatch):
    bodies = []
    active = peak = 0

    async def post(self, request):
        nonlocal active, peak
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        body = json.loads(request.content)
        bodies.append(body)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0.01)
        active -= 1
        if body["state"] == "blocked":
            return httpx.Response(400, text="rejected input")
        return httpx.Response(
            200, json={"answers": {"eligible": {"type": "noul", "noul": 0.7}}, "usage": {"input_tokens": 9}}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", post)
    async with Client(server.build(config({"model": "text", "capabilities": []}, {"model": "jev-preview"}))) as client:

        async def call(tool="decide", **args):
            result = await client.call_tool(tool, {"model": "text", "questions": Q, **args})
            return result.structured_content

        yield call, bodies, lambda: peak


@pytest.mark.anyio
async def test_opt_in_registration_including_a_text_only_model():
    for cfg, enabled in [(config(), False), (config({"model": "text", "capabilities": []}), True)]:
        async with Client(server.build(cfg)) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}
            assert (tools.keys() & {"decide", "decide_batch"}) == ({"decide", "decide_batch"} if enabled else set())
            if enabled:
                assert "batch" in tools["decide_batch"].description
                result = await client.call_tool("decide", {"questions": Q}, raise_on_error=False)
                assert result.is_error and "give state or files" in result.content[0].text


@pytest.mark.anyio
async def test_text_only_file_and_capability_selection(judge, tmp_path):
    call, bodies, _ = judge
    for state in ["evidence", {"ticket": 1}, []]:
        result = await call(state=state)
        assert isinstance(result.pop("elapsed_ms"), int) and result == {
            "model": "text",
            "answers": {"eligible": {"type": "noul", "noul": 0.7}},
            "usage": {"input_tokens": 9},
        }
        assert bodies[-1]["state"] == state
    filenames = ["input.md", "app.py", "main.pl", "data.jsonl", "LICENSE"]
    for filename in filenames:
        text = tmp_path / filename
        text.write_text("café\n", encoding="utf-8", newline="\n")
        await call(files=[str(text)])
        assert bodies[-1]["state"] == [{"file": str(text), "text": "café\n"}]
    image = tmp_path / "a.png"
    image.write_bytes(b"image")
    with pytest.raises(ToolError, match=r"text lacks .*image.*capable models: jev-preview"):
        await call(files=[str(image)])
    assert len(bodies) == 3 + len(filenames)
    assert (await call(model=None, files=[str(image)]))["model"] == "jev-preview"


@pytest.mark.anyio
async def test_invalid_files_and_questions_fail_before_sending(judge, tmp_path):
    call, bodies, _ = judge
    for filename, data, error in [
        ("bad.md", b"a\0b", "NUL"),
        ("bad.py", b"\xff", "UTF-8"),
        ("bad.zip", b"archive", "unsupported"),
    ]:
        path = tmp_path / filename
        path.write_bytes(data)
        with pytest.raises(ToolError, match=error):
            await call(files=[str(path)])
    for path, error in [("relative.md", "absolute"), (str(tmp_path), "regular file")]:
        with pytest.raises(ToolError, match=error):
            await call(files=[path])
    for question in [
        {"type": "box", "instructions": "Where?"},
        {"type": "score", "instructions": "Rate", "criteria": {"hi": "high"}},
    ]:
        with pytest.raises(ToolError):
            await call(state="x", questions={"q": question})
    assert not bodies


@pytest.mark.anyio
@pytest.mark.parametrize("shared_state, k", [(True, 2), (False, 2), (False, 0)])
async def test_batch_prefix_and_file_reuse(judge, tmp_path, monkeypatch, shared_state, k):
    call, bodies, _ = judge
    paths = [str(tmp_path / name) for name in ("rubric.md", "policy.txt", "a.py", "b.py")]
    for path in map(Path, paths):
        path.write_text(path.stem, encoding="utf-8")
    reads = Counter()
    load_file = systemone.load_file

    def counted(path):
        reads[path] += 1
        return load_file(path)

    monkeypatch.setattr(systemone, "load_file", counted)
    records = [{"state": {"i": 0 if shared_state else i}, "files": [*paths[:k], paths[2 + i]]} for i in range(2)]
    result = await call("decide_batch", records=records)
    assert [r["model"] for r in result["results"]] == ["text", "text"]
    for body, record in zip(sorted(bodies, key=lambda b: str(b["state"])), records):
        items = [{"file": p, "text": Path(p).stem} for p in record["files"]]
        items.insert(0 if shared_state else k, {"state": record["state"]})
        assert body["state"] == items
    assert reads == {p: 1 for record in records for p in record["files"]}


@pytest.mark.anyio
async def test_batch_errors_are_local_and_concurrency_is_bounded(judge):
    call, bodies, peak = judge
    records = [{"state": f"ok{i}"} for i in range(9)] + [{"files": ["relative"]}, {"state": "blocked"}, {}, {"typo": 1}]
    batch = await call("decide_batch", records=records)
    results = batch["results"]
    assert isinstance(batch["elapsed_ms"], int) and batch["elapsed_ms"] >= 0
    assert all(r["answers"]["eligible"]["noul"] == 0.7 and isinstance(r["elapsed_ms"], int) and r["elapsed_ms"] >= 0 for r in results[:9])
    assert all(
        reason in r["error"] and "elapsed_ms" not in r
        for r, reason in zip(results[9:], ["absolute", "rejected input", "give state or files", "typo"])
    )
    assert len(bodies) == 10 and 1 < peak() <= 4
    with pytest.raises(ToolError, match="all decision records failed"):
        await call("decide_batch", records=[{}, {"state": "blocked"}])


@pytest.mark.anyio
async def test_batch_ambiguous_text_skips_file_read_but_media_selects_a_model(judge, tmp_path, monkeypatch):
    call, _, _ = judge
    image = tmp_path / "input.png"
    image.write_bytes(b"image")
    reads = []
    load = systemone.load_file

    def counted(path):
        reads.append(path)
        return load(path)

    monkeypatch.setattr(systemone, "load_file", counted)
    result = await call("decide_batch", model=None, records=[{"files": [str(tmp_path / "notes.txt")]}, {"files": [str(image)]}])
    ambiguous, selected = result["results"]
    assert "choose a model" in ambiguous["error"] and selected["model"] == "jev-preview"
    assert reads == [str(image)]
