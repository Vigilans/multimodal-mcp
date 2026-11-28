"""The omni tools over MCP, against a scripted model: run states, message delivery, stop, wait, paging and media."""

import asyncio
import nturl2path
import os
import time
from pathlib import Path
from urllib.parse import unquote

import pytest
from conftest import Omni

import multimodal_mcp.omni.agents as agents_module
import multimodal_mcp.server as server_module

pytestmark = pytest.mark.anyio


async def test_start_returns_a_receipt_while_the_run_goes_on(omni):
    omni.script.prep_delay = 0.3
    started = await omni.call("start_omni_agent", {"task": "echo"})
    assert started["status"] == "running" and started["model"] == "fixture-omni"
    state = await omni.get(started["agent_id"])
    assert state["status"] == "running" and state["run_id"] == started["run_id"]
    assert isinstance(state["elapsed_ms"], int) and state["elapsed_ms"] >= 0
    done = await omni.finish(started["agent_id"])
    assert done["status"] == "completed" and done["output"] == "Answer: echo"
    assert isinstance(done["elapsed_ms"], int) and done["elapsed_ms"] >= state["elapsed_ms"]
    await asyncio.sleep(0.02)
    assert (await omni.get(started["agent_id"]))["elapsed_ms"] == done["elapsed_ms"]


async def test_continue_before_the_run_binds_joins_it(omni):
    omni.script.prep_delay = 0.5
    agent = await omni.start("sleep 1")
    joined = await omni.call("continue_omni_agent", {"agent_id": agent, "message": "early message"})
    assert joined["delivery"] == "current_run" and joined["message_id"]
    done = await omni.finish(agent)
    assert "early message" in done["output"]
    assert done["messages"][0]["state"] == "in_history"


async def test_stop_before_the_run_binds_leaves_a_waiting_message_undelivered(omni):
    omni.script.prep_delay = 1.0
    agent = await omni.start("echo")
    waiting = asyncio.create_task(omni.call("continue_omni_agent", {"agent_id": agent, "message": "never read"}))
    await asyncio.sleep(0.1)
    stopped = await omni.call("stop_omni_agent", {"agent_id": agent})
    assert stopped["status"] == "cancelled"
    assert (await waiting)["delivery"] == "undelivered"


async def test_continue_joins_a_running_tool_and_then_starts_a_new_run(omni):
    agent = await omni.start("sleep 1")
    await omni.until_tool_runs(agent)
    during = await omni.call("continue_omni_agent", {"agent_id": agent, "message": "during tool"})
    assert during["delivery"] == "current_run"
    first = await omni.finish(agent)
    assert first["output"] == "Answer: sleep 1 | during tool"
    after = await omni.call("continue_omni_agent", {"agent_id": agent, "message": "after end"})
    assert after["delivery"] == "new_run" and after["run_id"] != first["run_id"]
    done = await omni.finish(agent)
    assert done["output"] == "Answer: sleep 1 | during tool | after end"


async def test_continue_after_the_run_took_its_last_messages_starts_a_new_run(omni):
    omni.script.hold = hold = asyncio.Event()
    agent = await omni.start("echo")
    await asyncio.wait_for(omni.script.reached.wait(), 5)
    late = asyncio.create_task(omni.call("continue_omni_agent", {"agent_id": agent, "message": "late"}))
    await asyncio.sleep(0.2)
    assert not late.done()
    omni.script.hold = None
    hold.set()
    assert (await late)["delivery"] == "new_run"
    done = await omni.finish(agent)
    assert done["output"] == "Answer: echo | late"


async def test_stop_interrupts_a_running_tool_and_continue_resumes_the_conversation(omni):
    agent = await omni.start("sleep 5")
    await omni.until_tool_runs(agent)
    stopped = await omni.call("stop_omni_agent", {"agent_id": agent})
    state = await omni.get(agent)
    assert stopped["status"] == "cancelled" and "error" in state
    assert state["tool_calls"][0]["state"] == "interrupted"
    resumed = await omni.call("continue_omni_agent", {"agent_id": agent, "message": "go on"})
    assert resumed["delivery"] == "new_run"
    done = await omni.finish(agent)
    assert done["tool_calls"][0]["state"] == "interrupted"
    assert done["output"] == "Answer: sleep 5 | go on"


async def test_stop_and_continue_racing_settle_in_either_order(omni):
    agent = await omni.start("sleep 3")
    await omni.until_tool_runs(agent)
    sent, stopped = await asyncio.gather(
        omni.call("continue_omni_agent", {"agent_id": agent, "message": "racing"}),
        omni.call("stop_omni_agent", {"agent_id": agent}),
    )
    if sent["delivery"] == "current_run":
        # The stop cancelled the run before it read the message.
        state = await omni.get(agent)
        assert state["status"] == "cancelled" and state["messages"][0]["state"] == "undelivered"
    else:
        # The message resumed the stopped agent.
        assert sent["delivery"] == "new_run" and stopped["status"] == "cancelled"
        await omni.finish(agent)


async def test_wait_returns_when_any_agent_settles_and_leaves_the_others_running(omni):
    slow = await omni.start("sleep 4")
    fast = await omni.start("sleep 0.5")
    waited = await omni.call("wait_omni_agents", {"agent_ids": [slow, fast], "timeout_seconds": 10})
    statuses = {agent["agent_id"]: agent["status"] for agent in waited["agents"]}
    assert not waited["timed_out"] and statuses == {fast: "completed", slow: "running"}
    started = time.monotonic()
    again = await omni.call("wait_omni_agents", {"agent_ids": [slow, fast], "timeout_seconds": 10})
    assert not again["timed_out"] and time.monotonic() - started < 1

    timed = await omni.call("wait_omni_agents", {"agent_ids": [slow], "timeout_seconds": 0.3})
    assert timed["timed_out"] and timed["agents"][0]["status"] == "running"
    waiting = asyncio.create_task(omni.call("wait_omni_agents", {"agent_ids": [slow], "timeout_seconds": 30}))
    await asyncio.sleep(0.2)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert (await omni.get(slow))["status"] == "running"
    assert (await omni.finish(slow))["status"] == "completed"


async def test_get_pages_tool_calls_from_the_latest(omni):
    agent = await omni.start("many 45")
    pages = [await omni.finish(agent)]
    while pages[-1]["next_offset"] is not None:
        pages.append(await omni.get(agent, pages[-1]["next_offset"]))
    assert [page["offset"] for page in pages] == [0, 20, 40]
    assert [len(page["tool_calls"]) for page in pages] == [20, 20, 5]
    calls = [call for page in reversed(pages) for call in page["tool_calls"]]
    assert pages[0]["tool_calls_total"] == 45 and len({call["tool_call_id"] for call in calls}) == 45
    assert [call["args"]["command"] for call in calls] == [f"echo call {i}" for i in range(45)]


async def test_get_shows_each_parallel_call_in_its_own_state(omni):
    agent = await omni.start("parallel 2")
    await omni.until(agent, lambda state: [call["state"] for call in state["tool_calls"]] == ["completed", "running"])
    done = await omni.finish(agent)
    assert [call["state"] for call in done["tool_calls"]] == ["completed", "completed"]


async def test_read_file_gives_the_model_wav_and_mp3_as_audio(omni, media_files):
    paths = ",".join(omni.path(media_files[name]) for name in ("wav", "mp3", "png", "flac"))
    done = await omni.finish(await omni.start(f"read {paths}"))
    assert [call["state"] for call in done["tool_calls"]] == ["completed"] * 4
    assert omni.script.seen[-1] == ["audio/wav", "audio/mpeg", "image/png"]


async def test_file_tools_find_and_search_files_with_or_without_ripgrep(omni):
    (Path("clips") / "nested").mkdir(parents=True)
    (Path("clips") / "a.wav").write_bytes(b"RIFF")
    (Path("clips") / "nested" / "b.wav").write_bytes(b"RIFF")
    (Path("clips") / "notes.txt").write_bytes(b"take 12 starts at 00:03\n")
    found = await omni.finish(await omni.start("find **/*.wav"))
    assert found["tool_calls"][0]["result"].split() == ["clips/a.wav", "clips/nested/b.wav"]
    searched = await omni.finish(await omni.start("grep take [0-9]+"))
    assert searched["tool_calls"][0]["state"] == "completed"
    assert searched["tool_calls"][0]["result"].strip() == "clips/notes.txt:1:take 12 starts at 00:03"


async def test_get_saves_a_long_result_to_a_file(omni):
    done = await omni.finish(await omni.start("long"))
    call = done["tool_calls"][0]
    assert len(call["result"]) < 4200 and "more characters in result_path" in call["result"]
    assert Path(call["result_path"]).read_text(encoding="utf-8").count("x") == 9000


async def test_shell_commands_run_in_the_working_directory_with_ffmpeg(omni):
    done = await omni.finish(await omni.start("shell command -v ffmpeg; command -v ffprobe; pwd"))
    lines = [line for line in done["tool_calls"][0]["result"].splitlines() if line.strip()]
    assert any(line.endswith(("ffmpeg", "ffmpeg.exe")) for line in lines)
    assert any(line.endswith(("ffprobe", "ffprobe.exe")) for line in lines)
    assert omni.path(Path(os.path.realpath(os.getcwd()))) in lines


async def test_ffmpeg_is_prepared_once_for_all_agents(omni, monkeypatch):
    prepared = []
    prepare = agents_module.ffmpeg_path

    async def counted(cache):
        prepared.append(cache)
        return await prepare(cache)

    monkeypatch.setattr(agents_module, "ffmpeg_path", counted)
    for task in ("echo", "echo"):
        assert (await omni.finish(await omni.start(task)))["status"] == "completed"
    assert len(prepared) == 1


async def test_an_unknown_agent_is_an_error(omni):
    result = await omni.client.call_tool("get_omni_agent", {"agent_id": "nope"}, raise_on_error=False)
    assert result.is_error
    assert "unknown agent 'nope'; agents live until the server restarts" in result.content[0].text


def sandbox(path: Path) -> dict:
    """The request metadata Codex sends with a tool call when its sandbox's working directory is path."""
    return {"codex/sandbox-state-meta": {"sandboxCwd": path.as_uri()}}


async def pwd(omni, args: dict, meta: dict | None = None) -> str:
    started = await omni.call("start_omni_agent", {"task": "shell pwd"} | args, meta)
    return (await omni.finish(started["agent_id"]))["tool_calls"][0]["result"].splitlines()[-1]


def spelled(path: Path) -> str:
    return Omni.path(Path(os.path.realpath(path)))


async def test_the_server_takes_codex_sandbox_state_and_start_takes_cwd(omni):
    assert omni.client.server_capabilities.experimental == {"codex/sandbox-state-meta": {}}
    tool = next(tool for tool in await omni.client.list_tools() if tool.name == "start_omni_agent")
    assert set(tool.input_schema["properties"]) == {"task", "model", "cwd"}


async def test_the_working_directory_falls_back_from_cwd_to_sandbox_project_and_server(omni, tmp_path, monkeypatch):
    explicit, codex, project = tmp_path / "explicit", tmp_path / "codex project", tmp_path / "project"
    for directory in (explicit, codex, project):
        directory.mkdir()
    assert await pwd(omni, {}) == spelled(Path.cwd())
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    assert await pwd(omni, {}) == spelled(project)
    assert "%20" in sandbox(codex)["codex/sandbox-state-meta"]["sandboxCwd"]
    assert await pwd(omni, {}, sandbox(codex)) == spelled(codex)
    assert await pwd(omni, {}, sandbox(tmp_path / "missing")) == spelled(project)
    assert await pwd(omni, {"cwd": str(explicit)}, sandbox(codex)) == spelled(explicit)


async def test_a_relative_or_missing_cwd_is_an_error(omni, tmp_path):
    for cwd, error in [("work", "cwd must be absolute: work"), (str(tmp_path / "missing"), "cwd is not a directory")]:
        result = await omni.client.call_tool("start_omni_agent", {"task": "echo", "cwd": cwd}, raise_on_error=False)
        assert result.is_error and error in result.content[0].text


async def test_agents_on_one_model_keep_their_own_working_directories_across_runs(omni, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for directory in (first, second):
        directory.mkdir()
        (directory / f"{directory.name}.txt").write_text(f"in {directory.name}\n", encoding="utf-8")
    agents = {
        directory: (await omni.call("start_omni_agent", {"task": "shell sleep 0.3; pwd", "cwd": str(directory)}))[
            "agent_id"
        ]
        for directory in (first, second)
    }
    for directory, agent in agents.items():
        done = await omni.finish(agent)
        assert done["tool_calls"][0]["result"].splitlines()[-1] == spelled(directory)
        for message, result in [
            ("find *.txt", f"{directory.name}.txt"),
            ("grep in [a-z]+", f"{directory.name}.txt:1:in {directory.name}"),
            (f"read {directory.name}.txt", f"in {directory.name}"),
            ("shell pwd", spelled(directory)),
        ]:
            sent = await omni.call("continue_omni_agent", {"agent_id": agent, "message": message})
            assert sent["delivery"] == "new_run"
            assert result in (await omni.finish(agent))["tool_calls"][-1]["result"]


def test_file_path_reads_local_file_uris(tmp_path, monkeypatch):
    project = tmp_path / "my project"
    uri = project.as_uri()
    assert server_module._file_path(uri) == str(project)
    assert server_module._file_path(uri.replace("file:///", "file://localhost/", 1)) == str(project)
    assert server_module._file_path("https://example.com/home/me") is None
    assert server_module._file_path("file://example.com/home/me") is None
    monkeypatch.setattr(server_module, "url2pathname", unquote)
    assert server_module._file_path("file:///home/me/my%20project") == "/home/me/my project"
    monkeypatch.setattr(server_module, "url2pathname", nturl2path.url2pathname)
    assert server_module._file_path("file:///C:/Users/me/my%20project") == r"C:\Users\me\my project"


@pytest.mark.parametrize(("endpoint", "base_url", "root"), [
    ("openai", None, None),
    ("vllm/openai", None, "http://localhost:8000/v1"),
    ("ark", None, "https://ark.cn-beijing.volces.com/api/v3"),
    ("ark", "https://ark.cn-beijing.volces.com/api/plan/v3", "https://ark.cn-beijing.volces.com/api/plan/v3"),
    ("gemini", None, "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("gemini", "https://gateway.example.com", "https://gateway.example.com/v1beta/openai"),
    ("gemini", "https://gateway.example.com/gemini/openai/", "https://gateway.example.com/gemini/openai/"),
    ("deepseek", None, "https://api.deepseek.com/v1"),
    ("minimax", "https://gateway.example.com/minimax", "https://gateway.example.com/minimax/v1"),
    ("minimax", "https://gateway.example.com/minimax/v1", "https://gateway.example.com/minimax/v1"),
])
def test_omni_chat_root_extends_the_endpoint_api_root(endpoint, base_url, root):
    assert agents_module.chat_root(endpoint, base_url) == root
