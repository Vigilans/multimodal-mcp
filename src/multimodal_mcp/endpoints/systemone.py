"""TypeSafe /systemone route and shared decision inputs."""

import base64
import json
import mimetypes
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import httpx

from ..catalog import decision_dialect
from . import MIME_ALIASES, check, endpoint_class

DecisionFile = tuple[str, str, str, str]
BASE_URL = "https://api.typesafe.ai/v1"


class Endpoint:
    # The decision route, relative to the client's base URL or absolute.
    path = "/systemone"

    def __init__(self, base_url: str | None, api_key: str):
        self.http = httpx.AsyncClient(
            base_url=base_url or BASE_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=600,
        )
        # A shared gateway's views of its client in other decision dialects, made on first use.
        self.dialects: dict[str, Endpoint] = {}

    def _subject(self, state: Any, ordered: list[dict | DecisionFile]) -> dict:
        if not ordered:
            return {"state": state}
        parts = []
        assets = {}
        for item in ordered:
            if isinstance(item, dict):
                parts.append(item)
                continue
            path, kind, mime, data = item
            if kind != "image" or mime not in ("image/png", "image/jpg", "image/jpeg"):
                raise ValueError(f"TypeSafe image assets require PNG or JPEG; received {mime}")
            # TypeSafe replaces every substring matching a reference; use an opaque, stable key for repeated paths.
            ref = str(uuid5(NAMESPACE_URL, path))
            assets[ref] = {"type": "image", "format": mime.split("/")[1], "data_base64": data}
            parts.append({"file": path, "image": ref})
        return {"state": parts, **({"assets": assets} if assets else {})}

    def _headers(self, subject: dict) -> dict:
        return {"TypeSafe-Danger-Zone-Images": "true"} if "assets" in subject else {}

    async def decide(self, model, questions, state, files, prefix, options):
        if type(self) is Endpoint and (dialect := decision_dialect("systemone", model)) != "systemone":
            if dialect not in self.dialects:
                cls = endpoint_class(dialect)
                self.dialects[dialect] = cls.__new__(cls)
                self.dialects[dialect].http = self.http
            return await self.dialects[dialect].decide(model, questions, state, files, prefix, options)
        subject = self._subject(state, items(state, files, prefix) if files else [])
        wire = {key: wire_question(question) for key, question in questions.items()}
        body = request(model, wire, subject, options)
        return check(await self.http.post(self.path, json=body, headers=self._headers(subject))).json()


def file_type(path: str) -> tuple[str, str | None]:
    mime, encoding = mimetypes.guess_type(path)
    if encoding:
        raise ValueError(f"unsupported compressed file ({encoding}): {path}")
    mime = MIME_ALIASES.get(mime, mime)
    return ("pdf" if mime == "application/pdf" else (mime or "").partition("/")[0]), mime


def load_file(path: str) -> DecisionFile:
    file = Path(path)
    if not file.is_absolute():
        raise ValueError(f"input files must be absolute paths: {path}")
    if not file.is_file():
        raise ValueError(f"not a regular file: {path}")
    kind, mime = file_type(path)
    media = kind in ("image", "audio", "video", "pdf")
    # Source formats that some platform MIME databases classify under application/*.
    text_suffixes = {
        ".json",
        ".jsonl",
        ".ndjson",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".sql",
        ".js",
        ".sh",
        ".csh",
        ".pl",
        ".pm",
        ".tcl",
        ".tex",
        ".latex",
        ".dart",
        ".php",
        ".rb",
        ".ipynb",
    }
    if (
        not media
        and mime
        and kind != "text"
        and not mime.endswith(("+json", "+xml"))
        and file.suffix.lower() not in text_suffixes
    ):
        raise ValueError(f"unsupported file type {mime}: {path}")
    data = file.read_bytes()
    # MIME databases can label .ts as an MPEG transport stream or as a TypeScript source file.
    if mime == "video/mp2t" and file.suffix.lower() == ".ts" and b"\0" not in data:
        try:
            return path, "text", "text/plain", data.decode("utf-8")
        except UnicodeDecodeError:
            pass
    if media:
        return path, kind, mime, base64.b64encode(data).decode("ascii")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"file is not UTF-8 text: {path}") from error
    if "\0" in text:
        raise ValueError(f"text file contains a NUL byte: {path}")
    return path, "text", mime or "text/plain", text


def shared_prefix(files: Iterable[list[str]]) -> int:
    """Count consecutive file paths shared by all records, starting at the first path."""
    length = 0
    for paths in zip(*files):
        if len(set(paths)) != 1:
            break
        length += 1
    return length


def items(state: Any, files: list[DecisionFile], prefix: int) -> list[dict | DecisionFile]:
    """Represent text as JSON objects and leave media tuples intact, preserving the shared prefix."""
    items = [
        {"file": path, "text": data} if kind == "text" else (path, kind, mime, data) for path, kind, mime, data in files
    ]
    if state is not None:
        items.insert(prefix, {"state": state})
    return items


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def wire_question(question: dict) -> dict:
    if question["type"] == "noul" and question.get("criteria") == {}:
        return {key: value for key, value in question.items() if key != "criteria"}
    return question


def request(model: str, questions: dict | list, subject: dict, options: dict | None) -> dict:
    if reserved := set(options or ()) & {"model", "questions", "input", "state", "assets", "images", "audio", "videos"}:
        raise ValueError(f"decision tools supply these request fields: {', '.join(sorted(reserved))}")
    return {"model": model, "questions": questions, **subject, **(options or {})}
