"""vLLM's OpenAI-compatible and System One routes."""

from typing import Any

from ..catalog import notes_name
from . import merge, openai, systemone

BASE_URL = "http://localhost:8000/v1"


class OpenAIEndpoint(openai.Endpoint):
    def __init__(self, base_url: str | None, api_key: str):
        super().__init__(base_url or BASE_URL, api_key)

    def _video_options(self, frames: list[int], references: list[str], options: dict | None) -> dict | None:
        if frames:
            return merge({"extra_params": {"task": "fl2va", "frame_indices": frames}}, options)
        if references:
            return merge({"extra_params": {"task": "ref2va"}}, options)
        return options

    def _decision_parts(self, model: str, items: list[Any]) -> list[dict]:
        parts = [
            openai.input_image(item) if isinstance(item, tuple) else {"type": "input_text", "text": systemone.json_text(item)}
            for item in items
        ]
        if notes_name(model).startswith(("d1-", "clef-", "d3")):
            # Fixed image-prefix strategies reject nonempty text ahead of an image.
            parts.sort(key=lambda part: part["type"] != "input_image")
        return parts


class SystemOneEndpoint(systemone.Endpoint):
    def __init__(self, base_url: str | None, api_key: str):
        super().__init__(base_url or BASE_URL, api_key)

    def _subject(self, state: Any, ordered: list[dict | systemone.DecisionFile]) -> dict:
        subject = {"state": state if state is not None else ""}
        parts = []
        for item in ordered:
            if isinstance(item, dict):
                parts.append(item)
            else:
                _, kind, mime, data = item
                slot = {"image": "images", "audio": "audio", "video": "videos"}.get(kind)
                if not slot:
                    raise ValueError(f"vLLM /systemone does not accept {kind} files")
                subject.setdefault(slot, []).append(f"data:{mime};base64,{data}")
        if any("file" in part for part in parts):
            subject["state"] = parts
        return subject
