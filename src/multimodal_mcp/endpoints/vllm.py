"""vLLM's OpenAI-compatible routes."""

from . import merge, openai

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
