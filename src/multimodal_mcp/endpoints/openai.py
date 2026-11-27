"""OpenAI-compatible routes: /images, /audio/transcriptions, /audio/speech, /videos and /decisions."""

import base64
import json
from typing import Any

from openai import AsyncOpenAI, omit

from ..catalog.api_notes import model_dialect
from . import (
    data_uri,
    download,
    endpoint_class,
    given,
    read_file,
    systemone,
    unsupported,
)

STATUS = {"queued": "queued", "in_progress": "running", "completed": "completed", "failed": "failed"}


class Endpoint:
    vllm: "Endpoint | None" = None

    def __init__(self, base_url: str | None, api_key: str):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=600)

    def _adapter(self, model: str, category: str) -> "Endpoint":
        if type(self) is Endpoint and model_dialect("openai", model, category) == "vllm/openai":
            if self.vllm is None:
                cls = endpoint_class("vllm/openai")
                self.vllm = cls.__new__(cls)
                self.vllm.client = self.client
            return self.vllm
        return self

    def _video_options(self, frames: list[int], references: list[str], options: dict | None) -> dict | None:
        return options

    def _decision_parts(self, model: str, items: list[Any]) -> list[dict]:
        return [_native_part(item) for item in items]

    async def generate_image(self, model, prompt, *, images, mask, size, quality, options):
        args = dict(model=model, prompt=prompt, extra_body=options, **given(size=size, quality=quality))
        if images:
            result = await self.client.images.edit(
                image=[read_file(image) for image in images], **given(mask=mask and read_file(mask)), **args
            )
        else:
            result = await self.client.images.generate(**args)
        suffix = result.output_format or (options or {}).get("output_format") or "png"
        return [
            (base64.b64decode(item.b64_json) if item.b64_json else await download(item.url), suffix)
            for item in result.data
        ]

    async def transcribe(self, model, file, *, timestamps, speakers, language, prompt, hotwords, options):
        if speakers and timestamps == "word":
            raise ValueError("speaker labels come from diarized_json, which has no word timestamps")
        fmt = "diarized_json" if speakers else "verbose_json" if timestamps else "json"
        raw = await self.client.audio.transcriptions.with_raw_response.create(
            model=model,
            file=read_file(file),
            response_format=fmt,
            # vLLM reads hotwords as one comma-separated string.
            extra_body=given(hotwords=hotwords and ",".join(hotwords)) | (options or {}),
            **given(
                timestamp_granularities=["segment", "word"][: 2 if timestamps == "word" else 1]
                if fmt == "verbose_json"
                else None,
                language=language,
                prompt=prompt,
            ),
        )
        body = json.loads(raw.text)
        return raw.text, given(text=body.get("text", ""), duration=body.get("duration")) | {
            "segments": [
                given(start=item["start"], end=item["end"], text=item["text"], speaker=item.get("speaker"))
                for item in body.get("segments") or []
            ],
            "words": [{"start": item["start"], "end": item["end"], "word": item["word"]} for item in body.get("words") or []],
        }

    async def synthesize(self, model, text, *, voice, reference_audio, instructions, response_format, speed, timestamps, options):
        unsupported("OpenAI-compatible speech", timestamps=timestamps)
        # Request mp3 explicitly: vLLM-Omni defaults to WAV, OpenAI to mp3.
        fmt = response_format or "mp3"
        raw = await self.client.audio.speech.with_raw_response.create(
            model=model,
            input=text,
            voice=voice or omit,
            response_format=fmt,
            # vLLM-Omni takes the reference audio as a data URI in ref_audio.
            extra_body=given(ref_audio=reference_audio and data_uri(reference_audio)[0]) | (options or {}),
            **given(instructions=instructions, speed=speed),
        )
        return raw.content, fmt, None

    async def generate_video(self, model, prompt, *, first_frame, last_frame, images, videos, audios, aspect_ratio, size, resolution, seconds, options):
        if resolution:
            raise ValueError("OpenAI-compatible video generation does not support resolution; pass size as WIDTHxHEIGHT")
        fields: dict[str, Any] = given(model=model, prompt=prompt, aspect_ratio=aspect_ratio, size=size, seconds=seconds)
        adapter = self._adapter(model, "video")
        frames = {i: path for i, path in ((0, first_frame), (-1, last_frame)) if path}
        references = [*(images or []), *(videos or []), *(audios or [])]
        files = [*frames.values(), *references]
        options = adapter._video_options(list(frames), references, options)
        # Multipart fields are strings; nested values such as vLLM-Omni's extra_params travel as JSON.
        for key, value in (options or {}).items():
            fields[key] = json.dumps(value) if isinstance(value, (dict, list)) else value
        name = "input_reference" if len(files) == 1 else "input_references"
        return await adapter.client.post(
            "/videos",
            cast_to=object,
            body=fields,
            files=[(name, read_file(path)) for path in files] or None,
            options={"headers": {"Content-Type": "multipart/form-data"}},
        )

    async def get_video(self, model, video_id):
        job = await self.client.get(f"/videos/{video_id}", cast_to=object)
        status = STATUS.get(job.get("status"), job.get("status"))
        data = None
        if status == "completed":
            data = await self.client.get(
                f"/videos/{video_id}/content", cast_to=bytes, options={"headers": {"Accept": "application/binary"}}
            )
        return job, status, data, "mp4"

    async def decide(self, model, questions, state, files, prefix, options):
        adapter = self._adapter(model, "decision")
        subject = state
        if files or not isinstance(state, str):
            items = systemone.items(state, files, prefix) if files else [state]
            subject = [{"role": "user", "content": adapter._decision_parts(model, items)}]
        body = systemone.request(model, [_question(k, q) for k, q in questions.items()], {"input": subject}, options)
        result = await adapter.client.post("/decisions", cast_to=object, body=body)
        return {**result, "answers": {a["name"]: _answer(a, questions[a["name"]]) for a in result["answers"]}}


def input_image(item: systemone.DecisionFile) -> dict:
    _, kind, mime, data = item
    if kind != "image":
        raise ValueError(f"/decisions on an openai endpoint does not accept {kind} files")
    return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def _native_part(item: Any) -> dict:
    if isinstance(item, tuple):
        return input_image(item)
    encoded = systemone.json_text(item)
    if (
        isinstance(item, dict) or isinstance(item, list) and all(isinstance(v, dict) for v in item)
    ) and len(encoded.encode()) <= 256 * 1024:
        return {"type": "input_json", "data": item}
    return {"type": "input_text", "text": encoded}


def _question(name: str, q: dict) -> dict:
    criteria = q.get("criteria")
    match q["type"]:
        case "noul":
            extra = "".join(f"\n{k.capitalize()}: {v}" for k, v in (criteria or {}).items())
            return {"type": "predicate", "name": name, "instructions": q["instructions"] + extra}
        case "choice":
            return {
                "type": "choice",
                "name": name,
                "instructions": q["instructions"],
                "choices": [{"value": k, "description": v} for k, v in criteria.items()],
            }
        case "score":
            return {
                "type": "score",
                "name": name,
                "instructions": q["instructions"],
                "levels": [{"label": str(i), "description": v} for i, v in enumerate(criteria)],
            }


def _answer(a: dict, q: dict) -> dict:
    rest = {k: v for k, v in a.items() if k not in ("name", "probability", "probabilities")}
    probs = (
        {
            "probabilities": {str(r["value"]): r["probability"] for r in a["probabilities"]}
            if a["probabilities"] is not None
            else None
        }
        if "probabilities" in a
        else {}
    )
    match a["type"]:
        case "predicate":
            return {**rest, "type": "noul", "noul": a["probability"]}
        case "score":
            return {**rest, **probs, "legend": {str(i): v for i, v in enumerate(q["criteria"])}}
        case _:
            return {**rest, **probs}
