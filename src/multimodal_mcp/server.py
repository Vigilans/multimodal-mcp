import asyncio
import json
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

from fastmcp import Context, FastMCP
from pydantic import Field, SkipValidation, ValidationError

from . import schemas
from .catalog import api_notes as notes
from .catalog import prompt_guides as guides
from .config import Category, Config
from .endpoints import connect, systemone
from .omni import OmniAgents

CACHE_DIR = Path.home() / ".cache" / "multimodal-mcp"
# Hosts show the first line alone when they defer loading the server's tools.
INSTRUCTIONS = """\
Generate and edit images, transcribe audio, recognize text in documents and images, synthesize speech, design voices, \
generate videos, analyze media and make structured decisions with the configured models.

- Settle the model first, calling list_models when choosing among several. For each model you will call, call \
get_model_guide once per context and read the sections its notes name for the task before writing its prompt.
- Calls cost money or GPU time: produce what the user asked for, without unrequested variants.
- When a call fails, report the error; switch models only with the user's agreement. Model selection errors \
list the models that can serve the call.
- If a skill named multimodal is available, read it before writing prompts; it covers choosing models, writing \
prompts, checking results and delivering them.
"""
# Tools that send requests to a provider's API.
PROVIDER_API_ANNOTATIONS = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}


def _output(category: str, name: str, suffix: str, output_path: str | None, index: int = 0) -> Path:
    if output_path:
        path = Path(output_path)
        if not path.is_absolute():
            raise ValueError(f"output_path must be absolute: {output_path}")
        if index:
            path = path.with_stem(f"{path.stem}-{index}")
    else:
        now = datetime.now()
        stem = f"{now:%H%M%S-%f}-{name.replace('/', '-')}" + (f"-{index}" if index else "")
        path = CACHE_DIR / f"{now:%Y-%m-%d}" / category / f"{stem}.{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _file_path(uri: str) -> str | None:
    """The local path a file URI names; None for another scheme or a remote host."""
    parts = urlparse(uri)
    if parts.scheme != "file" or parts.netloc not in ("", "localhost"):
        return None
    return url2pathname(parts.path)


def _working_dir(cwd: str | None, meta: dict[str, Any] | None) -> str:
    """An omni agent's working directory: cwd, else the Codex sandbox's, else the Claude Code project's, else the
    server's."""
    if cwd is not None:
        if not Path(cwd).is_absolute():
            raise ValueError(f"cwd must be absolute: {cwd}")
        if not os.path.isdir(cwd):
            raise ValueError(f"cwd is not a directory: {cwd}")
        return cwd
    # Codex sends its sandbox state with each tool call to servers that declare codex/sandbox-state-meta.
    sandbox = (meta or {}).get("codex/sandbox-state-meta")
    uri = (sandbox.get("sandboxCwd") or sandbox.get("sandbox_cwd")) if isinstance(sandbox, dict) else None
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    for path in (_file_path(uri) if isinstance(uri, str) else None, project):
        if path and Path(path).is_absolute() and os.path.isdir(path):
            return path
    return os.getcwd()


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def build(config: Config) -> FastMCP:
    agents: OmniAgents | None = None

    @asynccontextmanager
    async def lifespan(server: FastMCP):
        if agents is None:
            yield {}
            return
        async with agents.opened():
            yield {}

    mcp = FastMCP(
        "multimodal",
        instructions=INSTRUCTIONS,
        lifespan=lifespan,
        experimental_capabilities={"codex/sandbox-state-meta": {}},
    )
    # One connection per provider and endpoint its models use.
    routes = {(model.provider, model.endpoint) for models in config.models.values() for model in models}
    endpoints = {
        (name, endpoint): connect(endpoint, config.providers[name].url(endpoint), config.providers[name].key())
        for name, endpoint in routes
    }

    # Each category's models by name, in configuration order.
    models = config.named()

    def capable(category: str, needed: set[str]) -> list[str]:
        return [name for name, model in models.get(category, {}).items() if needed <= set(model.capabilities)]

    def offering(category: str, *bases: str) -> list[str]:
        """Models with at least one of the base capabilities; a tool is registered only when this is non-empty."""
        return [name for name, model in models.get(category, {}).items() if set(bases) & set(model.capabilities)]

    def choose(category: str, name: str | None, needed: set[str]) -> tuple[Any, str, str]:
        """Resolve a call's model: the named model, else the only capable model, else the category default."""
        candidates = capable(category, needed)
        if name is None:
            default = config.defaults.get(category)
            if len(candidates) == 1:
                name = candidates[0]
            elif default in candidates:
                name = default
            elif candidates:
                raise ValueError(f"choose a model: {', '.join(candidates)}")
            else:
                raise ValueError(f"no {category} model supports {sorted(needed)}")
        elif name not in candidates:
            missing = sorted(needed - set(models[category][name].capabilities))
            raise ValueError(f"{name} lacks {missing}; capable models: {', '.join(candidates) or 'none'}")
        model = models[category][name]
        return endpoints[model.provider, model.endpoint], model.model, name

    def model_param(category: str, names: list[str]) -> Any:
        default = config.defaults.get(category)
        if len(names) == 1:
            omitted = f"Omit to use {names[0]}."
        elif default in names:
            omitted = f"Omit to use {default}, unless the call needs a capability that only another model has."
        else:
            omitted = "Omit only when a single model can serve the call; otherwise name the model."
        return Annotated[Literal[tuple(names)] | None, Field(description=f"Model from list_models. {omitted}")]

    # The tools of each category and the capabilities that put a model in each tool's enum (None: every model).
    tools = {
        "image": {"generate_image": {"generate"}, "edit_image": {"edit"}},
        "asr": {"transcribe_audio": {"text"}, "transcribe_audio_with_timestamps": {"segment", "word"}},
        "ocr": {"recognize_text": {"text"}, "recognize_text_with_layout": {"layout"}},
        "tts": {"generate_speech": {"voice", "reference"}, "voice_design": {"design"}},
        "video": {"generate_video": None},
        "omni": {"start_omni_agent": None},
        "decision": {"decide": None, "decide_batch": None},
    }

    def model_notes(category: str, model: Any) -> dict[str, list[str]]:
        """The model's API notes under their keys: its category, then each tool it serves."""
        scopes = notes.scopes(model.endpoint, model.model, category)
        served = [tool for tool, bases in tools[category].items() if bases is None or bases & set(model.capabilities)]
        return {key: rules for key in (category, *served) if (rules := [r for scope in scopes for r in scope.get(key, [])])}

    def listing(category: str, name: str, model: Any) -> dict:
        return {
            "model": name,
            "category": category,
            "description": model.description,
            "capabilities": model.capabilities,
        }

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def list_models(
        category: Annotated[Category | None, Field(description="Only models of this category.")] = None,
        capability: Annotated[
            str | None, Field(description="Only models with this capability, such as edit, word, design or frames.")
        ] = None,
    ) -> schemas.ListModelsResult:
        """List the configured models and category defaults, for choosing a model.

        Each model has its name to pass as model (the provider's model ID, or <provider>/<model ID> when several
        providers serve the same model ID in a category), its category, its description (configured, else a default from
        the API notes when available) and its capabilities.
        Capabilities name the calls a model can serve. image: generate, edit, reference (generate_image with
        references), mask; asr: text, segment and word (timestamp granularities), speaker, hotwords; ocr: text, layout
        (labeled blocks with positions); tts: voice (preset or registered voice IDs), reference (reference_audio),
        timestamps, design (voice_design); video: text, frames (first_frame or last_frame), reference (reference media);
        omni: image, audio (the media the model reads); decision: image, audio, video, pdf (file inputs beyond text and
        JSON).
        """
        return {
            "models": [
                listing(kind, name, item)
                for kind, named in models.items()
                for name, item in named.items()
                if category in (None, kind) and capability in (None, *item.capabilities)
            ],
            "defaults": config.defaults,
        }

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True})
    async def get_model_guide(
        model: Annotated[str, Field(description="Model name, as in list_models and the tools' model parameters.")],
        lang: Annotated[
            Literal["zh", "en"],
            Field(description="zh when the conversation is mainly in Chinese, else en; selects the edition of references published in both."),
        ],
        category: Annotated[
            Category | None,
            Field(description="The model's category, needed when its name is configured in several categories."),
        ] = None,
        update: Annotated[
            bool,
            Field(description="Download the reference files again when the user asks to refresh them; a failed download keeps the existing file."),
        ] = False,
        api_notes: Annotated[
            bool, Field(description="Include the model's API notes. Turn off only while they are still in your context.")
        ] = True,
        prompt_guide: Annotated[
            bool,
            Field(description="Include the family's prompt guide and fetch its files. Turn off when the same family's guide is still in your context, or while comparing candidate models' API notes; get the guide for the chosen model."),
        ] = True,
    ) -> schemas.ModelGuideResult:
        """Get a model's API notes and its family's prompt guide.

        API notes give accepted values, input limits, options and side effects such as billing, keyed by category
        (shared by its tools) or by tool. The prompt guide's notes name the sections of the vendor's reference files
        to read for the task and map their terms to the tool parameters; they and the API notes take precedence over
        what the files say about parameters, tools and output. Each file comes with its path and status; missing files
        are downloaded first. An existing file is reused for either lang, and update downloads it again in lang,
        keeping the existing file with an error when the download fails. A notes-only family returns family and notes;
        references is present when the guide has files. A model without a family has no prompt_guide.

        To read the sections the notes name, first search each file once with search_files or grep -n for its
        heading lines, such as "^#", and for any text anchors the notes name; this gives the line where each section
        starts. Then read each named section by its line range with offset and limit: from its heading to the line
        before the next heading at the same or a higher level. A parent heading's opening runs to its first
        subheading, and a named field or line runs to the end anchor the notes give. Read only those ranges.
        """
        kinds = [kind for kind, named in models.items() if model in named]
        if not kinds:
            known = dict.fromkeys(name for named in models.values() for name in named)
            raise ValueError(f"unknown model {model!r}; models: {', '.join(known)}")
        if category is None and len(kinds) > 1:
            raise ValueError(f"{model} is configured in {', '.join(kinds)}; pass its category")
        if category not in (None, *kinds):
            raise ValueError(f"no {category} model is named {model}; it is configured in {', '.join(kinds)}")
        category = category or kinds[0]
        item = models[category][model]
        result = listing(category, model, item)
        if api_notes:
            result["api_notes"] = model_notes(category, item)
        family = guides.family(category, item.model)
        if prompt_guide and family:
            notes = []
            references = []
            for name in (family, *guides.PROMPT_GUIDES[family].get("include", ())):
                guide = guides.PROMPT_GUIDES[name]
                notes.append(guide["notes"])
                if guide.get("files"):
                    references.extend(await guides.fetch(guide["files"], CACHE_DIR / "references" / name, lang, update))
            result["prompt_guide"] = {"family": family, "notes": "\n".join(n.strip() for n in notes) + "\n"}
            if references:
                result["prompt_guide"]["references"] = references
        return result

    def save_images(outputs: list[tuple[bytes, str]], name: str, output_path: str | None) -> list[str]:
        paths = []
        for index, (data, suffix) in enumerate(outputs):
            path = _output("image", name, suffix, output_path, index)
            path.write_bytes(data)
            paths.append(str(path))
        return paths

    if names := offering("image", "generate"):
        ImageModel = model_param("image", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def generate_image(
            prompt: Annotated[
                str,
                Field(description="Description of the image to generate."),
            ],
            model: ImageModel = None,
            references: Annotated[
                list[str] | None,
                Field(description="Absolute paths, in order, of images whose subject or style the new image should follow."),
            ] = None,
            size: schemas.ImageSize = None,
            quality: schemas.Quality = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.ImageResult:
            """Generate new images from a prompt and save them to files.

            Use for any new image, including one that follows the subject or style of images passed as references; use
            edit_image to change an existing image while keeping its other parts. Returns the model name, the
            absolute paths of the saved images and elapsed_ms.
            """
            endpoint, model_id, name = choose("image", model, {"generate"} | ({"reference"} if references else set()))
            started = time.perf_counter()
            outputs = await endpoint.generate_image(
                model_id, prompt, images=references, mask=None, size=size, quality=quality, options=options
            )
            elapsed_ms = _elapsed_ms(started)
            return {"model": name, "paths": save_images(outputs, name, output_path), "elapsed_ms": elapsed_ms}

    if names := offering("image", "edit"):
        EditModel = model_param("image", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def edit_image(
            prompt: Annotated[
                str,
                Field(description="The change to make and what must stay unchanged."),
            ],
            images: Annotated[
                list[str],
                Field(description="Absolute paths: the image to change first, then any images to take objects, people or style from."),
            ],
            model: EditModel = None,
            mask: Annotated[
                str | None, Field(description="Absolute path of a PNG mask over the first image; the API notes give its format.")
            ] = None,
            size: schemas.ImageSize = None,
            quality: schemas.Quality = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.ImageResult:
            """Edit an existing image according to a prompt and save the results to files.

            Use when an image should change while its other parts stay as they are; to make a new image that only
            borrows a subject or style, use generate_image with references. Returns the model name, the absolute
            paths of the saved images and elapsed_ms.
            """
            endpoint, model_id, name = choose("image", model, {"edit"} | ({"mask"} if mask else set()))
            started = time.perf_counter()
            outputs = await endpoint.generate_image(
                model_id, prompt, images=images, mask=mask, size=size, quality=quality, options=options
            )
            elapsed_ms = _elapsed_ms(started)
            return {"model": name, "paths": save_images(outputs, name, output_path), "elapsed_ms": elapsed_ms}

    if names := offering("asr", "text"):
        AsrModel = model_param("asr", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def transcribe_audio(
            file: schemas.AudioFile,
            model: AsrModel = None,
            language: schemas.Language = None,
            prompt: schemas.AsrPrompt = None,
            hotwords: schemas.Hotwords = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.TranscriptResult:
            """Transcribe an audio file to text.

            Use when only the words matter; use transcribe_audio_with_timestamps for timings or speaker labels. Saves
            the provider's response as a JSON file and returns the model name, the transcript text, the file's path
            and elapsed_ms.
            """
            endpoint, model_id, name = choose("asr", model, {"text"} | ({"hotwords"} if hotwords else set()))
            started = time.perf_counter()
            raw, result = await endpoint.transcribe(
                model_id,
                file,
                timestamps=None,
                speakers=False,
                language=language,
                prompt=prompt,
                hotwords=hotwords,
                options=options,
            )
            elapsed_ms = _elapsed_ms(started)
            path = _output("asr", name, "json", output_path)
            path.write_text(raw, encoding="utf-8")
            return {"model": name, "text": result["text"], "path": str(path), "elapsed_ms": elapsed_ms}

    if names := offering("asr", "segment", "word"):
        TimestampModel = model_param("asr", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def transcribe_audio_with_timestamps(
            file: schemas.AudioFile,
            granularity: Annotated[
                Literal["segment", "word"],
                Field(description="segment for phrase timings such as subtitles; word for per-word timings such as alignment or cutting."),
            ] = "segment",
            speakers: Annotated[bool, Field(description="Label each segment or word with its speaker.")] = False,
            model: TimestampModel = None,
            language: schemas.Language = None,
            prompt: schemas.AsrPrompt = None,
            hotwords: schemas.Hotwords = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.TimestampedTranscriptResult:
            """Transcribe an audio file with segment or word timestamps in seconds, optionally labeling speakers.

            Use for subtitles, alignment, cutting or speaker attribution; use transcribe_audio when only the text
            matters. Writes {text, duration?, segments: [{start, end, text, speaker?}], words: [{start, end, word,
            speaker?}]} to a JSON file, where either list may be empty, and the provider's response beside it; returns
            the text, both paths, the segment and word counts and elapsed_ms. Read the JSON file for the timings.
            """
            needed = {granularity} | ({"speaker"} if speakers else set()) | ({"hotwords"} if hotwords else set())
            endpoint, model_id, name = choose("asr", model, needed)
            started = time.perf_counter()
            raw, result = await endpoint.transcribe(
                model_id,
                file,
                timestamps=granularity,
                speakers=speakers,
                language=language,
                prompt=prompt,
                hotwords=hotwords,
                options=options,
            )
            elapsed_ms = _elapsed_ms(started)
            path = _output("asr", name, "json", output_path)
            raw_path = path.with_name(f"{path.stem}.raw.json")
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            raw_path.write_text(raw, encoding="utf-8")
            return {
                "model": name,
                "text": result["text"],
                "path": str(path),
                "raw_path": str(raw_path),
                "segments": len(result["segments"]),
                "words": len(result["words"]),
                "elapsed_ms": elapsed_ms,
            }

    if names := offering("ocr", "text"):
        OcrModel = model_param("ocr", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def recognize_text(
            file: schemas.DocumentFile,
            model: OcrModel = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.OcrTextResult:
            """Recognize the text of a document or image and save it as Markdown.

            Use when only the text matters; use recognize_text_with_layout for each block's label and position. An
            image counts as a one-page document; the API notes list the formats each model reads. Writes the pages to a
            Markdown file, each page opened by <!-- page N --> with N from 1, and the provider's response beside it;
            returns the model name, both paths, the page count, incomplete_pages (the pages whose text was cut
            short) and elapsed_ms. Read the Markdown file for the text.
            """
            endpoint, model_id, name = choose("ocr", model, {"text"})
            started = time.perf_counter()
            raw, result = await endpoint.recognize(model_id, file, layout=False, options=options)
            elapsed_ms = _elapsed_ms(started)
            path = _output("ocr", name, "md", output_path)
            raw_path = path.with_name(f"{path.stem}.raw.json")
            path.write_text(
                "\n\n".join(f"<!-- page {page['page']} -->\n\n{page['text']}" for page in result["pages"]) + "\n",
                encoding="utf-8",
            )
            raw_path.write_text(raw, encoding="utf-8")
            return {
                "model": name,
                "path": str(path),
                "raw_path": str(raw_path),
                "pages": result["page_count"],
                "incomplete_pages": [page["page"] for page in result["pages"] if not page["complete"]],
                "elapsed_ms": elapsed_ms,
            }

    if names := offering("ocr", "layout"):
        LayoutModel = model_param("ocr", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def recognize_text_with_layout(
            file: schemas.DocumentFile,
            model: LayoutModel = None,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.OcrLayoutResult:
            """Recognize the text of a document or image as labeled blocks with their positions on the page.

            Use when the position or kind of text matters, such as for cropping a table or figure or reading a form;
            use recognize_text when only the text matters. Writes {page_count, pages: [{page, complete, blocks:
            [{label, box, text}]}]} to a JSON file, and the provider's response beside it. page counts from 1;
            complete is false when the page's text was cut short; label is the provider's block type, with the known
            ones in the API notes; box is [x1, y1, x2, y2] from the page's top-left corner, scaled to 0-1000 of its
            width and height, so a pixel coordinate is value * width (or height) / 1000 at the size you render the
            page. Returns the model name, both paths, the page and block counts, incomplete_pages and elapsed_ms.
            """
            endpoint, model_id, name = choose("ocr", model, {"layout"})
            started = time.perf_counter()
            raw, result = await endpoint.recognize(model_id, file, layout=True, options=options)
            elapsed_ms = _elapsed_ms(started)
            path = _output("ocr", name, "json", output_path)
            raw_path = path.with_name(f"{path.stem}.raw.json")
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            raw_path.write_text(raw, encoding="utf-8")
            return {
                "model": name,
                "path": str(path),
                "raw_path": str(raw_path),
                "pages": result["page_count"],
                "blocks": sum(len(page["blocks"]) for page in result["pages"]),
                "incomplete_pages": [page["page"] for page in result["pages"] if not page["complete"]],
                "elapsed_ms": elapsed_ms,
            }

    if names := offering("tts", "voice", "reference"):
        TtsModel = model_param("tts", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def generate_speech(
            input: Annotated[
                str,
                Field(description="The exact words to speak."),
            ],
            model: TtsModel = None,
            voice: Annotated[str | None, Field(description="Preset or registered voice ID.")] = None,
            reference_audio: Annotated[
                str | None, Field(description="Absolute path of a voice sample to imitate in this request.")
            ] = None,
            instructions: Annotated[str | None, Field(description="Performance or context direction; the API notes say how the model takes it.")] = None,
            response_format: Annotated[str | None, Field(description="Audio format, such as mp3 or wav.")] = None,
            speed: Annotated[float | None, Field(description="Speaking speed multiplier, for models that take one; 1.0 is normal.")] = None,
            timestamps: Annotated[
                bool, Field(description="Also write segment and word timestamps to a JSON file beside the audio, for models that return them.")
            ] = False,
            options: schemas.Options = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.SpeechResult:
            """Synthesize speech from text and save it to an audio file.

            The voice is either voice, a preset or registered voice ID such as one from voice_design, or
            reference_audio, a sample the model imitates for this request only. input is spoken verbatim, so it holds
            only the words to say. Returns the model name, the audio path and elapsed_ms, plus timestamps_path, a JSON
            file of the timings, when the model returns them.
            """
            if not voice and not reference_audio:
                raise ValueError("give voice or reference_audio")
            requested = {"voice": voice, "reference": reference_audio, "timestamps": timestamps}
            endpoint, model_id, name = choose("tts", model, {key for key, value in requested.items() if value})
            started = time.perf_counter()
            data, suffix, subtitles = await endpoint.synthesize(
                model_id,
                input,
                voice=voice,
                reference_audio=reference_audio,
                instructions=instructions,
                response_format=response_format,
                speed=speed,
                timestamps=timestamps,
                options=options,
            )
            elapsed_ms = _elapsed_ms(started)
            path = _output("tts", name, suffix, output_path)
            path.write_bytes(data)
            result: schemas.SpeechResult = {"model": name, "path": str(path), "elapsed_ms": elapsed_ms}
            if subtitles is not None:
                timestamps_path = path.with_suffix(".json")
                timestamps_path.write_text(json.dumps({"text": input} | subtitles, ensure_ascii=False), encoding="utf-8")
                result["timestamps_path"] = str(timestamps_path)
            return result

    if names := offering("tts", "design"):
        DesignModel = model_param("tts", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def voice_design(
            description: Annotated[
                str,
                Field(description="Lasting traits of the voice in one or two sentences: age, gender, timbre, accent and baseline manner."),
            ],
            model: DesignModel = None,
            preview_text: Annotated[
                str | None, Field(description="Text spoken in the preview, for models that take one.")
            ] = None,
            voice_id: Annotated[str | None, Field(description="ID to assign, for models that let you choose it.")] = None,
            output_path: schemas.OutputPath = None,
        ) -> schemas.VoiceDesignResult:
            """Create a reusable voice from a description and save a preview clip.

            Use when no preset voice fits; afterwards pass the returned voice_id as voice to generate_speech, with a
            model from the same provider. Returns the model name, the new voice ID, the preview's path and elapsed_ms.
            """
            endpoint, model_id, name = choose("tts", model, {"design"})
            started = time.perf_counter()
            new_id, data, suffix = await endpoint.design_voice(
                model_id, description, preview_text=preview_text, voice_id=voice_id
            )
            elapsed_ms = _elapsed_ms(started)
            path = _output("tts", name, suffix, output_path)
            path.write_bytes(data)
            return {"model": name, "voice_id": new_id, "preview_path": str(path), "elapsed_ms": elapsed_ms}

    if names := list(models.get("video", {})):
        VideoModel = model_param("video", names)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def generate_video(
            prompt: Annotated[
                str,
                Field(description="Description of the video to generate."),
            ],
            model: VideoModel = None,
            first_frame: Annotated[
                str | None,
                Field(description="Image the video opens on: an absolute path, or a URL or asset URI where the model's API accepts one."),
            ] = None,
            last_frame: Annotated[
                str | None, Field(description="Image the video ends on, in the same forms as first_frame.")
            ] = None,
            reference_images: Annotated[
                list[str] | None,
                Field(description="Images whose subjects, objects or style the video should follow."),
            ] = None,
            reference_videos: Annotated[
                list[str] | None,
                Field(description="Videos whose subjects, motion or camera work the video should follow, or the video to edit or extend."),
            ] = None,
            reference_audios: Annotated[
                list[str] | None,
                Field(description="Audio whose voice, music or sound the video should follow."),
            ] = None,
            aspect_ratio: Annotated[str | None, Field(description="Such as 16:9.")] = None,
            size: Annotated[
                str | None, Field(description="WIDTHxHEIGHT, for models that take a pixel size instead of aspect_ratio and resolution.")
            ] = None,
            resolution: Annotated[str | None, Field(description="Resolution tier, such as 720p, for models that take one.")] = None,
            seconds: Annotated[
                int | None,
                Field(description="Duration in whole seconds within the model's range in the API notes, such as 8."),
            ] = None,
            options: schemas.Options = None,
        ) -> schemas.VideoJobSubmitted:
            """Submit a video generation job and return without waiting for the video.

            The video can come from the prompt alone, open or close on first_frame and last_frame images, or follow
            reference images, videos and audios for subjects, style, motion or sound; the API notes say which inputs
            each model accepts and combines. Media inputs are absolute paths, or URLs and asset URIs (such as asset://ID)
            where the model's API accepts them. Jobs usually take minutes: poll get_video_job with video_id set to the
            returned id and the same model until the job completes or fails. When the job completes, get_video_job saves
            the video; pass output_path to get_video_job. Returns the provider's job, including its id, and the model
            name.
            """
            needed = ({"frames"} if first_frame or last_frame else set()) | (
                {"reference"} if reference_images or reference_videos or reference_audios else set()
            )
            endpoint, model_id, name = choose("video", model, needed or {"text"})
            job = await endpoint.generate_video(
                model_id,
                prompt,
                first_frame=first_frame,
                last_frame=last_frame,
                images=reference_images,
                videos=reference_videos,
                audios=reference_audios,
                aspect_ratio=aspect_ratio,
                size=size,
                resolution=resolution,
                seconds=None if seconds is None else str(seconds),
                options=options,
            )
            # Job bodies may carry the provider's model ID; get_video_job takes the model's name.
            return job | {"model": name}

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS | {"idempotentHint": True})
        async def get_video_job(
            model: Annotated[Literal[tuple(names)], Field(description="The model the job was submitted to.")],
            video_id: Annotated[str, Field(description="The id that generate_video returned.")],
            output_path: schemas.OutputPath = None,
        ) -> schemas.VideoJobResult:
            """Check a job from generate_video and download the video once it is done.

            status is queued, running, completed or failed; while the job is queued or running, wait about 30 seconds
            before checking again. When completed, the video is saved and its path returned with the provider's job;
            when failed, the job carries the provider's error.
            """
            video_model = models["video"][model]
            job, status, data, suffix = await endpoints[video_model.provider, video_model.endpoint].get_video(
                video_model.model, video_id
            )
            result = {"status": status, "job": job}
            if data is not None:
                path = _output("video", model, suffix, output_path)
                path.write_bytes(data)
                result["path"] = str(path)
            return result

    if names := list(models.get("omni", {})):
        OmniModel = model_param("omni", names)
        agents = OmniAgents(
            {name: (model, config.providers[model.provider]) for name, model in models["omni"].items()}, mcp, CACHE_DIR
        )

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def start_omni_agent(
            task: Annotated[
                str,
                Field(description="The question to answer and the absolute path of every source it concerns, with any constraints such as timing precision or a tool-call budget."),
            ],
            ctx: Context,
            model: OmniModel = None,
            cwd: Annotated[
                str | None,
                Field(description="Absolute path of the working directory for the agent's files and shell commands. Omit to use the client session's directory, else the server's working directory."),
            ] = None,
        ) -> schemas.OmniAgentBrief:
            """Start an omni agent that analyzes images, audio and video, and return at once with its agent_id.

            The agent works in the background on the omni model: it reads files and runs shell commands, such as
            ffmpeg and ffprobe, in its working directory, cwd, for all its runs, and can call list_models,
            get_model_guide and the transcription tools. Wait for it with wait_omni_agents, then read its answer and
            tool calls with get_omni_agent. Agents live in server memory, so a server restart loses them, running or
            not. Returns the agent_id, run_id, status and model.
            """
            _, _, name = choose("omni", model, set())
            directory = _working_dir(cwd, ctx.request_context.meta if ctx.request_context else None)
            return await agents.start(task, name, directory)

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def continue_omni_agent(
            agent_id: schemas.AgentId,
            message: Annotated[
                str, Field(description="A follow-up question or correction, such as a new question about the same media.")
            ],
        ) -> schemas.OmniAgentContinuation:
            """Send an omni agent a follow-up message.

            While the agent's run is active, the message joins that run and enters the conversation before the next
            model request: delivery is current_run, with a message_id whose state get_omni_agent reports. Once the run
            has ended, the message starts a new run on the agent's full conversation, billed like the first: delivery
            is new_run, with the new run_id. delivery is undelivered when the run the message waited for was stopped or
            ended before taking messages. Returns the agent_id, run_id, status, model and delivery.
            """
            return await agents.continue_(agent_id, message)

        @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
        def get_omni_agent(
            agent_id: schemas.AgentId,
            offset: Annotated[
                int, Field(ge=0, description="Offset into the tool calls, counted from the latest; pass next_offset for older ones.")
            ] = 0,
        ) -> schemas.OmniAgentState:
            """Get an omni agent's status, current run elapsed_ms, its answer or error, and a page of the tool calls it made.

            status is running, completed, failed or cancelled; elapsed_ms measures the current run from its start until
            it settled (or now while running); output holds a completed run's answer, and error says
            why a run failed or was cancelled. tool_calls gives a page of up to 20 calls across the agent's runs, in
            the order they were made, each with its tool_call_id, run_id, tool, args, state (running, completed, failed
            or interrupted) and result, so shell commands show with their output. Offset 0 selects the latest page;
            next_offset selects an older page. tool_calls_total is the total call count. A result over 4000 characters
            is truncated, and result_path names the file with the full result. messages gives the state of each message
            that joined a run: queued, in_history, or undelivered when the run ended first.
            """
            return agents.get(agent_id, offset)

        @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
        async def wait_omni_agents(
            agent_ids: Annotated[list[str], Field(min_length=1, description="agent_ids from start_omni_agent.")],
            timeout_seconds: Annotated[float, Field(gt=0, le=240, description="Longest wait.")] = 30,
        ) -> schemas.WaitOmniAgentsResult:
            """Wait until the current run of any of the omni agents ends, or the timeout passes.

            Returns as soon as one agent is completed, failed or cancelled, including one that already was, so drop
            that agent from agent_ids before waiting for the others. A timeout leaves the agents running: check them
            with get_omni_agent, then wait again, continue or stop. Returns timed_out and each agent's agent_id,
            run_id, status and model; get_omni_agent gives the answer.
            """
            return await agents.wait(agent_ids, timeout_seconds)

        @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False})
        async def stop_omni_agent(agent_id: schemas.AgentId) -> schemas.OmniAgentBrief:
            """Cancel an omni agent's current run, keeping the conversation so far.

            Tool calls in progress are interrupted and their results lost; continue_omni_agent starts a new run from
            the conversation. A provider request in flight, such as a transcription, may still complete and be billed.
            Returns the agent_id, run_id, status and model.
            """
            return await agents.stop(agent_id)

    if names := list(models.get("decision", {})):
        DecisionModel = model_param("decision", names)

        async def evaluate(
            record: schemas.Record, questions: schemas.Questions, model: str | None, options: schemas.Options, prefix: int,
            cache: dict[str, asyncio.Task[systemone.DecisionFile] | None],
        ) -> dict:
            if record.state is None and not record.files:
                raise ValueError("give state or files")
            # Media can narrow an ambiguous choice, including .ts files whose type depends on their contents.
            if (
                model is None and len(models["decision"]) > 1 and "decision" not in config.defaults
                and not any(systemone.file_type(path)[0] in {"image", "audio", "video", "pdf"} for path in record.files or [])
            ):
                choose("decision", None, set())
            files = []
            for path in record.files or []:
                if path in cache:
                    if cache[path] is None:
                        cache[path] = asyncio.create_task(asyncio.to_thread(systemone.load_file, path))
                    files.append(await cache[path])
                else:
                    files.append(await asyncio.to_thread(systemone.load_file, path))
            needed = {kind for _, kind, _, _ in files if kind != "text"}
            endpoint, model_id, name = choose("decision", model, needed)
            started = time.perf_counter()
            result = await endpoint.decide(model_id, questions, record.state, files, prefix, options)
            return result | {"model": name, "elapsed_ms": _elapsed_ms(started)}

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def decide(
            questions: schemas.Questions,
            state: schemas.State = None,
            files: schemas.Files = None,
            model: DecisionModel = None,
            options: schemas.Options = None,
        ) -> schemas.DecisionResult:
            """Evaluate named questions over one subject supplied as state, files, or both.

            Returns model, elapsed_ms, usage and answers keyed by question ID. A noul gives the probability of true, a
            choice gives the selected option, and a score gives the expected level with its legend. A question may
            return a refusal. Answers include probabilities and confidence when the provider returns them.
            Use decide_batch to apply the same questions to multiple subjects.
            """
            return await evaluate(schemas.Record(state=state, files=files), questions, model, options, 0, {})

        @mcp.tool(annotations=PROVIDER_API_ANNOTATIONS)
        async def decide_batch(
            questions: schemas.Questions,
            records: Annotated[list[SkipValidation[schemas.Record]], Field(min_length=1, description="Independent subjects, each with the same state and files fields as decide. Put shared reference files first in every files list.")],
            model: DecisionModel = None,
            options: schemas.Options = None,
        ) -> schemas.BatchDecisionResult:
            """Evaluate the same questions over a batch of independent records, one request per record.

            Returns results in input order and the batch's wall-clock elapsed_ms. Each entry is a decide result
            (model, elapsed_ms for that provider request, answers and usage) or a record-level error. If every record
            fails, the tool returns an error.
            """
            # Validate inside the batch so a malformed record has its own error alongside the successful results.
            started = time.perf_counter()
            parsed = []
            for record in records:
                try:
                    parsed.append(schemas.Record.model_validate(record))
                except ValidationError as error:
                    parsed.append(error)
            valid = [r for r in parsed if isinstance(r, schemas.Record)]
            shared_state = bool(valid) and valid[0].state is not None and all(r.state == valid[0].state for r in valid)
            prefix = 0 if shared_state else systemone.shared_prefix(r.files or [] for r in valid)
            counts = Counter(path for record in valid for path in record.files or [])
            cache = {path: None for path, count in counts.items() if count > 1}
            limit = asyncio.Semaphore(4)

            async def run(record: schemas.Record | ValidationError) -> dict:
                if isinstance(record, ValidationError):
                    raise record
                async with limit:
                    return await evaluate(record, questions, model, options, prefix, cache)

            outcomes = await asyncio.gather(*(run(r) for r in parsed), return_exceptions=True)
            if all(isinstance(outcome, Exception) for outcome in outcomes):
                raise ValueError("all decision records failed: " + "; ".join(f"[{i}] {e}" for i, e in enumerate(outcomes)))
            return {
                "results": [{"error": str(r)} if isinstance(r, Exception) else r for r in outcomes],
                "elapsed_ms": _elapsed_ms(started),
            }

    return mcp
