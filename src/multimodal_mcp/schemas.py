"""MCP tool input and output schemas.

Output types that pass through provider payloads allow extra keys so upstream fields survive serialization.
"""

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, with_config

from .config import Category

# Shared tool input types.

OutputPath = Annotated[
    str | None,
    Field(description="Absolute path for the result file; a file already at that path is replaced. Defaults to a dated cache directory."),
]
Options = Annotated[
    dict[str, Any] | None,
    Field(description="Endpoint-specific request fields, merged into the request body."),
]
ImageSize = Annotated[
    str | None,
    Field(description="WIDTHxHEIGHT, an aspect ratio such as 16:9, or a size tier such as 2K, as the model supports."),
]
Quality = Annotated[str | None, Field(description="Rendering quality, for models that take one; the API notes list the values.")]
AudioFile = Annotated[str, Field(description="Absolute path of the audio file.")]
Language = Annotated[
    str | None,
    Field(description="Speech language, in the format in the API notes, such as en or en-US. Omit to auto-detect."),
]
AsrPrompt = Annotated[
    str | None,
    Field(description="Text that steers the recognizer, for models that take one; the API notes say how each model reads it."),
]
Hotwords = Annotated[list[str] | None, Field(description="Names and terms the recognizer should favor.")]
DocumentFile = Annotated[str, Field(description="Absolute path of the document or image.")]
AgentId = Annotated[str, Field(description="The agent_id that start_omni_agent returned.")]


class Noul(TypedDict):
    type: Literal["noul"]
    instructions: str
    criteria: NotRequired[dict[Literal["true", "false"], str]]


class Choice(TypedDict):
    type: Literal["choice"]
    instructions: str
    criteria: Annotated[dict[str, str], Field(min_length=1)]


class Score(TypedDict):
    type: Literal["score"]
    instructions: str
    criteria: Annotated[list[str], Field(min_length=1)]


Questions = Annotated[
    dict[str, Annotated[Noul | Choice | Score, Field(discriminator="type")]],
    Field(min_length=1, description="Questions keyed by answer ID."),
]
State = Annotated[
    str | dict[str, Any] | list[Any] | None,
    Field(description="Evidence shared by all questions: text, a JSON object or a JSON array."),
]
Files = Annotated[
    list[str] | None,
    Field(description="Absolute paths, in order, of UTF-8 text, media or PDF files."),
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: State = None
    files: Files = None


# Tool output types, driving each tool's advertised outputSchema.


class ModelInfo(TypedDict):
    model: str
    category: Category
    description: str
    capabilities: list[str]


class ListModelsResult(TypedDict):
    models: list[ModelInfo]
    defaults: dict[Category, str]


class PromptGuideReference(TypedDict):
    path: str
    status: Literal["present", "downloaded", "missing"]
    error: NotRequired[str]


class PromptGuide(TypedDict):
    family: str
    notes: str
    references: NotRequired[list[PromptGuideReference]]


class ModelGuideResult(ModelInfo):
    api_notes: NotRequired[dict[str, list[str]]]
    prompt_guide: NotRequired[PromptGuide]


class ImageResult(TypedDict):
    model: str
    paths: list[str]
    elapsed_ms: int


class TranscriptResult(TypedDict):
    model: str
    text: str
    path: str
    elapsed_ms: int


class TimestampedTranscriptResult(TypedDict):
    model: str
    text: str
    path: str
    raw_path: str
    segments: int
    words: int
    elapsed_ms: int


class OcrTextResult(TypedDict):
    model: str
    path: str
    raw_path: str
    pages: int
    incomplete_pages: list[int]
    elapsed_ms: int


class OcrLayoutResult(OcrTextResult):
    blocks: int


class SpeechResult(TypedDict):
    model: str
    path: str
    elapsed_ms: int
    timestamps_path: NotRequired[str]


class VoiceDesignResult(TypedDict):
    model: str
    voice_id: str
    preview_path: str
    elapsed_ms: int


@with_config(ConfigDict(extra="allow"))
class VideoJobSubmitted(TypedDict):
    id: str
    model: str


class VideoJobResult(TypedDict):
    status: Literal["queued", "running", "completed", "failed"] | str
    job: dict[str, Any]
    path: NotRequired[str]


OmniStatus = Literal["running", "completed", "failed", "cancelled"]


class OmniAgentBrief(TypedDict):
    agent_id: str
    run_id: str
    status: OmniStatus
    model: str


class OmniAgentContinuation(OmniAgentBrief):
    delivery: Literal["current_run", "new_run", "undelivered"]
    message_id: NotRequired[str]


class OmniToolCall(TypedDict):
    tool_call_id: str
    run_id: str
    tool: str
    args: dict[str, Any]
    state: Literal["running", "completed", "failed", "interrupted"]
    result: NotRequired[str]
    result_path: NotRequired[str]


class OmniMessage(TypedDict):
    message_id: str
    run_id: str
    state: Literal["queued", "in_history", "undelivered"]


class OmniAgentState(OmniAgentBrief):
    elapsed_ms: int
    tool_calls_total: int
    offset: int
    next_offset: int | None
    tool_calls: list[OmniToolCall]
    output: NotRequired[str | None]
    error: NotRequired[str | None]
    messages: NotRequired[list[OmniMessage]]


class WaitOmniAgentsResult(TypedDict):
    timed_out: bool
    agents: list[OmniAgentBrief]


Number = Annotated[int | float, WithJsonSchema({"type": "number"})]


@with_config(ConfigDict(extra="allow"))
class NoulAnswer(TypedDict):
    type: Literal["noul"]
    noul: Number | None
    confidence: NotRequired[Number | None]


@with_config(ConfigDict(extra="allow"))
class ChoiceAnswer(TypedDict):
    type: Literal["choice"]
    choice: str | None
    probabilities: NotRequired[dict[str, Number] | None]
    confidence: NotRequired[Number | None]


@with_config(ConfigDict(extra="allow"))
class ScoreAnswer(TypedDict):
    type: Literal["score"]
    score: Number | None
    legend: NotRequired[dict[str, str] | None]
    probabilities: NotRequired[dict[str, Number] | None]
    confidence: NotRequired[Number | None]


@with_config(ConfigDict(extra="allow"))
class RefusalAnswer(TypedDict):
    type: Literal["refusal"]


Answer = Annotated[NoulAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer, Field(discriminator="type")]


@with_config(ConfigDict(extra="allow"))
class DecisionResult(TypedDict):
    model: str
    answers: dict[str, Answer]
    elapsed_ms: int
    usage: NotRequired[dict[str, Any] | None]


class RecordError(TypedDict):
    error: str


class BatchDecisionResult(TypedDict):
    results: list[DecisionResult | RecordError]
    elapsed_ms: int
