"""Model data looked up by endpoint and model ID: API notes and default capabilities in api-notes.toml, prompt guides
in prompt-guides.toml. Each file's header states its scope; data of another kind goes in a file of its own."""

import re

# A trailing date version: -YYMMDD on Ark, -YYYY-MM-DD on OpenAI snapshots.
DATE = re.compile(r"-(\d{6}|\d{4}-\d{2}-\d{2})$")


def notes_name(model: str) -> str:
    """Catalog names compare case-insensitively, after the last "/" of a repo ID or path."""
    return model.rsplit("/", 1)[-1].lower()


def matching_names(model: str) -> set[str]:
    """A model ID's names to match: with and without a trailing date version."""
    name = notes_name(model)
    return {name, DATE.sub("", name)}


def decision_dialect(endpoint: str, model: str) -> str:
    """Resolve a decision model's wire protocol on a shared gateway."""
    name = DATE.sub("", notes_name(model))
    if endpoint == "openai" and (not name.startswith("gpt-") or name.startswith("gpt-oss")):
        return "vllm/openai"
    if endpoint == "ark" or endpoint == "systemone" and name.startswith("doubao-"):
        return "ark/systemone"
    if endpoint == "systemone" and not name.startswith("jev-"):
        return "vllm/systemone"
    return endpoint
