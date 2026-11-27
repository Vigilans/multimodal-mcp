"""The API notes of api-notes.toml, whose header describes their scope and layout."""

import fnmatch
import tomllib
from pathlib import Path

from . import decision_dialect, matching_names, notes_name

API_NOTES = tomllib.loads((Path(__file__).parent / "api-notes.toml").read_text(encoding="utf-8"))


def _is_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in "*?[")


def _entry(endpoint: str, model: str) -> dict:
    """The model's entry under the endpoint: exact name first, then longest -/_ boundary prefix on vllm/*, then globs;
    empty when it has none."""
    matching = matching_names(model)
    entries = [
        (entry, [notes_name(pattern) for pattern in (key, *entry.get("aliases", []))])
        for key, entry in API_NOTES.get(endpoint, {}).get("models", {}).items()
    ]
    for entry, patterns in entries:
        if any(not _is_glob(p) and name == p for name in matching for p in patterns):
            return entry
    if endpoint.startswith("vllm/"):
        best = max(
            (
                (len(p), entry)
                for entry, patterns in entries
                for p in patterns
                if not _is_glob(p) and any(name.startswith((f"{p}-", f"{p}_")) for name in matching)
            ),
            key=lambda item: item[0],
            default=None,
        )
        if best is not None:
            return best[1]
    for entry, patterns in entries:
        if any(_is_glob(p) and fnmatch.fnmatchcase(name, p) for name in matching for p in patterns):
            return entry
    return {}


def model_dialect(endpoint: str, model: str, category: str) -> str:
    if category == "decision":
        return decision_dialect(endpoint, model)
    # Omni models speak OpenAI chat completions on every endpoint.
    if category == "omni" and endpoint != "vllm/openai":
        endpoint = "openai"
    if endpoint == "openai" and _entry("vllm/openai", model):
        return "vllm/openai"
    return endpoint


def scopes(endpoint: str, model: str, category: str) -> tuple[dict, ...]:
    """Applicable API notes from protocol to dialect to model. The model entry supplies default capabilities."""
    dialect = model_dialect(endpoint, model, category)
    protocol = dialect.rpartition("/")[2]
    entry = _entry(dialect, model)
    if dialect == protocol:
        return API_NOTES[protocol], entry
    if not entry and endpoint == dialect:
        capabilities = _entry(protocol, model).get("capabilities")
        if capabilities is not None:
            entry = {"capabilities": capabilities}
    return API_NOTES[protocol], API_NOTES[dialect], entry
