"""The API notes of api-notes.toml, whose header describes their scope and layout."""

import fnmatch
import tomllib
from pathlib import Path

from . import decision_dialect, matching_names, notes_name

API_NOTES = tomllib.loads((Path(__file__).parent / "api-notes.toml").read_text(encoding="utf-8"))


def _entry(endpoint: str, model: str) -> dict:
    """The model's entry under the endpoint, the first whose name or an alias matches it as a glob; empty when it has
    none."""
    matching = matching_names(model)
    return next(
        (
            entry
            for key, entry in API_NOTES.get(endpoint, {}).get("models", {}).items()
            if any(
                fnmatch.fnmatchcase(name, notes_name(glob))
                for name in matching
                for glob in (key, *entry.get("aliases", []))
            )
        ),
        {},
    )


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
    protocol = dialect.removeprefix("vllm/")
    entry = _entry(dialect, model)
    if dialect == protocol:
        return API_NOTES[protocol], entry
    if not entry and endpoint == dialect:
        capabilities = _entry(protocol, model).get("capabilities")
        if capabilities is not None:
            entry = {"capabilities": capabilities}
    return API_NOTES[protocol], API_NOTES[dialect], entry
