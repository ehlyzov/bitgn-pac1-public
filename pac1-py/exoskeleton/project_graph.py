from __future__ import annotations

import re
from pathlib import Path


def entity_ids_matching_query(ref: str, content: str, query: str) -> set[str]:
    query_key = _match_key(query)
    values = _metadata_values(content, {"id", "alias", "aliases", "kind", "name"})
    heading = project_name(content)
    if heading:
        values.add(heading)
    stem = Path(ref).stem
    values.add(stem)
    entity_ids = {value for value in values if value.startswith("entity.")}
    if not entity_ids and stem:
        entity_ids.add(f"entity.{stem}")
    if any(_match_key(value) == query_key for value in values):
        return entity_ids
    if query_key and query_key in _match_key(content):
        return entity_ids
    return set()


def project_name(content: str) -> str | None:
    for line in content.splitlines():
        match = re.match(r"^\s*#\s+(.+?)\s*$", line)
        if match:
            return match.group(1).strip()
    return None


def project_linked_entities(content: str) -> set[str]:
    return {
        value
        for value in _metadata_values(content, {"linked_entities", "entities"})
        if value.startswith("entity.")
    }


def metadata_values(content: str, keys: set[str]) -> set[str]:
    return _metadata_values(content, {key.lower() for key in keys})


def metadata_first_value(content: str, key: str) -> str | None:
    values = _metadata_values(content, {key.lower()})
    return sorted(values, key=str.casefold)[0] if values else None


def _metadata_values(content: str, keys: set[str]) -> set[str]:
    values: set[str] = set()
    active_list_key: str | None = None
    for line in content.splitlines():
        key_match = re.match(r"^\s*-\s*([A-Za-z_][A-Za-z0-9_-]*):\s*(.*?)\s*$", line)
        if key_match:
            key = key_match.group(1).strip().lower()
            value = _strip_markup(key_match.group(2))
            active_list_key = key if key in keys and not value else None
            if key in keys and value:
                values.add(value)
            continue

        list_match = re.match(r"^\s+-\s+(.+?)\s*$", line)
        if list_match and active_list_key in keys:
            value = _strip_markup(list_match.group(1))
            if value:
                values.add(value)
            continue

        if line.strip() and not line.startswith((" ", "\t")):
            active_list_key = None
    return values


def _strip_markup(value: str) -> str:
    return value.strip().strip("`").strip("\"'")


def _match_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))
