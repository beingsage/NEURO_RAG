"""Versioned JSONL records shared by memory retrieval benchmarks.

The format keeps candidates and queries separate and uses stable IDs so each
retriever can consume the same evidence labels without depending on row order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


SCHEMA_VERSION = 1


def episode_record(
    *,
    episode_id: str,
    dataset: str,
    split: str,
    source_id: str,
    text: str = "",
    modalities: Sequence[str] = ("text",),
    structured: Mapping[str, Any] | None = None,
    graph_triples: Sequence[Sequence[Any]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "episode",
        "episode_id": str(episode_id),
        "dataset": str(dataset),
        "split": str(split),
        "source_id": str(source_id),
        "modalities": sorted({str(modality) for modality in modalities}),
        "text": str(text or ""),
        "structured": dict(structured or {}),
        "graph_triples": [list(triple) for triple in graph_triples],
        "metadata": dict(metadata or {}),
    }


def query_record(
    *,
    query_id: str,
    dataset: str,
    split: str,
    source_id: str,
    query_type: str,
    text: str,
    relevant_episode_ids: Sequence[str],
    answerable: bool,
    modalities: Sequence[str] = ("text",),
    structured_cue: Mapping[str, Any] | None = None,
    graph_cue: Sequence[Any] | None = None,
    relevant_graph_triples: Sequence[Sequence[Any]] = (),
    evidence_spans: Sequence[Mapping[str, Any]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    relevant_ids = sorted({str(episode_id) for episode_id in relevant_episode_ids})
    if bool(answerable) != bool(relevant_ids):
        raise ValueError("answerable must match whether relevant_episode_ids is non-empty")
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "query",
        "query_id": str(query_id),
        "dataset": str(dataset),
        "split": str(split),
        "source_id": str(source_id),
        "query_type": str(query_type),
        "modalities": sorted({str(modality) for modality in modalities}),
        "cue": {
            "text": str(text or ""),
            "structured": dict(structured_cue or {}),
            "graph_triple": list(graph_cue) if graph_cue is not None else None,
        },
        "relevant_episode_ids": relevant_ids,
        "relevant_graph_triples": [list(triple) for triple in relevant_graph_triples],
        "evidence_spans": [dict(span) for span in evidence_spans],
        "answerable": bool(answerable),
        "metadata": dict(metadata or {}),
    }


def validate_records(
    episodes: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]]
) -> None:
    """Validate versions, required fields, uniqueness, and evidence references."""
    episode_ids: set[str] = set()
    for record in episodes:
        if record.get("schema_version") != SCHEMA_VERSION or record.get("record_type") != "episode":
            raise ValueError("Episode record has an unsupported schema version or record_type")
        episode_id = str(record.get("episode_id", ""))
        if not episode_id or episode_id in episode_ids:
            raise ValueError(f"Episode IDs must be non-empty and unique; invalid ID: {episode_id!r}")
        if not isinstance(record.get("modalities"), list) or not isinstance(record.get("metadata"), dict):
            raise ValueError(f"Episode {episode_id!r} has invalid modalities or metadata")
        episode_ids.add(episode_id)

    query_ids: set[str] = set()
    for record in queries:
        if record.get("schema_version") != SCHEMA_VERSION or record.get("record_type") != "query":
            raise ValueError("Query record has an unsupported schema version or record_type")
        query_id = str(record.get("query_id", ""))
        if not query_id or query_id in query_ids:
            raise ValueError(f"Query IDs must be non-empty and unique; invalid ID: {query_id!r}")
        query_ids.add(query_id)
        relevant = [str(value) for value in record.get("relevant_episode_ids", [])]
        missing = sorted(set(relevant) - episode_ids)
        if missing:
            raise ValueError(f"Query {query_id!r} references unknown episode IDs: {missing[:5]}")
        if bool(record.get("answerable")) != bool(relevant):
            raise ValueError(f"Query {query_id!r} has inconsistent answerability and evidence IDs")
        if not isinstance(record.get("cue"), dict) or not isinstance(record.get("metadata"), dict):
            raise ValueError(f"Query {query_id!r} has invalid cue or metadata")


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on {path}:{line_number}")
            records.append(record)
    return records


def write_dataset_jsonl(
    directory: Path | str,
    episodes: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
) -> Tuple[Path, Path]:
    validate_records(episodes, queries)
    root = Path(directory)
    episode_path = root / "episodes.jsonl"
    query_path = root / "queries.jsonl"
    write_jsonl(episode_path, episodes)
    write_jsonl(query_path, queries)
    return episode_path, query_path

