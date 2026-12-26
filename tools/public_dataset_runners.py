#!/usr/bin/env python3
"""Run evidence-labeled retrieval evaluation on public memory benchmarks.

LoCoMo-10, LongMemEval-S, and FB15k-237 are supported end-to-end retrieval
benchmarks. FB15k-237 uses filtered all-entity DistMult and ComplEx link
prediction adapters; old illustrative scores from the invalid scorer are not reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (
    BASELINES,
    RETRIEVAL_COMPARISON_METRICS,
    _git_sha,
    _paired_query_comparisons,
    _seed_level_summary,
    assess_evidence_status,
    evaluate_baseline,
)
from tools.retrieval_schema import episode_record, query_record, write_dataset_jsonl

DATA_ROOT = ROOT / "data"
FB15K237_URL = "https://raw.githubusercontent.com/TimDettmers/ConvE/master/FB15k-237.tar.gz"
LOCOMO_DATA_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LONGMEMEVAL_DATA_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)
LOCOMO_DEFAULT_METHODS = (
    "spiking_multimodal_memory",
    "bm25",
    "dense_vector_rag",
    "semantic_vector_rag",
)
LONGMEMEVAL_DEFAULT_METHODS = ("bm25", "dense_vector_rag", "semantic_vector_rag")


def _evaluation_source_sha256() -> str:
    digest = hashlib.sha256()
    for relative_path in (
        "benchmark.py",
        "spiking_multimodal_memory.py",
        "tools/public_dataset_runners.py",
        "tools/retrieval_schema.py",
        "tools/fb15k237_link_prediction.py",
    ):
        path = ROOT / relative_path
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


NEURAL_RETRIEVAL_METHODS = {
    "spiking_multimodal_memory",
    "hybrid_bm25_spiking_rerank",
    "hybrid_semantic_spiking_rerank",
}


def _normalize_neural_retrieval_noise(
    config: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    raw = dict(config or {})
    normalized = {
        "input_spike_dropout": float(raw.get("input_spike_dropout", 0.0)),
        "input_spike_jitter_ms": float(raw.get("input_spike_jitter_ms", 0.0)),
        "input_value_noise_std": float(raw.get("input_value_noise_std", 0.0)),
        "noise_seed": int(raw.get("noise_seed", 0)),
    }
    if (not np.isfinite(normalized["input_spike_dropout"])
            or not 0.0 <= normalized["input_spike_dropout"] <= 1.0):
        raise ValueError("input_spike_dropout must be in [0, 1]")
    if (not np.isfinite(normalized["input_spike_jitter_ms"])
            or not np.isfinite(normalized["input_value_noise_std"])
            or normalized["input_spike_jitter_ms"] < 0.0
            or normalized["input_value_noise_std"] < 0.0):
        raise ValueError("input timing jitter and value noise must be nonnegative")
    return normalized


def _adapter_kwargs(
    method: str,
    neural_noise: Mapping[str, Any],
    ca3_neuron_backend: str,
) -> Dict[str, Any]:
    if method not in NEURAL_RETRIEVAL_METHODS:
        return {}
    return {**dict(neural_noise), "ca3_neuron_backend": ca3_neuron_backend}


def _include_neural_method_for_corruption(
    methods: Sequence[str],
    neural_noise: Mapping[str, Any],
    ca3_neuron_backend: str = "python",
) -> Sequence[str]:
    active = any(float(neural_noise.get(key, 0.0)) > 0.0 for key in (
        "input_spike_dropout", "input_spike_jitter_ms", "input_value_noise_std"
    ))
    selected = tuple(methods)
    if (active or ca3_neuron_backend != "python") and not (set(selected) & NEURAL_RETRIEVAL_METHODS):
        return (*selected, "spiking_multimodal_memory")
    return selected


class FB15K237Dataset:
    """Download and iterate over the FB15k-237 knowledge graph benchmark."""

    def __init__(self, root: Path = DATA_ROOT / "FB15k-237", url: str = FB15K237_URL):
        self.root = Path(root)
        self.url = url

    def download(self) -> Path:
        self.root.parent.mkdir(parents=True, exist_ok=True)
        required = [self.root / "train.txt", self.root / "valid.txt", self.root / "test.txt"]
        if all(path.exists() for path in required):
            return self.root

        with tempfile.TemporaryDirectory(prefix="fb15k237_") as tmp_dir:
            temp_dir = Path(tmp_dir)
            archive_path = temp_dir / "FB15k-237.tar.gz"
            urllib.request.urlretrieve(self.url, archive_path)
            with tarfile.open(archive_path, "r:gz") as archive:
                try:
                    archive.extractall(temp_dir, filter="data")
                except TypeError:
                    archive.extractall(temp_dir)

            extracted_root = None
            for candidate in temp_dir.iterdir():
                if (candidate / "train.txt").exists() and (candidate / "valid.txt").exists() and (candidate / "test.txt").exists():
                    extracted_root = candidate
                    break

            if extracted_root is None:
                required = {"train.txt", "valid.txt", "test.txt"}
                extracted_files = {p.name for p in temp_dir.iterdir() if p.is_file()}
                if required.issubset(extracted_files):
                    extracted_root = temp_dir
                else:
                    nested_files = list(temp_dir.rglob("train.txt"))
                    if nested_files:
                        extracted_root = nested_files[0].parent

            if extracted_root is None:
                raise RuntimeError(f"Could not find FB15k-237 files inside archive from {self.url}")

            if self.root.exists():
                shutil.rmtree(self.root)
            self.root.mkdir(parents=True, exist_ok=True)
            for split_name in ("train.txt", "valid.txt", "test.txt"):
                source_path = extracted_root / split_name
                if not source_path.exists():
                    source_path = temp_dir / split_name
                if not source_path.exists():
                    raise RuntimeError(f"Missing split {split_name} in extracted dataset from {self.url}")
                shutil.copy2(str(source_path), str(self.root / split_name))
        return self.root

    def split_path(self, split: str) -> Path:
        return self.root / f"{split}.txt"

    def iter_episodes(self, split: str = "train", limit: int | None = None, use_text: bool = True) -> Iterator[Dict[str, Any]]:
        self.download()
        path = self.split_path(split)
        if not path.exists():
            raise FileNotFoundError(f"Missing {split} split at {path}")

        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                head, relation, tail = [item.strip() for item in line.split()[:3]]
                episode = {
                    "head": head,
                    "relation": relation,
                    "tail": tail,
                    "sql_row": {"head": head, "relation": relation, "tail": tail},
                    "graph_edge": (head, relation, tail),
                    "text": f"{head} {relation} {tail}" if use_text else None,
                    "split": split,
                }
                yield episode
                count += 1
                if limit is not None and count >= limit:
                    break

    def download_and_prepare(self) -> Dict[str, Any]:
        path = self.download()
        return {
            "status": "ok",
            "path": str(path.resolve()),
            "files": [str(p.name) for p in sorted(path.iterdir()) if p.is_file()],
            "triples": {
                split: sum(1 for _ in self.iter_episodes(split=split, limit=None))
                for split in ("train", "valid", "test")
            },
        }


def ensure_dataset(dataset: str = "fb15k237", root: Path | str = DATA_ROOT) -> Path:
    dataset_name = dataset.lower()
    if dataset_name not in {"fb15k237", "fb15k-237"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    dataset_root = Path(root) / "FB15k-237"
    FB15K237Dataset(root=dataset_root).download()
    return dataset_root


class LoCoMoDataset:
    """Load the released LoCoMo conversations and evidence annotations."""

    def __init__(self, root: Path = DATA_ROOT / "locomo", url: str = LOCOMO_DATA_URL):
        self.root = Path(root)
        self.url = url
        self.path = self.root / "locomo10.json"

    def download(self) -> Path:
        if self.path.exists():
            return self.path
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="locomo_") as temp_dir:
            downloaded = Path(temp_dir) / "locomo10.json"
            urllib.request.urlretrieve(self.url, downloaded)
            # Validate the public artifact before placing it in the data cache.
            payload = json.loads(downloaded.read_text(encoding="utf-8"))
            if not isinstance(payload, list) or not payload or "conversation" not in payload[0]:
                raise RuntimeError(f"Unexpected LoCoMo dataset format downloaded from {self.url}")
            shutil.copy2(downloaded, self.path)
        return self.path

    def load(self) -> tuple[List[Dict[str, Any]], str]:
        path = self.download()
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        samples = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(samples, list):
            raise RuntimeError(f"Expected a list of LoCoMo samples in {path}")
        return samples, checksum

    @staticmethod
    def retrieval_groups(
        samples: Sequence[Dict[str, Any]],
        *,
        granularity: str = "session",
        include_image_captions: bool = True,
    ) -> List[Dict[str, Any]]:
        """Turn each conversation into candidate memories and evidence-labeled questions."""
        if granularity not in {"session", "turn"}:
            raise ValueError("granularity must be 'session' or 'turn'")
        groups: List[Dict[str, Any]] = []
        for sample in samples:
            conversation = sample.get("conversation", {})
            sample_id = str(sample.get("sample_id", f"sample_{len(groups)}"))
            sessions = sorted(
                (key for key in conversation if key.startswith("session_") and key.removeprefix("session_").isdigit()),
                key=lambda key: int(key.removeprefix("session_")),
            )
            episodes: List[Dict[str, Any]] = []
            dia_to_index: Dict[str, int] = {}
            for session_key in sessions:
                session_number = int(session_key.removeprefix("session_"))
                session_date = str(conversation.get(f"{session_key}_date_time", ""))
                session_turns: List[tuple[str, str]] = []
                for turn_number, turn in enumerate(conversation.get(session_key, [])):
                    dia_id = str(turn.get("dia_id", f"{session_number}:{turn_number}"))
                    speaker = str(turn.get("speaker", "unknown"))
                    turn_text = str(turn.get("text", ""))
                    pieces = [f"speaker {speaker}", f"session date {session_date}", turn_text]
                    caption = turn.get("blip_caption")
                    if include_image_captions and caption:
                        if isinstance(caption, (list, tuple)):
                            caption = ". ".join(str(item) for item in caption)
                        pieces.append(f"image caption {caption}")
                    episode_id = f"{sample_id}:{dia_id}"
                    turn_text = ". ".join(piece for piece in pieces if piece)
                    session_turns.append((dia_id, turn_text))
                    if granularity == "turn":
                        dia_to_index[dia_id] = len(episodes)
                        episodes.append(episode_record(
                            episode_id=episode_id,
                            dataset="LoCoMo-10",
                            split="test",
                            source_id=sample_id,
                            text=turn_text,
                            modalities=("text", "image_caption") if include_image_captions and caption else ("text",),
                            metadata={
                                "session_id": session_key,
                                "session_date": session_date,
                                "dia_id": dia_id,
                            },
                        ))
                if granularity == "session" and session_turns:
                    session_index = len(episodes)
                    episodes.append(episode_record(
                        episode_id=f"{sample_id}:{session_key}",
                        dataset="LoCoMo-10",
                        split="test",
                        source_id=sample_id,
                        text="\n".join(turn_text for _, turn_text in session_turns),
                        modalities=("text", "image_caption") if include_image_captions and any(
                            turn.get("blip_caption") for turn in conversation.get(session_key, [])
                        ) else ("text",),
                        metadata={
                            "session_id": session_key,
                            "session_date": session_date,
                            "dia_ids": [dia_id for dia_id, _ in session_turns],
                        },
                    ))
                    for dia_id, _ in session_turns:
                        dia_to_index[dia_id] = session_index

            queries: List[Dict[str, Any]] = []
            for qa_index, qa in enumerate(sample.get("qa", [])):
                evidence_ids = [str(item) for item in (qa.get("evidence") or [])]
                positive_indices = sorted({dia_to_index[item] for item in evidence_ids if item in dia_to_index})
                query_text = str(qa.get("question", ""))
                category = str(qa.get("category", "unknown"))
                queries.append(query_record(
                    query_id=f"{sample_id}:qa_{qa_index}",
                    dataset="LoCoMo-10",
                    split="test",
                    source_id=sample_id,
                    query_type=category,
                    text=query_text,
                    relevant_episode_ids=[episodes[index]["episode_id"] for index in positive_indices],
                    answerable=bool(positive_indices),
                    metadata={"category": category},
                ))
                queries[-1]["query_text"] = query_text
            groups.append({"sample_id": sample_id, "episodes": episodes, "queries": queries})
        return groups


class LongMemEvalDataset:
    """Download and adapt the official cleaned LongMemEval-S artifact."""

    def __init__(self, root: Path = DATA_ROOT / "longmemeval", url: str = LONGMEMEVAL_DATA_URL):
        self.root = Path(root)
        self.url = url
        self.path = self.root / "longmemeval_s_cleaned.json"

    def download(self) -> Path:
        if self.path.exists():
            return self.path
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="longmemeval_") as temp_dir:
            downloaded = Path(temp_dir) / self.path.name
            urllib.request.urlretrieve(self.url, downloaded)
            payload = json.loads(downloaded.read_text(encoding="utf-8"))
            required = {"question_id", "question", "haystack_session_ids", "haystack_sessions", "answer_session_ids"}
            if not isinstance(payload, list) or not payload or not required.issubset(payload[0]):
                raise RuntimeError(f"Unexpected LongMemEval-S format downloaded from {self.url}")
            shutil.copy2(downloaded, self.path)
        return self.path

    def load(self) -> tuple[List[Dict[str, Any]], str]:
        path = self.download()
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        samples = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(samples, list):
            raise RuntimeError(f"Expected a list of LongMemEval questions in {path}")
        return samples, checksum

    @staticmethod
    def retrieval_groups(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create one isolated session candidate corpus per benchmark question."""
        groups: List[Dict[str, Any]] = []
        for sample in samples:
            question_id = str(sample["question_id"])
            session_ids = [str(value) for value in sample.get("haystack_session_ids", [])]
            sessions = sample.get("haystack_sessions", [])
            dates = sample.get("haystack_dates", [])
            if len(session_ids) != len(sessions):
                raise ValueError(f"LongMemEval {question_id} has mismatched session IDs and content")
            episodes: List[Dict[str, Any]] = []
            seen_session_ids: set[str] = set()
            repeated_session_id_count = 0
            for index, (session_id, turns) in enumerate(zip(session_ids, sessions)):
                date = str(dates[index]) if index < len(dates) else ""
                text_turns = []
                for turn in turns:
                    role = str(turn.get("role", "unknown"))
                    content = str(turn.get("content", ""))
                    if content:
                        text_turns.append(f"{role}: {content}")
                text = "\n".join([f"session date: {date}", *text_turns]).strip()
                if session_id in seen_session_ids:
                    repeated_session_id_count += 1
                seen_session_ids.add(session_id)
                episodes.append(episode_record(
                    episode_id=f"{question_id}:session_{index}:{session_id}",
                    dataset="LongMemEval-S-cleaned",
                    split="test",
                    source_id=question_id,
                    text=text,
                    modalities=("text",),
                    metadata={"session_id": session_id, "session_date": date},
                ))
            is_abstention = question_id.endswith("_abs")
            gold_session_ids = {str(value) for value in (sample.get("answer_session_ids") or [])}
            missing_evidence = gold_session_ids - set(session_ids)
            if missing_evidence and not is_abstention:
                raise ValueError(
                    f"LongMemEval {question_id} references evidence sessions absent from its haystack: "
                    f"{sorted(missing_evidence)[:5]}"
                )
            relevant_episode_ids = [
                episode["episode_id"]
                for episode in episodes
                if not is_abstention and str(episode["metadata"]["session_id"]) in gold_session_ids
            ]
            if not is_abstention and not relevant_episode_ids:
                raise ValueError(f"LongMemEval {question_id} has no mapped evidence session but is not an _abs question")
            question_type = str(sample.get("question_type", "unknown"))
            query_text = str(sample.get("question", ""))
            question_date = str(sample.get("question_date", ""))
            query_cue_text = f"question date: {question_date}\n{query_text}" if question_date else query_text
            query = query_record(
                query_id=question_id,
                dataset="LongMemEval-S-cleaned",
                split="test",
                source_id=question_id,
                query_type=question_type,
                text=query_cue_text,
                relevant_episode_ids=relevant_episode_ids,
                answerable=bool(relevant_episode_ids),
                metadata={
                    "category": question_type,
                    "abstention": is_abstention,
                    "question_date": question_date,
                },
            )
            query["query_text"] = query_text
            groups.append({
                "sample_id": question_id,
                "episodes": episodes,
                "queries": [query],
                "duplicate_session_count": repeated_session_id_count,
            })
        return groups


def _aggregate_query_rows(
    query_rows: Sequence[Dict[str, Any]],
    fit_seconds: float,
    query_preparation_seconds: float = 0.0,
) -> Dict[str, Any]:
    keys = (
        "recall_at_1", "recall_at_5", "recall_at_10",
        "precision_at_1", "precision_at_5", "precision_at_10",
        "mrr", "retrieval_accuracy", "top1_accuracy", "false_retrieval_rate", "latency_ms",
        "candidate_readout_count", "candidate_readout_fraction",
    )
    aggregate: Dict[str, Any] = {}
    for key in keys:
        values = [float(row[key]) for row in query_rows if row.get(key) is not None]
        aggregate[key] = float(sum(values) / len(values)) if values else None
    aggregate["query_count"] = len(query_rows)
    aggregate["answerable_query_count"] = sum(bool(row.get("answerable")) for row in query_rows)
    aggregate["unanswerable_query_count"] = len(query_rows) - aggregate["answerable_query_count"]
    aggregate["fit_seconds"] = float(fit_seconds)
    aggregate["query_preparation_seconds"] = float(query_preparation_seconds)
    return aggregate


def _format_seed_variability(seed_summary: Dict[str, Dict[str, Dict[str, Any]]]) -> List[str]:
    """Render run-to-run variability separately from query-cluster intervals."""
    lines = [
        "## Between-seed variation",
        "",
        "Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.",
        "",
        "| Method | Metric | Per-seed values | Mean ± SD |",
        "| --- | --- | --- | ---: |",
    ]
    for method, method_metrics in seed_summary.items():
        for metric in ("mrr", "recall_at_1", "precision_at_5"):
            item = method_metrics.get(metric, {})
            if not item.get("per_seed"):
                continue
            values = ", ".join(f"{value:.4f}" for value in item["per_seed"])
            spread = f"{item['mean']:.4f} ± {item['std']:.4f}"
            lines.append(f"| `{method}` | `{metric}` | `{values}` | {spread} |")
    lines.append("")
    return lines


def _cluster_bootstrap_ci(
    runs: Sequence[Dict[str, Any]],
    metric: str,
    *,
    seed: int = 0,
    samples: int = 5000,
) -> List[float] | None:
    by_cluster: Dict[str, List[float]] = {}
    for run in runs:
        for row in run.get("query_results", []):
            value = row.get(metric)
            if value is None:
                continue
            cluster = str(row.get("cluster_id", row.get("source_id", row.get("query_id", ""))))
            by_cluster.setdefault(cluster, []).append(float(value))
    if not by_cluster:
        return None
    cluster_values = [np.asarray(values, dtype=float) for values in by_cluster.values()]
    cluster_sums = np.asarray([values.sum() for values in cluster_values], dtype=float)
    cluster_counts = np.asarray([values.size for values in cluster_values], dtype=float)
    rng = np.random.RandomState(seed)
    bootstrap = np.empty(samples, dtype=float)
    # Batch the cluster draws so large public benchmarks avoid rebuilding tens
    # of thousands of tiny arrays for every replicate. The ratio preserves the
    # original observation-weighted mean when clusters have different sizes.
    cluster_count = len(cluster_values)
    batch_size = max(1, min(128, 2_000_000 // max(1, cluster_count)))
    for start in range(0, samples, batch_size):
        stop = min(samples, start + batch_size)
        chosen = rng.randint(0, cluster_count, size=(stop - start, cluster_count))
        numerators = cluster_sums[chosen].sum(axis=1)
        denominators = cluster_counts[chosen].sum(axis=1)
        bootstrap[start:stop] = numerators / denominators
    return [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))]


def _format_locomo_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# LoCoMo Evidence Retrieval Benchmark",
        "",
        f"- Dataset: `{summary['metadata']['dataset']}` ({summary['metadata']['conversation_count']} conversations)",
        f"- QA queries: `{summary['metadata']['query_count']}`; evidence-bearing queries: `{summary['metadata']['answerable_query_count']}`; no-evidence queries: `{summary['metadata']['unanswerable_query_count']}`",
        f"- Candidate unit: `{summary['metadata']['candidate_unit']}`; modality track: `{summary['metadata']['modality_track']}`",
        f"- Source: [official LoCoMo repository]({summary['metadata']['dataset_repository']}); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.747/)",
        f"- License: {summary['metadata'].get('dataset_license_status', 'not recorded')}",
        f"- Data provenance: {summary['metadata'].get('data_content_provenance', 'not recorded')}",
        f"- Evidence links: {summary['metadata'].get('evidence_link_semantics', 'not recorded')}",
        f"- Split protocol: {summary['metadata'].get('split_protocol', 'not recorded')}",
        f"- Seeds: `{summary['metadata']['seeds']}`; methods: `{summary['metadata']['methods']}`",
        f"- Data SHA-256: `{summary['metadata']['dataset_sha256']}`",
        f"- Evaluation source SHA-256: `{summary['metadata'].get('evaluation_source_sha256', 'n/a')}`",
        "",
        "Recall@K, Precision@K, and MRR average answerable questions. Precision@K uses K as its denominator. Retrieval accuracy is top-1 evidence accuracy across all queries, counting no-evidence questions as incorrect because this retrieval-only runner has no abstention decision. Raw QA answers are never passed to a method.",
        "",
    ]
    method_reproductions = summary["metadata"].get("method_reproductions", {})
    if method_reproductions:
        lines.extend([
            "## Method implementation notes",
            "",
            "| Method | Status | Protocol | Reference |",
            "| --- | --- | --- | --- |",
        ])
        for method, details in sorted(method_reproductions.items()):
            reference = details.get("reference")
            reference_cell = f"[paper]({reference})" if reference else "n/a"
            lines.append(
                f"| `{method}` | `{details.get('reproduction_status', 'unspecified')}` | "
                f"{details.get('protocol', '')} | {reference_cell} |"
            )
        lines.append("")
    lines.extend([
        "## Retrieval quality",
        "",
        "Values are means with 95% conversation-cluster bootstrap intervals; query latency excludes batch query preparation, which is reported separately.",
        "",
        "| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for method, runs in summary["results"].items():
        values: List[str] = []
        for metric in RETRIEVAL_COMPARISON_METRICS:
            per_seed = [run["aggregate"].get(metric) for run in runs]
            per_seed = [float(value) for value in per_seed if value is not None]
            mean = float(np.mean(per_seed)) if per_seed else float("nan")
            ci = summary.get("absolute_confidence_intervals", {}).get(method, {}).get(metric)
            values.append(f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{mean:.3f}")
        query_ms = float(np.mean([run["aggregate"]["latency_ms"] for run in runs]))
        fit_sec = float(np.mean([run["aggregate"]["fit_seconds"] for run in runs]))
        query_prep_sec = float(np.mean([run["aggregate"].get("query_preparation_seconds", 0.0) for run in runs]))
        lines.append(f"| `{method}` | " + " | ".join(values) + f" | {query_ms:.2f} | {fit_sec:.2f} | {query_prep_sec:.2f} |")

    lines.extend([""])
    lines.extend(_format_seed_variability(summary.get("seed_level_summary", {})))
    lines.extend(["## Retrieval by QA category", "", "| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for method, runs in summary["results"].items():
        category_rows: Dict[str, List[Dict[str, Any]]] = {}
        for run in runs:
            for row in run["query_results"]:
                category_rows.setdefault(str(row.get("category", "unknown")), []).append(row)
        for category, rows in sorted(category_rows.items()):
            def average(metric: str) -> str:
                values = [float(row[metric]) for row in rows if row.get(metric) is not None]
                return f"{float(np.mean(values)):.3f}" if values else "n/a"
            lines.append(
                f"| `{method}` | `{category}` | {len({str(row['query_id']) for row in rows})} | {average('recall_at_5')} | "
                f"{average('precision_at_5')} | {average('mrr')} | {average('retrieval_accuracy')} |"
            )

    stats = summary["statistical_comparisons"]
    lines.extend([
        "",
        "## Paired statistical comparisons",
        "",
        f"Reference: `{stats.get('reference_method')}`. {stats.get('test')}. {stats.get('confidence_interval')}. P-values use {stats.get('multiple_testing_correction')}.",
        "Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.",
        "",
        "| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for method, metric_results in stats.get("comparisons", {}).items():
        for metric, result in metric_results.items():
            ci = result.get("ci95")
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
            p_value = result.get("p_value")
            p_bh = result.get("p_value_bh")
            lines.append(
                f"| `{method}` | `{metric}` | {result['mean_delta']:.3f} | {ci_text} | "
                f"{f'{p_value:.4g}' if p_value is not None else 'n/a'} | "
                f"{f'{p_bh:.4g}' if p_bh is not None else 'n/a'} | "
                f"{result.get('n_paired_clusters', 0)} | {result.get('n_paired_queries', 0)} |"
            )
    lines.append("")
    return "\n".join(lines)


def _export_fixed_reader_input(
    output_dir: Path,
    all_results: Mapping[str, Sequence[Mapping[str, Any]]],
    labels: Mapping[str, Mapping[str, Any]],
    *,
    seed: int | None,
    dataset_name: str,
) -> Path:
    """Join gold QA labels to ranked text only after retrieval has completed."""
    context_by_method: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for method, runs in all_results.items():
        selected_runs = (
            [run for run in runs if int(run.get("seed", -1)) == int(seed)]
            if seed is not None else list(runs)
        )
        for selected_run in selected_runs:
            run_seed = int(selected_run.get("seed", -1))
            method_key = method if seed is not None else f"{method}|seed={run_seed}"
            rows_for_context = list(selected_run.get("query_results", []))
            rows_for_context.extend(selected_run.get("reader_context_query_results", []))
            context_by_method[method_key] = {
                str(row["query_id"]): list(row.get("ranked_contexts") or [])
                for row in rows_for_context
            }

    method_query_sets = [set(method_rows) for method_rows in context_by_method.values()]
    evaluated_query_ids = (
        set.intersection(*method_query_sets) if method_query_sets else set()
    )
    longmemeval_abstentions = {
        str(query_id) for query_id, value in labels.items()
        if dataset_name == "LongMemEval-S-cleaned" and not bool(value.get("answerable", False))
    }
    eligible_labels = {
        str(query_id): value for query_id, value in labels.items()
        if str(query_id) in evaluated_query_ids or str(query_id) in longmemeval_abstentions
    }
    clusters = sorted({str(value.get("cluster_id") or query_id) for query_id, value in eligible_labels.items()},
                      key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    validation_count = max(1, int(round(0.2 * len(clusters)))) if len(clusters) > 1 else 0
    validation_clusters = set(clusters[:validation_count])
    cluster_answerability: Dict[str, set[bool]] = {}
    for query_id, label in eligible_labels.items():
        cluster_id = str(label.get("cluster_id") or query_id)
        cluster_answerability.setdefault(cluster_id, set()).add(bool(label.get("answerable", False)))

    def ensure_validation_class(answerable_class: bool) -> None:
        if not validation_clusters or any(
            answerable_class in cluster_answerability.get(cluster_id, set())
            for cluster_id in validation_clusters
        ):
            return
        available = [
            cluster_id for cluster_id in clusters
            if cluster_id not in validation_clusters
            and answerable_class in cluster_answerability.get(cluster_id, set())
        ]
        validation_classes = set().union(*(
            cluster_answerability.get(cluster_id, set()) for cluster_id in validation_clusters
        ))
        replaceable = []
        for cluster_id in reversed(clusters):
            if cluster_id not in validation_clusters:
                continue
            if answerable_class in cluster_answerability.get(cluster_id, set()):
                continue
            remaining = validation_clusters - {cluster_id}
            preserves_classes = all(
                any(value in cluster_answerability.get(other, set()) for other in remaining)
                for value in validation_classes
            )
            if preserves_classes:
                replaceable.append(cluster_id)
        if available and replaceable:
            validation_clusters.remove(replaceable[0])
            validation_clusters.add(available[0])

    ensure_validation_class(True)
    ensure_validation_class(False)
    rows = []
    for query_id, label in eligible_labels.items():
        cluster_id = str(label.get("cluster_id") or query_id)
        contexts = {
            method: method_rows.get(query_id, [])
            for method, method_rows in context_by_method.items()
        }
        if label.get("answerable") and any(not candidates for candidates in contexts.values()):
            continue
        rows.append({
            "query_id": str(query_id),
            "cluster_id": cluster_id,
            "dataset": dataset_name,
            "split": "validation" if cluster_id in validation_clusters else "test",
            "question": str(label.get("question", "")),
            "answerable": bool(label.get("answerable", False)),
            "gold_answers": list(label.get("gold_answers") or []),
            "retrievals": contexts,
        })
    path = output_dir / "fixed_reader_qa.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def run_locomo_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2),
    methods: Sequence[str] = LOCOMO_DEFAULT_METHODS,
    eval_limit: int = 0,
    granularity: str = "session",
    include_image_captions: bool = True,
    include_reader_contexts: bool = False,
    neural_retrieval_noise: Mapping[str, Any] | None = None,
    ca3_neuron_backend: str = "python",
    output_root: Path | str = ROOT / "outputs" / "public_benchmarks",
) -> Dict[str, Any]:
    if not seeds:
        raise ValueError("At least one seed is required.")
    if eval_limit < 0:
        raise ValueError("eval_limit must be non-negative (0 means the full benchmark).")
    if ca3_neuron_backend not in {"python", "numpy"}:
        raise ValueError("ca3_neuron_backend must be 'python' or 'numpy'")
    neural_noise = _normalize_neural_retrieval_noise(neural_retrieval_noise)
    methods = _include_neural_method_for_corruption(methods, neural_noise, ca3_neuron_backend)
    dataset = LoCoMoDataset()
    samples, dataset_sha256 = dataset.load()
    groups = dataset.retrieval_groups(
        samples,
        granularity=granularity,
        include_image_captions=include_image_captions,
    )
    all_query_count = sum(len(group["queries"]) for group in groups)
    if eval_limit > 0 and eval_limit < all_query_count:
        indexed = [(group_index, query_index) for group_index, group in enumerate(groups) for query_index in range(len(group["queries"]))]
        selected = set(np.linspace(0, len(indexed) - 1, num=eval_limit, dtype=int).tolist())
        query_selection = {group_index: set() for group_index in range(len(groups))}
        for flat_index in selected:
            group_index, query_index = indexed[flat_index]
            query_selection[group_index].add(query_index)
        for group_index, group in enumerate(groups):
            group["queries"] = [query for index, query in enumerate(group["queries"]) if index in query_selection[group_index]]
        groups = [group for group in groups if group["queries"]]

    baseline_by_name = {baseline.name: baseline for baseline in BASELINES}
    unknown_methods = sorted(set(methods) - set(baseline_by_name))
    if unknown_methods:
        raise ValueError(f"Unknown retrieval methods: {unknown_methods}; available: {sorted(baseline_by_name)}")
    if not groups or not methods:
        raise ValueError("LoCoMo needs at least one conversation with queries and one retrieval method.")

    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for method in methods:
        adapter_class = baseline_by_name[method]
        method_runs: List[Dict[str, Any]] = []
        for seed in seeds:
            query_rows: List[Dict[str, Any]] = []
            total_fit_seconds = 0.0
            total_query_preparation_seconds = 0.0
            adapter_kwargs = _adapter_kwargs(method, neural_noise, ca3_neuron_backend)
            query_adapter = adapter_class(seed=int(seed), **adapter_kwargs)
            for group_index, group in enumerate(groups, start=1):
                print(
                    f"[LoCoMo] method={method} seed={int(seed)} conversation="
                    f"{group_index}/{len(groups)} id={group['sample_id']} "
                    f"candidates={len(group['episodes'])} queries={len(group['queries'])}",
                    flush=True,
                )
                result = evaluate_baseline(
                    adapter_class,
                    group["episodes"],
                    group["queries"],
                    seed=int(seed),
                    adapter_instance=query_adapter,
                    include_ranked_contexts=include_reader_contexts,
                    context_top_k=5,
                )
                total_fit_seconds += float(result["aggregate"]["fit_seconds"])
                total_query_preparation_seconds += float(result["aggregate"].get("query_preparation_seconds", 0.0))
                query_rows.extend(result["query_results"])
            method_runs.append({
                "method": method,
                "seed": int(seed),
                "query_results": query_rows,
                "aggregate": _aggregate_query_rows(
                    query_rows, total_fit_seconds, total_query_preparation_seconds
                ),
            })
        all_results[method] = method_runs

    reference_method = "spiking_multimodal_memory" if "spiking_multimodal_memory" in methods else str(methods[0])
    stats = _paired_query_comparisons(
        all_results,
        reference_method=reference_method,
        seed=13,
        bootstrap_samples=5000,
        permutation_samples=20000,
    )
    metadata = {
        "dataset": "LoCoMo-10",
        "dataset_source": LOCOMO_DATA_URL,
        "dataset_repository": "https://github.com/snap-research/locomo",
        "dataset_sha256": dataset_sha256,
        "dataset_version": "official locomo10.json artifact; checksum recorded per run",
        "dataset_license_status": (
            "No LICENSE file was found at the upstream repository root when checked on 2026-12-21; "
            "reuse and redistribution terms remain unverified."
        ),
        "data_content_provenance": (
            "The released dialogue corpus was generated by LLM-based agents and verified/edited by "
            "human annotators; optional image captions are dataset-provided BLIP outputs."
        ),
        "evidence_link_semantics": (
            "Annotated QA evidence dialogue IDs identify relevant stored turns or containing sessions; "
            "these are text evidence links, not native SQL rows or graph relation triples."
        ),
        "text_dependency": (
            "Retrieval uses released conversation text and, when enabled, released image captions; "
            "the benchmark runner does not generate query text or source dialogue."
        ),
        "split_protocol": (
            "All ten conversations are evaluated as separate candidate/query groups; the dataset does "
            "not define train/development/test conversation partitions for this retrieval task."
        ),
        "paper": "Maharana et al., ACL 2024, Evaluating Very Long-Term Conversational Memory of LLM Agents",
        "query_count": sum(len(group["queries"]) for group in groups),
        "available_query_count": int(all_query_count),
        "evaluated_fraction": float(sum(len(group["queries"]) for group in groups) / max(1, all_query_count)),
        "full_split_evaluated": sum(len(group["queries"]) for group in groups) == all_query_count,
        "independent_cluster_count": len({str(group["sample_id"]) for group in groups}),
        "answerable_query_count": sum(query["answerable"] for group in groups for query in group["queries"]),
        "unanswerable_query_count": sum(not query["answerable"] for group in groups for query in group["queries"]),
        "conversation_count": len(groups),
        "candidate_count_per_conversation": {group["sample_id"]: len(group["episodes"]) for group in groups},
        "candidate_unit": (
            "conversation session, relevant when it contains an annotated evidence dia_id"
            if granularity == "session"
            else "dialogue turn identified by its annotated evidence dia_id"
        ),
        "granularity": granularity,
        "modality_track": "dialogue text plus released BLIP image captions" if include_image_captions else "dialogue text only",
        "raw_images_used": False,
        "reader_contexts_exported": bool(include_reader_contexts),
        "reader_context_top_k": (5 if include_reader_contexts else 0),
        "reader_context_seed_policy": "one method|seed=... context list per requested seed" if include_reader_contexts else None,
        "neural_retrieval_corruption": neural_noise,
        "ca3_neuron_backend": ca3_neuron_backend,
        "corruption_scope": "spiking and spiking-hybrid adapters only; lexical controls receive unchanged cues",
        "seeds": [int(seed) for seed in seeds],
        "methods": list(methods),
        "method_representations": {
            "spiking_multimodal_memory": "full CA3 retrieval; text encoder uses deterministic character n-gram fallback",
            "bm25": "BM25 over the same candidate text at the selected granularity",
            "dense_vector_rag": "exact cosine ranking over the same unigram-count candidate vectors",
            "semantic_vector_rag": "exact cosine ranking over frozen sentence-transformers/all-MiniLM-L6-v2 embeddings at revision c21050a7ef692090620a6d037dd736908f9c7cf6",
        },
        "method_reproductions": {
            method: dict(baseline_by_name[method].baseline_metadata)
            for method in methods
        },
        "query_limit": int(eval_limit),
        "relevance_protocol": f"LoCoMo QA evidence dialog IDs map to relevant stored {granularity} candidates; no answer text is given to retrievers",
        "code_revision": _git_sha(),
        "evaluation_source_sha256": _evaluation_source_sha256(),
    }
    summary: Dict[str, Any] = {
        "metadata": metadata,
        "results": all_results,
        "statistical_comparisons": stats,
        "evidence_status": assess_evidence_status(
            {"metadata": metadata, "results": all_results},
            minimum_seed_count=3,
            minimum_candidate_count=0,
            require_public_dataset=True,
            minimum_query_count=100,
            minimum_independent_cluster_count=10,
            require_full_split=True,
        ),
        "seed_level_summary": _seed_level_summary(all_results, RETRIEVAL_COMPARISON_METRICS),
    }
    summary["metadata"]["evidence_status"] = summary["evidence_status"]
    summary["absolute_confidence_intervals"] = {
        method: {
            metric: _cluster_bootstrap_ci(runs, metric, seed=23 + metric_index)
            for metric_index, metric in enumerate(RETRIEVAL_COMPARISON_METRICS)
        }
        for method, runs in all_results.items()
    }

    output_dir = Path(output_root) / "locomo" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir.mkdir(parents=True, exist_ok=False)
    episode_records = [episode for group in groups for episode in group["episodes"]]
    query_records = [query for group in groups for query in group["queries"]]
    episode_jsonl, query_jsonl = write_dataset_jsonl(output_dir, episode_records, query_records)
    reader_input_path = None
    if include_reader_contexts:
        reader_labels: Dict[str, Dict[str, Any]] = {}
        for sample in samples:
            sample_id = str(sample.get("sample_id", ""))
            for index, qa in enumerate(sample.get("qa", [])):
                answer = qa.get("answer", "")
                gold_answers = answer if isinstance(answer, list) else [answer]
                query_id = f"{sample_id}:qa_{index}"
                evidence = qa.get("evidence") or []
                reader_labels[query_id] = {
                    "cluster_id": sample_id,
                    "question": str(qa.get("question", "")),
                    "gold_answers": [str(value) for value in gold_answers if str(value).strip()],
                    "answerable": bool(evidence),
                }
        reader_input_path = _export_fixed_reader_input(
            output_dir, all_results, reader_labels, seed=None, dataset_name="LoCoMo-10"
        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "summary.md").write_text(_format_locomo_report(summary), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps({
        "run_dir": str(output_dir.resolve()),
        "metadata": metadata,
        "files": ["summary.json", "summary.md", episode_jsonl.name, query_jsonl.name]
                  + ([reader_input_path.name] if reader_input_path else []),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (Path(output_root) / "LOCOMO_LATEST.txt").write_text(str(output_dir.resolve()) + "\n", encoding="utf-8")
    summary["run_dir"] = str(output_dir.resolve())
    return summary


def _format_longmemeval_report(summary: Dict[str, Any]) -> str:
    metadata = summary["metadata"]
    lines = [
        "# LongMemEval-S Evidence Retrieval Benchmark",
        "",
        f"- Dataset: `{metadata['dataset']}`; official questions: `{metadata['source_question_count']}`",
        f"- Evaluated answerable questions: `{metadata['query_count']}`; abstention questions skipped per official retrieval protocol: `{metadata['abstention_question_count']}`",
        f"- Answerable split coverage: `{metadata.get('evaluated_fraction', 1.0):.1%}`; full split: `{metadata.get('full_split_evaluated', 'unknown')}`",
        f"- Candidate unit: `{metadata['candidate_unit']}`; seed values: `{metadata['seeds']}`",
        f"- Repeated session-ID entries preserved as separate timestamped candidates: `{metadata['repeated_session_id_entries']}`",
        f"- Source: [official LongMemEval repository]({metadata['dataset_repository']}); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)",
        f"- Data SHA-256: `{metadata['dataset_sha256']}`",
        f"- Evaluation source SHA-256: `{metadata['evaluation_source_sha256']}`",
        "",
        "This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.",
        "",
    ]
    if metadata.get("reader_contexts_exported"):
        lines.extend([
            "A separate fixed-reader input also contains ranked contexts for abstention questions; those questions remain excluded from the retrieval metrics above. Gold labels are joined only after context retrieval.",
            "",
        ])
    method_reproductions = metadata.get("method_reproductions", {})
    if method_reproductions:
        lines.extend([
            "## Method implementation notes",
            "",
            "| Method | Status | Protocol | Reference |",
            "| --- | --- | --- | --- |",
        ])
        for method, details in sorted(method_reproductions.items()):
            reference = details.get("reference")
            reference_cell = f"[paper]({reference})" if reference else "n/a"
            lines.append(
                f"| `{method}` | `{details.get('reproduction_status', 'unspecified')}` | "
                f"{details.get('protocol', '')} | {reference_cell} |"
            )
        lines.append("")
    lines.extend([
        "## Retrieval quality",
        "",
        "Values are means with 95% question-level bootstrap intervals; query latency excludes batch query preparation, which is reported separately.",
        "",
        "| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for method, runs in summary["results"].items():
        values = []
        for metric in RETRIEVAL_COMPARISON_METRICS:
            per_seed = [run["aggregate"].get(metric) for run in runs]
            per_seed = [float(value) for value in per_seed if value is not None]
            mean = float(np.mean(per_seed)) if per_seed else float("nan")
            ci = summary.get("absolute_confidence_intervals", {}).get(method, {}).get(metric)
            values.append(f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{mean:.3f}")
        latency = float(np.mean([run["aggregate"]["latency_ms"] for run in runs]))
        fit = float(np.mean([run["aggregate"]["fit_seconds"] for run in runs]))
        query_prep = float(np.mean([run["aggregate"].get("query_preparation_seconds", 0.0) for run in runs]))
        lines.append(f"| `{method}` | " + " | ".join(values) + f" | {latency:.2f} | {fit:.2f} | {query_prep:.2f} |")
    lines.append("")
    lines.extend(_format_seed_variability(summary.get("seed_level_summary", {})))
    stats = summary["statistical_comparisons"]
    lines.extend([
        "",
        "## Paired comparisons",
        "",
        f"Reference: `{stats.get('reference_method')}`. {stats.get('test')}. P-values use {stats.get('multiple_testing_correction')}.",
        "Question IDs are the independent clusters for resampling and paired sign flips.",
        "",
        "| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for method, metric_results in stats.get("comparisons", {}).items():
        for metric, result in metric_results.items():
            ci = result.get("ci95")
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
            p_value = result.get("p_value")
            p_bh = result.get("p_value_bh")
            lines.append(
                f"| `{method}` | `{metric}` | {result['mean_delta']:.3f} | {ci_text} | "
                f"{f'{p_value:.4g}' if p_value is not None else 'n/a'} | "
                f"{f'{p_bh:.4g}' if p_bh is not None else 'n/a'} | {result.get('n_paired_clusters', 0)} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_longmemeval_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2),
    methods: Sequence[str] = LONGMEMEVAL_DEFAULT_METHODS,
    eval_limit: int = 0,
    include_reader_contexts: bool = False,
    neural_retrieval_noise: Mapping[str, Any] | None = None,
    ca3_neuron_backend: str = "python",
    output_root: Path | str = ROOT / "outputs" / "public_benchmarks",
) -> Dict[str, Any]:
    if not seeds:
        raise ValueError("At least one seed is required.")
    if eval_limit < 0:
        raise ValueError("eval_limit must be non-negative (0 evaluates all answerable questions).")
    if ca3_neuron_backend not in {"python", "numpy"}:
        raise ValueError("ca3_neuron_backend must be 'python' or 'numpy'")
    neural_noise = _normalize_neural_retrieval_noise(neural_retrieval_noise)
    methods = _include_neural_method_for_corruption(methods, neural_noise, ca3_neuron_backend)
    baseline_by_name = {baseline.name: baseline for baseline in BASELINES}
    unknown_methods = sorted(set(methods) - set(baseline_by_name))
    if unknown_methods:
        raise ValueError(f"Unknown retrieval methods: {unknown_methods}; available: {sorted(baseline_by_name)}")

    samples, dataset_sha256 = LongMemEvalDataset().load()
    all_groups = LongMemEvalDataset.retrieval_groups(samples)
    answerable_groups = [group for group in all_groups if group["queries"][0]["answerable"]]
    abstention_count = len(all_groups) - len(answerable_groups)
    if eval_limit and eval_limit < len(answerable_groups):
        positions = np.linspace(0, len(answerable_groups) - 1, num=eval_limit, dtype=int)
        groups = [answerable_groups[int(index)] for index in positions]
    else:
        groups = answerable_groups
    if not groups or not methods:
        raise ValueError("LongMemEval needs at least one answerable question and one retrieval method.")

    all_results: Dict[str, List[Dict[str, Any]]] = {}
    for method in methods:
        adapter_class = baseline_by_name[method]
        method_runs: List[Dict[str, Any]] = []
        for seed in seeds:
            query_rows: List[Dict[str, Any]] = []
            reader_context_query_rows: List[Dict[str, Any]] = []
            total_fit_seconds = 0.0
            total_query_preparation_seconds = 0.0
            adapter_kwargs = _adapter_kwargs(method, neural_noise, ca3_neuron_backend)
            query_adapter = adapter_class(seed=int(seed), **adapter_kwargs)
            evaluation_groups = all_groups if include_reader_contexts else groups
            for group_index, group in enumerate(evaluation_groups, start=1):
                print(
                    f"[LongMemEval] method={method} seed={int(seed)} question="
                    f"{group_index}/{len(evaluation_groups)} id={group['sample_id']} candidates={len(group['episodes'])}",
                    flush=True,
                )
                result = evaluate_baseline(
                    adapter_class,
                    group["episodes"],
                    group["queries"],
                    seed=int(seed),
                    adapter_instance=query_adapter,
                    include_ranked_contexts=include_reader_contexts,
                    context_top_k=5,
                )
                total_fit_seconds += float(result["aggregate"]["fit_seconds"])
                total_query_preparation_seconds += float(result["aggregate"].get("query_preparation_seconds", 0.0))
                if bool(group["queries"][0].get("answerable", False)):
                    query_rows.extend(result["query_results"])
                elif include_reader_contexts:
                    reader_context_query_rows.extend(result["query_results"])
            method_runs.append({
                "method": method,
                "seed": int(seed),
                "query_results": query_rows,
                "reader_context_query_results": reader_context_query_rows,
                "aggregate": _aggregate_query_rows(
                    query_rows, total_fit_seconds, total_query_preparation_seconds
                ),
            })
        all_results[method] = method_runs

    reference_method = "bm25" if "bm25" in methods else str(methods[0])
    stats = _paired_query_comparisons(
        all_results,
        reference_method=reference_method,
        seed=17,
        bootstrap_samples=5000,
        permutation_samples=20000,
    )
    metadata = {
        "dataset": "LongMemEval-S-cleaned",
        "dataset_source": LONGMEMEVAL_DATA_URL,
        "dataset_repository": "https://github.com/xiaowu0162/LongMemEval",
        "dataset_sha256": dataset_sha256,
        "dataset_version": "official cleaned LongMemEval-S artifact; checksum recorded per run",
        "paper": "Wu et al., ICLR 2025, LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory",
        "source_question_count": len(all_groups),
        "repeated_session_id_entries": int(sum(group.get("duplicate_session_count", 0) for group in all_groups)),
        "query_count": len(groups),
        "available_answerable_query_count": len(answerable_groups),
        "evaluated_fraction": float(len(groups) / max(1, len(answerable_groups))),
        "full_split_evaluated": len(groups) == len(answerable_groups),
        "independent_cluster_count": len(groups),
        "answerable_query_count": len(groups),
        "abstention_question_count": abstention_count,
        "candidate_unit": "all user and assistant turns concatenated per official history session, with session date",
        "seeds": [int(seed) for seed in seeds],
        "methods": list(methods),
        "method_representations": {
            "bm25": "BM25 over the same timestamped session text",
            "dense_vector_rag": "exact cosine over unigram-count candidate vectors",
            "semantic_vector_rag": "exact cosine over frozen sentence-transformers/all-MiniLM-L6-v2 embeddings at revision c21050a7ef692090620a6d037dd736908f9c7cf6",
        },
        "method_reproductions": {
            method: dict(baseline_by_name[method].baseline_metadata)
            for method in methods
        },
        "query_limit": int(eval_limit),
        "reader_contexts_exported": bool(include_reader_contexts),
        "reader_context_top_k": (5 if include_reader_contexts else 0),
        "reader_context_seed_policy": "one method|seed=... context list per requested seed" if include_reader_contexts else None,
        "reader_context_query_count": len(all_groups) if include_reader_contexts else 0,
        "reader_context_includes_abstention_questions": bool(include_reader_contexts),
        "neural_retrieval_corruption": neural_noise,
        "ca3_neuron_backend": ca3_neuron_backend,
        "corruption_scope": "spiking and spiking-hybrid adapters only; lexical controls receive unchanged cues",
        "relevance_protocol": "answer_session_ids map to candidate session IDs; abstention questions are excluded from retrieval metrics per official protocol; gold answer text is withheld",
        "code_revision": _git_sha(),
        "evaluation_source_sha256": _evaluation_source_sha256(),
    }
    summary: Dict[str, Any] = {
        "metadata": metadata,
        "results": all_results,
        "statistical_comparisons": stats,
        "evidence_status": assess_evidence_status(
            {"metadata": metadata, "results": all_results},
            minimum_seed_count=3,
            minimum_candidate_count=0,
            require_public_dataset=True,
            minimum_query_count=100,
            minimum_independent_cluster_count=10,
            require_full_split=True,
        ),
        "seed_level_summary": _seed_level_summary(all_results, RETRIEVAL_COMPARISON_METRICS),
    }
    summary["metadata"]["evidence_status"] = summary["evidence_status"]
    summary["absolute_confidence_intervals"] = {
        method: {
            metric: _cluster_bootstrap_ci(runs, metric, seed=31 + metric_index)
            for metric_index, metric in enumerate(RETRIEVAL_COMPARISON_METRICS)
        }
        for method, runs in all_results.items()
    }

    output_dir = Path(output_root) / "longmemeval" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir.mkdir(parents=True, exist_ok=False)
    episode_records = [episode for group in groups for episode in group["episodes"]]
    query_records = [query for group in groups for query in group["queries"]]
    episode_jsonl, query_jsonl = write_dataset_jsonl(output_dir, episode_records, query_records)
    reader_input_path = None
    if include_reader_contexts:
        reader_labels: Dict[str, Dict[str, Any]] = {}
        for sample in samples:
            question_id = str(sample.get("question_id", ""))
            answer = sample.get("answer", "")
            gold_answers = answer if isinstance(answer, list) else [answer]
            reader_labels[question_id] = {
                "cluster_id": question_id,
                "question": str(sample.get("question", "")),
                "gold_answers": [str(value) for value in gold_answers if str(value).strip()],
                "answerable": bool(sample.get("answer_session_ids")) and not question_id.endswith("_abs"),
            }
        reader_input_path = _export_fixed_reader_input(
            output_dir, all_results, reader_labels, seed=None,
            dataset_name="LongMemEval-S-cleaned",
        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "summary.md").write_text(_format_longmemeval_report(summary), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps({
        "run_dir": str(output_dir.resolve()),
        "metadata": metadata,
        "files": ["summary.json", "summary.md", episode_jsonl.name, query_jsonl.name]
                  + ([reader_input_path.name] if reader_input_path else []),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (Path(output_root) / "LONGMEMEVAL_LATEST.txt").write_text(str(output_dir.resolve()) + "\n", encoding="utf-8")
    summary["run_dir"] = str(output_dir.resolve())
    return summary


def run_fb15k237_benchmark(**kwargs: Any) -> Dict[str, Any]:
    """Train and evaluate filtered all-entity KGE link prediction."""
    from tools.fb15k237_link_prediction import run_fb15k237_benchmark as run_link_prediction

    return run_link_prediction(**kwargs)


def _run_review_gate(summary: Dict[str, Any]) -> Dict[str, Any]:
    evidence = summary.get("evidence_status") or {}
    status = evidence.get("status") or "insufficient_for_strong_claims"
    return {
        "status": status,
        "warnings": evidence.get("warnings", []),
        "dataset": summary.get("metadata", {}).get("dataset"),
        "passed": status == "sufficient_for_review_claim",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evidence-labeled public memory retrieval benchmarks.")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval", "fb15k237", "fb15k-237", "all"], default="locomo")
    parser.add_argument("--download-only", action="store_true", help="Download/cache the selected public dataset and skip evaluation.")
    parser.add_argument("--eval-limit", type=int, default=0, help="Maximum QA questions or FB15k-237 test triples (0 evaluates the full split).")
    parser.add_argument("--granularity", choices=["session", "turn"], default="session")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", choices=[baseline.name for baseline in BASELINES])
    parser.add_argument("--no-image-captions", action="store_true", help="Exclude the released image captions from dialogue turn text.")
    parser.add_argument("--include-reader-contexts", action="store_true",
                        help="Include top-5 ranked candidate text in public QA result rows for fixed-reader evaluation.")
    parser.add_argument("--neural-spike-dropout", type=float, default=0.0,
                        help="Seeded spike deletion for the spiking retriever only.")
    parser.add_argument("--neural-timing-jitter-ms", type=float, default=0.0,
                        help="Seeded timing jitter in milliseconds for the spiking retriever only.")
    parser.add_argument("--neural-value-noise-std", type=float, default=0.0,
                        help="Relative numeric cue noise for the spiking retriever only.")
    parser.add_argument("--neural-noise-seed", type=int, default=0,
                        help="Base seed for deterministic neural input corruption.")
    parser.add_argument("--ca3-neuron-backend", choices=("python", "numpy"), default="python",
                        help="LIF membrane backend for spiking and hybrid retrieval adapters.")
    parser.add_argument("--kg-models", nargs="+", choices=["distmult", "complex"], default=["distmult"],
                        help="KGE model(s) to train and compare on FB15k-237.")
    parser.add_argument("--epochs", type=int, default=20, help="KGE training epochs for FB15k-237.")
    parser.add_argument("--dimension", type=int, default=100, help="KGE embedding dimension (per real/imaginary part for ComplEx).")
    parser.add_argument("--negative-samples", type=int, default=16, help="Negative entities sampled per FB15k-237 training triple.")
    parser.add_argument("--batch-size", type=int, default=1024, help="KGE training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="KGE Adam learning rate.")
    parser.add_argument("--select-best-epoch", action="store_true",
                        help="Select the final KGE checkpoint by filtered validation MRR (adds a full validation rank pass per epoch).")
    parser.add_argument("--kge-validation-grid", type=Path,
                        help="JSON list of FB15k-237 KGE hyperparameter overrides selected only by filtered validation MRR.")
    # Kept for callers of the earlier FB15k-237 prototype. They do not affect LoCoMo.
    parser.add_argument("--train-limit", type=int, default=128, help=argparse.SUPPRESS)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid", help=argparse.SUPPRESS)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "public_benchmarks")
    parser.add_argument("--gate", action="store_true", help="Fail the command if the dataset summary does not pass the review gate.")
    args = parser.parse_args()

    try:
        neural_noise = _normalize_neural_retrieval_noise({
            "input_spike_dropout": args.neural_spike_dropout,
            "input_spike_jitter_ms": args.neural_timing_jitter_ms,
            "input_value_noise_std": args.neural_value_noise_std,
            "noise_seed": args.neural_noise_seed,
        })
    except ValueError as exc:
        parser.error(str(exc))
    if args.dataset in {"fb15k237", "fb15k-237"} and any(
        (neural_noise["input_spike_dropout"],
         neural_noise["input_spike_jitter_ms"],
         neural_noise["input_value_noise_std"])
    ):
        parser.error("neural retrieval corruption applies to LoCoMo/LongMemEval, not the KGE link-prediction runner")
    if args.dataset in {"fb15k237", "fb15k-237"} and args.ca3_neuron_backend != "python":
        parser.error("--ca3-neuron-backend applies to LoCoMo/LongMemEval, not the KGE link-prediction runner")

    validation_grid = None
    if args.kge_validation_grid is not None:
        if not args.kge_validation_grid.is_file():
            parser.error(f"--kge-validation-grid does not exist: {args.kge_validation_grid}")
        if args.dataset not in {"fb15k237", "fb15k-237", "all"}:
            parser.error("--kge-validation-grid applies to FB15k-237")
        try:
            validation_grid = json.loads(args.kge_validation_grid.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read KGE validation grid JSON: {exc}")
        if (not isinstance(validation_grid, list) or not validation_grid
                or not all(isinstance(row, dict) for row in validation_grid)):
            parser.error("KGE validation grid must be a nonempty JSON list of configuration objects")

    if args.dataset == "all":
        dataset_names = ["locomo", "longmemeval", "fb15k237"]
        summaries: Dict[str, Dict[str, Any]] = {}
        for dataset_name in dataset_names:
            if dataset_name == "locomo":
                summary = run_locomo_benchmark(
                    seeds=tuple(args.seeds),
                    methods=tuple(args.methods or LOCOMO_DEFAULT_METHODS),
                    eval_limit=args.eval_limit,
                    granularity=args.granularity,
                    include_image_captions=not args.no_image_captions,
                    include_reader_contexts=args.include_reader_contexts,
                    neural_retrieval_noise=neural_noise,
                    ca3_neuron_backend=args.ca3_neuron_backend,
                    output_root=args.output_root,
                )
            elif dataset_name == "longmemeval":
                summary = run_longmemeval_benchmark(
                    seeds=tuple(args.seeds),
                    methods=tuple(args.methods or LONGMEMEVAL_DEFAULT_METHODS),
                    eval_limit=args.eval_limit,
                    include_reader_contexts=args.include_reader_contexts,
                    neural_retrieval_noise=neural_noise,
                    ca3_neuron_backend=args.ca3_neuron_backend,
                    output_root=args.output_root,
                )
            else:
                dataset_root = ensure_dataset(dataset_name, root=DATA_ROOT)
                summary = run_fb15k237_benchmark(
                    seeds=tuple(args.seeds),
                    models=tuple(args.kg_models),
                    eval_limit=args.eval_limit,
                    epochs=args.epochs,
                    dimension=args.dimension,
                    negative_samples=args.negative_samples,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    output_root=args.output_root,
                    dataset_root=dataset_root,
                    select_best_epoch=bool(args.select_best_epoch),
                    validation_grid=validation_grid,
                )
            summaries[dataset_name] = summary
            gate = _run_review_gate(summary)
            if args.gate and not gate["passed"]:
                print(json.dumps({"status": "blocked", "dataset": dataset_name, "review_gate": gate}, indent=2))
                raise SystemExit(1)
        print(json.dumps({"status": "ok", "dataset": "all", "datasets": {k: v["run_dir"] for k, v in summaries.items()}, "review_gate": {k: _run_review_gate(v) for k, v in summaries.items()}}, indent=2))
        return

    if args.dataset == "locomo":
        dataset_path = LoCoMoDataset().download()
        if args.download_only:
            print(json.dumps({"status": "ok", "dataset": "LoCoMo-10", "path": str(dataset_path)}, indent=2))
            return
        summary = run_locomo_benchmark(
            seeds=tuple(args.seeds),
            methods=tuple(args.methods or LOCOMO_DEFAULT_METHODS),
            eval_limit=args.eval_limit,
            granularity=args.granularity,
            include_image_captions=not args.no_image_captions,
            include_reader_contexts=args.include_reader_contexts,
            neural_retrieval_noise=neural_noise,
            ca3_neuron_backend=args.ca3_neuron_backend,
            output_root=args.output_root,
        )
        gate = _run_review_gate(summary)
        if args.gate and not gate["passed"]:
            print(json.dumps({"status": "blocked", "dataset": "LoCoMo-10", "review_gate": gate}, indent=2))
            raise SystemExit(1)
        print(json.dumps({"status": "ok", "dataset": "LoCoMo-10", "run_dir": summary["run_dir"], "metadata": summary["metadata"], "review_gate": gate}, indent=2))
        return

    if args.dataset == "longmemeval":
        dataset_path = LongMemEvalDataset().download()
        if args.download_only:
            print(json.dumps({"status": "ok", "dataset": "LongMemEval-S-cleaned", "path": str(dataset_path)}, indent=2))
            return
        summary = run_longmemeval_benchmark(
            seeds=tuple(args.seeds),
            methods=tuple(args.methods or LONGMEMEVAL_DEFAULT_METHODS),
            eval_limit=args.eval_limit,
            include_reader_contexts=args.include_reader_contexts,
            neural_retrieval_noise=neural_noise,
            ca3_neuron_backend=args.ca3_neuron_backend,
            output_root=args.output_root,
        )
        gate = _run_review_gate(summary)
        if args.gate and not gate["passed"]:
            print(json.dumps({"status": "blocked", "dataset": "LongMemEval-S-cleaned", "review_gate": gate}, indent=2))
            raise SystemExit(1)
        print(json.dumps({"status": "ok", "dataset": "LongMemEval-S-cleaned", "run_dir": summary["run_dir"], "metadata": summary["metadata"], "review_gate": gate}, indent=2))
        return

    if args.dataset in {"fb15k237", "fb15k-237"}:
        dataset_root = ensure_dataset(args.dataset, root=DATA_ROOT)
        if args.download_only:
            print(json.dumps({"status": "ok", "dataset": "FB15k-237", "path": str(dataset_root)}, indent=2))
            return
        summary = run_fb15k237_benchmark(
            seeds=tuple(args.seeds),
            models=tuple(args.kg_models),
            eval_limit=args.eval_limit,
            epochs=args.epochs,
            dimension=args.dimension,
            negative_samples=args.negative_samples,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            output_root=args.output_root,
            dataset_root=dataset_root,
            select_best_epoch=bool(args.select_best_epoch),
            validation_grid=validation_grid,
        )
        gate = _run_review_gate(summary)
        if args.gate and not gate["passed"]:
            print(json.dumps({"status": "blocked", "dataset": "FB15k-237", "review_gate": gate}, indent=2))
            raise SystemExit(1)
        print(json.dumps({"status": "ok", "dataset": "FB15k-237", "run_dir": summary["run_dir"], "metadata": summary["metadata"], "review_gate": gate}, indent=2))
        return

    raise ValueError(f"Unsupported dataset: {args.dataset}")


if __name__ == "__main__":
    main()
