#!/usr/bin/env python3
"""Audit evidence mapping and lexical overlap in a saved LoCoMo retrieval run."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


TOKEN_RE = re.compile(r"[a-z0-9]+")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def _first_relevant_rank(ranked: Sequence[Mapping[str, Any]]) -> int | None:
    for rank, candidate in enumerate(ranked, start=1):
        if candidate.get("relevant"):
            return rank
    return None


def audit_run(run_dir: Path) -> dict[str, Any]:
    query_rows = _read_jsonl(run_dir / "queries.jsonl")
    episode_rows = _read_jsonl(run_dir / "episodes.jsonl")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = {str(row["episode_id"]): row for row in episode_rows}
    if len(episodes) != len(episode_rows):
        raise ValueError("Duplicate candidate episode IDs in run artifacts")
    queries = {str(row["query_id"]): row for row in query_rows}
    if len(queries) != len(query_rows):
        raise ValueError("Duplicate query IDs in run artifacts")
    if len(queries) != int(summary["metadata"]["query_count"]):
        raise ValueError("Saved query JSONL count does not match summary metadata")
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "locomo" / "locomo10.json"
    source_bytes = dataset_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != summary["metadata"]["dataset_sha256"]:
        raise ValueError("Local LoCoMo source checksum does not match the run manifest")
    source_samples = {
        str(sample.get("sample_id", "")): sample
        for sample in json.loads(source_bytes.decode("utf-8"))
    }

    checks: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, Any]] = {}
    for query_id, query in queries.items():
        relevant_ids = set(map(str, query.get("relevant_episode_ids", [])))
        if bool(query.get("answerable")) != bool(relevant_ids):
            raise ValueError(f"Answerability/evidence mismatch for {query_id}")
        if not relevant_ids.issubset(episodes):
            raise ValueError(f"Missing evidence candidates for {query_id}")
        if "answer" in query or "gold_answer" in query or "gold_answers" in query:
            raise ValueError(f"Answer text leaked into query record {query_id}")
        source_id = str(query.get("source_id", ""))
        raw_sample = source_samples.get(source_id)
        if raw_sample is None:
            raise ValueError(f"Query source {source_id!r} is absent from the source corpus")
        try:
            qa_index = int(query_id.rsplit(":qa_", 1)[1])
            raw_qa = raw_sample["qa"][qa_index]
        except (IndexError, KeyError, ValueError) as error:
            raise ValueError(f"Cannot map query ID {query_id!r} to source QA") from error
        if str(raw_qa.get("question", "")) != str(query.get("query_text", "")):
            raise ValueError(f"Query text mismatch against source QA for {query_id}")
        source_evidence = set(map(str, raw_qa.get("evidence") or []))
        expected_relevant: set[str] = set()
        for episode_id, episode in episodes.items():
            if str(episode.get("source_id", "")) != source_id:
                continue
            metadata = episode.get("metadata", {})
            episode_dialog_ids = set(map(str, metadata.get("dia_ids", [])))
            if metadata.get("dia_id") is not None:
                episode_dialog_ids.add(str(metadata["dia_id"]))
            if source_evidence.intersection(episode_dialog_ids):
                expected_relevant.add(episode_id)
        if relevant_ids != expected_relevant:
            raise ValueError(f"Evidence labels do not match source QA evidence IDs for {query_id}")
        for episode_id in relevant_ids:
            episode = episodes[episode_id]
            if str(episode.get("source_id", "")) != source_id:
                raise ValueError(f"Evidence candidate crosses source group for {query_id}")
        per_query[query_id] = {
            "source_id": source_id,
            "category": str(query.get("query_type", "unknown")),
            "relevant_episode_ids": sorted(relevant_ids),
            "candidate_count": sum(
                str(episode.get("source_id", "")) == source_id
                for episode in episode_rows
            ),
            "question_term_count": len(_tokens(str(query.get("query_text", "")))),
            "bm25_top1_correct": None,
            "bm25_relevant_rank": None,
            "bm25_question_term_coverage": None,
        }

    result_methods = summary.get("results", {})
    for method, runs in result_methods.items():
        for run in runs:
            for result in run.get("query_results", []):
                query_id = str(result.get("query_id", ""))
                if query_id not in queries:
                    raise ValueError(f"Unknown query result ID {query_id!r} for {method}")
                query = queries[query_id]
                relevant_ids = set(map(str, query.get("relevant_episode_ids", [])))
                ranked = result.get("ranked_top_10", [])
                if int(result.get("candidate_count", -1)) != len([
                    episode for episode in episode_rows
                    if str(episode.get("source_id", "")) == str(query.get("source_id", ""))
                ]):
                    raise ValueError(f"Unexpected candidate count for {method}/{query_id}")
                if result.get("ranked_top_5_episode_ids") is not None:
                    for candidate_id in result["ranked_top_5_episode_ids"]:
                        if str(episodes[str(candidate_id)].get("source_id", "")) != str(query.get("source_id", "")):
                            raise ValueError(f"Ranking crosses source group for {method}/{query_id}")
                actual_rank = _first_relevant_rank(ranked)
                expected_rank = min(
                    (int(item["rank"]) for item in result.get("target_ranks", [])
                     if str(item.get("episode_id")) in relevant_ids),
                    default=None,
                )
                if expected_rank is not None and actual_rank is not None and expected_rank != actual_rank:
                    raise ValueError(f"Relevant-rank inconsistency for {method}/{query_id}")
                checks.append({
                    "method": method,
                    "seed": int(run.get("seed", 0)),
                    "query_id": query_id,
                    "source_id": str(query.get("source_id", "")),
                    "candidate_count": int(result["candidate_count"]),
                    "relevant_rank": expected_rank or actual_rank,
                    "top1_correct": bool(ranked and str(ranked[0]["episode_id"]) in relevant_ids),
                    "recall_at_1": float(result.get("recall_at_1", 0.0)),
                    "recall_at_5": float(result.get("recall_at_5", 0.0)),
                    "mrr": float(result.get("mrr", 0.0)),
                })
                if method == "bm25":
                    relevant_text = " ".join(
                        str(episodes[episode_id].get("text", "")) for episode_id in relevant_ids
                    )
                    question_terms = _tokens(str(query.get("query_text", "")))
                    coverage = len(question_terms & _tokens(relevant_text)) / max(1, len(question_terms))
                    per_query[query_id].update({
                        "bm25_top1_correct": bool(ranked and str(ranked[0]["episode_id"]) in relevant_ids),
                        "bm25_relevant_rank": expected_rank or actual_rank,
                        "bm25_question_term_coverage": float(coverage),
                    })

    methods = sorted(result_methods)
    source_groups = sorted({str(query.get("source_id", "")) for query in queries.values()})
    method_summary: dict[str, dict[str, Any]] = {}
    for method in methods:
        rows = [row for row in checks if row["method"] == method]
        method_summary[method] = {
            "query_count": len(rows),
            "top1_hits": sum(row["top1_correct"] for row in rows),
            "top1_accuracy": (
                sum(row["top1_correct"] for row in rows) / len(rows) if rows else None
            ),
        }

    bm25_rows = [row for row in per_query.values() if row["bm25_top1_correct"] is not None]
    conversation_metrics: dict[str, dict[str, Any]] = {}
    for method in methods:
        for seed in sorted({int(run.get("seed", 0)) for run in result_methods[method]}):
            for source_id in source_groups:
                rows = [
                    row for row in checks
                    if row["method"] == method
                    and row["seed"] == seed
                    and row["source_id"] == source_id
                ]
                if rows:
                    conversation_metrics[f"{method}|seed={seed}|{source_id}"] = {
                        "method": method,
                        "seed": seed,
                        "source_id": source_id,
                        "query_count": len(rows),
                        "recall_at_1": sum(row["recall_at_1"] for row in rows) / len(rows),
                        "recall_at_5": sum(row["recall_at_5"] for row in rows) / len(rows),
                        "mrr": sum(row["mrr"] for row in rows) / len(rows),
                    }
    audit = {
        "run_id": run_dir.name,
        "dataset_sha256": summary.get("metadata", {}).get("dataset_sha256"),
        "evaluation_source_sha256": summary.get("metadata", {}).get("evaluation_source_sha256"),
        "candidate_unit": summary.get("metadata", {}).get("candidate_unit"),
        "query_count": len(queries),
        "candidate_count": len(episode_rows),
        "source_group_count": len(source_groups),
        "source_groups": source_groups,
        "integrity_checks": {
            "unique_query_ids": True,
            "unique_candidate_ids": True,
            "all_evidence_ids_resolve": True,
            "evidence_labels_match_source_qa_ids": True,
            "query_text_matches_source_question": True,
            "evidence_candidates_share_query_source_group": True,
            "candidate_rankings_stay_within_query_source_group": True,
            "query_records_contain_no_answer_fields": True,
            "all_methods_reported_for_saved_queries": all(
                method_summary[method]["query_count"]
                == len(queries) * len(result_methods[method])
                for method in methods
            ),
        },
        "methods": method_summary,
        "per_conversation": conversation_metrics,
        "bm25_correct_query_count": len(bm25_rows),
        "bm25_mean_question_term_coverage_in_gold_sessions": (
            sum(float(row["bm25_question_term_coverage"]) for row in bm25_rows) / len(bm25_rows)
            if bm25_rows else None
        ),
        "queries": per_query,
    }
    return audit


def render_markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        "# LoCoMo Run Integrity and Lexical-Overlap Audit",
        "",
        f"- Run: `{audit['run_id']}`",
        f"- Queries: {audit['query_count']}; candidates: {audit['candidate_count']}; source groups: {audit['source_group_count']}",
        f"- Candidate unit: {audit.get('candidate_unit')}",
        f"- Dataset SHA-256: `{audit.get('dataset_sha256')}`",
        f"- Evaluator SHA-256: `{audit.get('evaluation_source_sha256')}`",
        "",
        "## Protocol checks",
        "",
    ]
    for name, passed in audit["integrity_checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines.extend(["", "## Method summary", "", "| Method | Queries | Top-1 hits | Top-1 accuracy |", "|---|---:|---:|---:|"])
    for method, values in sorted(audit["methods"].items()):
        lines.append(
            f"| `{method}` | {values['query_count']} | {values['top1_hits']} | "
            f"{values['top1_accuracy'] if values['top1_accuracy'] is not None else 'n/a'} |"
        )
    lines.extend([
        "",
        "## Per-conversation results",
        "",
        "| Method | Seed | Conversation | Queries | Recall@1 | Recall@5 | MRR |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for _, values in sorted(audit["per_conversation"].items()):
        lines.append(
            f"| `{values['method']}` | {values['seed']} | `{values['source_id']}` | "
            f"{values['query_count']} | {values['recall_at_1']:.3f} | "
            f"{values['recall_at_5']:.3f} | {values['mrr']:.3f} |"
        )
    coverage = audit.get("bm25_mean_question_term_coverage_in_gold_sessions")
    lines.extend([
        "",
        f"Mean fraction of unique question terms present in BM25's labeled gold session: "
        f"`{coverage:.3f}`." if coverage is not None else "No BM25 results were saved.",
        "",
        "A high overlap can explain lexical retrieval success, but does not by itself establish leakage. "
        "The query records contain question text and evidence IDs; gold dialogue text is the intended "
        "retrieval corpus. Candidate ranking is restricted to sessions from the query's own conversation.",
        "",
        "## Per-query audit",
        "",
        "| Query | Source | Category | Candidates | BM25 relevant rank | BM25 top-1 | Gold-session query-term coverage |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for query_id, row in sorted(audit["queries"].items()):
        coverage_value = row["bm25_question_term_coverage"]
        lines.append(
            f"| `{query_id}` | `{row['source_id']}` | `{row['category']}` | "
            f"{row['candidate_count']} | "
            f"{row['bm25_relevant_rank'] or 'n/a'} | {row['bm25_top1_correct']} | "
            f"{coverage_value:.3f}" if coverage_value is not None else
            f"| `{query_id}` | `{row['source_id']}` | `{row['category']}` | "
            f"{row['candidate_count']} | "
            f"{row['bm25_relevant_rank'] or 'n/a'} | {row['bm25_top1_correct']} | n/a"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    audit = audit_run(run_dir)
    audit["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    text = render_markdown(audit)
    (run_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "audit.md").write_text(text, encoding="utf-8")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit"] = {
        "audit_json": "audit.json",
        "audit_markdown": "audit.md",
        "audit_script_sha256": audit["audit_script_sha256"],
    }
    if "files" in manifest and "audit.json" not in manifest["files"]:
        manifest["files"].extend(["audit.json", "audit.md"])
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "run_id": audit["run_id"],
        "query_count": audit["query_count"],
        "integrity_checks": audit["integrity_checks"],
        "methods": audit["methods"],
        "audit_path": str((run_dir / "audit.md").resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
